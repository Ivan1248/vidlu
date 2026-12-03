"""Semi-supervised training support for vidlu_irap_gaim.

This module provides components to enable semi-supervised learning with IRAP
datasets, leveraging vidlu's existing SemisupConsStep infrastructure.
"""

import hashlib
import math
from pathlib import Path

import torch
import numpy as np

from vidlu.modules.losses import kl_div_ll
from irap_data import Dataset
from irap_data.lazy_dict import LazyDict


def multi_attribute_kl_div_ll(
    logits_p: tuple[torch.Tensor, ...], logits_t: tuple[torch.Tensor, ...], reduction: str = "mean"
) -> torch.Tensor:
    """KL divergence across multi-attribute tuple outputs (logits to logits).

    Args:
        logits_p: Tuple of predicted logits tensors, one per attribute.
        logits_t: Tuple of target logits tensors (teacher/pseudo-labels).
        reduction: "mean" or "none". If "none", returns per-sample losses.

    Returns:
        If reduction="mean": scalar loss (mean over samples and attributes).
        If reduction="none": tensor of shape (B,) with per-sample mean loss.
    """
    if len(logits_p) != len(logits_t):
        raise ValueError(f"Number of attributes mismatch: {len(logits_p)} vs {len(logits_t)}")

    # Compute KL divergence for each attribute
    losses = [kl_div_ll(p, t) for p, t in zip(logits_p, logits_t)]

    # Stack: shape (n_attrs, B)
    stacked = torch.stack(losses)

    if reduction == "none":
        # Return per-sample mean across attributes: shape (B,)
        return stacked.mean(0)
    else:
        # Return scalar: mean over both samples and attributes
        return stacked.mean()


def make_semisup_data(
    base_data: dict,
    *,
    labeled_ratio: float | None = None,
    labeled_size: int | None = None,
    use_all_as_unlabeled: bool = False,
    seed: int = 42,
    shuffle: bool = True,
    prefer_real_unlabeled: bool = True,
) -> dict:
    """Create semi-supervised datasets with a labeled/unlabeled train split.

    Operates on an already-built IRAP dataset dict, so it works for any release
    (IRAP-BH, IRAP-Vietnam, ...) — the caller picks the dataset by which factory
    builds ``base_data``.

    Two sources for the unlabeled set, in order of preference when
    ``prefer_real_unlabeled=True`` (default):

    1. **Real unlabeled split** from ``splits.json`` (key ``unlabeled_train``).
       Used when ``base_data`` contains it (e.g. IRAP-Vietnam after running the
       prep pipeline). The labeled ``train`` split is kept whole;
       ``labeled_ratio`` / ``labeled_size`` are ignored.
    2. **Synthetic split** of the labeled ``train`` set, sized by
       ``labeled_ratio`` or ``labeled_size``. Used when no real unlabeled
       split is present (IRAP-BH today) or when ``prefer_real_unlabeled=False``.

    Args:
        base_data: Dataset dict from a make_*_data factory (e.g.
            ``make_bh_data(use_ncontext_filter=False)`` /
            ``make_vietnam_data(dataset_name=...)``), providing
            ``train`` / ``val`` / ``test`` (and optionally ``unlabeled_train``).
            ``train`` must be an ``IRAPDataset``.
        labeled_ratio: Fraction of training data to use as labeled (0.0-1.0).
            The synthetic-split path needs exactly one of it and ``labeled_size``;
            both are ignored when a real unlabeled split is used.
        labeled_size: Number of labeled samples (alternative to labeled_ratio).
        use_all_as_unlabeled: Synthetic-split path only. If True, use the full
            training set as unlabeled in addition to the labeled split.
        seed: Random seed for reproducible shuffling (only used if shuffle=True).
        shuffle: If True (default), shuffle training data before splitting.
        prefer_real_unlabeled: If True (default), use ``unlabeled_train`` from
            ``base_data`` when present. Set False to force the synthetic split
            even when a real unlabeled split exists.

    Returns:
        Dict with keys ``'train'``, ``'train_u'``, ``'val'``, ``'test'``.
    """
    ds = base_data

    if prefer_real_unlabeled and "unlabeled_train" in ds:
        print(f"Using real unlabeled_train split with {len(ds['unlabeled_train'])} segments.")
        return LazyDict(train=ds["train"], train_u=ds["unlabeled_train"],
                        val=ds["val"], test=ds["test"])

    train = ds["train"]
    if (labeled_ratio is None) == (labeled_size is None):
        raise ValueError("Exactly one of labeled_ratio and labeled_size must be given.")
    # Rounded as by `Dataset.split`, so that the subsets have the examples of
    # `permute(seed=seed).split(ratio=labeled_ratio)`, to which existing pseudo-label files are
    # aligned.
    num_labeled = labeled_size if labeled_size is not None else round(labeled_ratio * len(train))
    print(f"Using {num_labeled} of the {len(train)} train examples as labeled.")

    segment_ids = train.segment_ids
    if shuffle:
        segment_ids = [segment_ids[i] for i in train.permute(seed=seed).indices]
    # Each subset gets an `info` that describes its examples, for the class priors taken from it.
    train_l = train.restrict_to_segments(segment_ids[:num_labeled])
    train_u = train if use_all_as_unlabeled else train.restrict_to_segments(
        segment_ids[num_labeled:])
    return LazyDict(train=train_l, train_u=train_u, val=ds["val"], test=ds["test"])


def make_labeled_subset_data(
    base_data: dict,
    *,
    labeled_ratio: float | None = None,
    labeled_size: int | None = None,
    seed: int = 42,
    shuffle: bool = True,
    prefer_real_unlabeled: bool = True,
) -> dict:
    """The data of `make_semisup_data` with the same arguments, with `train_u` renamed to
    `unlabeled`, for training only on the labeled part, e.g. a pseudo-label teacher or a
    supervised baseline.

    `run.py train` trains on every split whose name starts with "train", and a supervised step
    concatenates their batches, so it would also train on the labels of `train_u`. `unlabeled`
    is not trained on, but is there to generate pseudo-labels for.

    Returns:
        Dict with keys ``'train'``, ``'unlabeled'``, ``'val'``, ``'test'``.
    """
    data = make_semisup_data(base_data, labeled_ratio=labeled_ratio, labeled_size=labeled_size,
                             seed=seed, shuffle=shuffle,
                             prefer_real_unlabeled=prefer_real_unlabeled)
    return LazyDict(train=data["train"], unlabeled=data["train_u"], val=data["val"],
                    test=data["test"])


def make_pseudo_labeled_data(
    base_data: dict,
    *,
    pseudo_labels_path: str | Path | None = None,
    labeled_ratio: float | None = None,
    labeled_size: int | None = None,
    seed: int = 42,
    shuffle: bool = True,
) -> dict:
    """Create semi-supervised IRAP datasets with offline pseudo-labels on the unlabeled split.

    Args:
        base_data: Dataset dict from a make_*_data factory (see make_semisup_data).
        pseudo_labels_path: Path to .npz file produced by generate_pseudo_labels.
        labeled_ratio: Fraction of training data to use as labeled (0.0-1.0).
        labeled_size: Number of labeled samples (alternative to labeled_ratio).
        seed: Random seed for the labeled/unlabeled split.
        shuffle: Whether to shuffle before splitting.

    Returns:
        Dict with keys 'train', 'train_u' (pseudo-labeled), 'val', 'test'.
    """
    if pseudo_labels_path is None:
        raise ValueError("pseudo_labels_path must be provided")
    base = make_semisup_data(
        base_data,
        labeled_ratio=labeled_ratio,
        labeled_size=labeled_size,
        seed=seed,
        shuffle=shuffle,
    )
    base["train_u"] = PseudoLabeledDataset(base["train_u"], pseudo_labels_path)
    return base


def get_log_odds_and_predictions(
    logits_tuple: tuple[torch.Tensor, ...],
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The confidence and the predicted class of each (example, attribute).

    The confidence is the log-odds `log(p / (1 - p))` of the maximum probability `p` of the
    temperature-scaled softmax, computed in float32. It increases with `p`
    (`p = sigmoid(log_odds)`), but unlike `p` and `log p`, which saturate at 1 and 0 in float32
    for logit margins above about 17, it still ranks confident predictions.

    Args:
        logits_tuple: (B, K_i) logits of each of the A attributes, K_i >= 2.
        temperature: Softmax temperature. >1 flattens, <1 sharpens the distribution.

    Returns:
        (B, A) float32 log-odds and (B, A) int64 predicted classes.
    """
    log_odds, predictions = [], []
    for logits in logits_tuple:
        scaled = logits.float() / temperature
        top, argmax = scaled.max(dim=1)
        others = scaled.scatter(1, argmax[:, None], -math.inf)
        log_odds.append(top - torch.logsumexp(others, dim=1))
        predictions.append(argmax)
    return torch.stack(log_odds, dim=1), torch.stack(predictions, dim=1)


def select_above_threshold(log_odds: torch.Tensor, conf_thresh: float) -> torch.Tensor:
    """Keeps the predictions whose maximum probability `sigmoid(log_odds)` exceeds `conf_thresh`.

    Args:
        log_odds: (N, A) log-odds (see `get_log_odds_and_predictions`).
        conf_thresh: The maximum probability a prediction has to exceed, for all attributes.

    Returns:
        (N, A) bool mask, True for a kept prediction.
    """
    return torch.sigmoid(log_odds) > conf_thresh


def get_hard_pseudo_labels(
    logits_tuple: tuple[torch.Tensor, ...],
    temperature: float = 1.0,
    conf_thresh: float = 0.0,
) -> torch.Tensor:
    """Hard pseudo-labels of the predictions whose probability exceeds a threshold (see
    `select_above_threshold`).

    Args:
        logits_tuple: (B, K_i) logits of each of the A attributes.
        temperature: See `get_log_odds_and_predictions`.
        conf_thresh: See `select_above_threshold`.

    Returns:
        (B, A) int64 predicted classes, -1 where the maximum probability is at most
        `conf_thresh`.
    """
    log_odds, predictions = get_log_odds_and_predictions(logits_tuple, temperature)
    return torch.where(select_above_threshold(log_odds, conf_thresh), predictions, -1)


def select_class_balanced(
    predictions: np.ndarray,
    confidences: np.ndarray,
    kept_fraction: float,
) -> np.ndarray:
    """Keeps the most confident predictions of each attribute and predicted class.

    As in class-balanced self-training (CBST, Zou et al., ECCV 2018), the
    `ceil(kept_fraction * n)` most confident of the `n` examples predicted as a class are kept.
    A single confidence
    threshold would instead keep mostly the classes the teacher is most confident about, which
    are usually the frequent ones. Rounding up keeps at least one example of every predicted
    class. Selecting by rank rather than by a quantile threshold keeps the fraction exact when
    confidences tie, e.g. when probabilities saturate at 1. Ties are broken by example order.

    Args:
        predictions: (N, A) predicted classes.
        confidences: (N, A) confidences, e.g. log-odds (see `get_log_odds_and_predictions`).
        kept_fraction: The fraction of the examples of each predicted class to keep, in (0, 1].

    Returns:
        (N, A) bool mask, True for a kept prediction.
    """
    if not 0 < kept_fraction <= 1:
        raise ValueError(f"kept_fraction must be in (0, 1], not {kept_fraction}.")
    if predictions.shape != confidences.shape:
        raise ValueError(f"The shapes of the predictions {predictions.shape} and the confidences"
                         f" {confidences.shape} differ.")
    mask = np.zeros(predictions.shape, dtype=bool)
    for attr_index in range(predictions.shape[1]):
        for class_index in np.unique(predictions[:, attr_index]):
            indices = np.flatnonzero(predictions[:, attr_index] == class_index)
            num_kept = math.ceil(kept_fraction * len(indices))
            order = np.argsort(-confidences[indices, attr_index], kind="stable")
            mask[indices[order[:num_kept]], attr_index] = True
    return mask


class PseudoLabeledDataset(Dataset):
    """A dataset whose `target` fields are replaced with stored pseudo-labels.

    It keeps the `info` of the wrapped dataset.

    Args:
        dataset: The unlabeled dataset, with `info.segment_ids` in example order, e.g. `train_u`
            of `make_semisup_data`.
        pseudo_labels_path: An .npz file with `labels`, an (N, A) array with -1 for a prediction
            that is not kept, and the `segment_ids` of its rows.

    Raises:
        ValueError: If the file has no `segment_ids`, or they are not `dataset.info.segment_ids`.
    """

    def __init__(self, dataset, pseudo_labels_path: str | Path):
        with np.load(pseudo_labels_path, allow_pickle=False) as npz:
            if "segment_ids" not in npz.files:
                raise ValueError(f"{pseudo_labels_path} has no segment_ids, so the pseudo-labels"
                                 f" cannot be matched to the examples.")
            labels, segment_ids = npz["labels"], npz["segment_ids"].tolist()
        if segment_ids != list(dataset.info.segment_ids):
            raise ValueError(
                f"The pseudo-labels of {pseudo_labels_path} are for other segments than the"
                f" {len(dataset)} examples of the dataset, or in another order: they were"
                f" generated on a different split, e.g. with another labeled_ratio or seed.")
        digest = hashlib.sha1(labels.tobytes()).hexdigest()[:8]
        super().__init__(name=f"pseudo_labels_{digest}", data=dataset)
        self.labels = labels

    def get_example(self, idx):
        record = self.data[idx]
        return type(record)(record, target=torch.from_numpy(self.labels[idx].astype(np.int64)))
