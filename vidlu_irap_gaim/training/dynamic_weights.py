"""Dynamic balanced-recall class weights for multi-attribute classification.

A port of ``calculate_new_class_weights`` from ``libs/irap_gaim-orig/train_local_rec.py:127-169``:
weights attribute cross-entropy as

    w_c = inverse_frequency_c * (1 - recall_c) + sqrt(inverse_frequency_c) * recall_c,

where inverse frequencies derive from training class counts and recalls derive from
the previous epoch's validation confusion matrix. High-recall classes are damped
toward ``sqrt(inverse_frequency)``, while low-recall classes retain the full inverse frequency.
"""

import logging
from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import torch
from irap_data.attrs import get_attrs_to_include, map_attr_names_to_indices
from irap_data import compute_class_occurrence_counts

from vidlu.metrics import ClassificationMetrics, confusion_matrix_class_stats
from vidlu.training import get_training_data
from vidlu.training.extensions import TrainerExtension

log = logging.getLogger(__name__)


@runtime_checkable
class ConfusionMatricesProvider(Protocol):
    """A metric exposing one confusion matrix per attribute, rows = ground truth."""

    def get_confusion_matrices(self) -> dict[object, torch.Tensor]: ...

# Inverse frequency substituted for a class with no training examples, from the original
# (``train_local_rec.py:152``). Such a class never occurs as a target, so cross-entropy never
# reads its weight – provided the counts cover the same data the loss runs on, which is
# what ``_get_train_datasets`` enforces.
INVERSE_FREQUENCY_FOR_ABSENT_CLASS = 1e-4


def compute_attr_to_class_occurrence_counts(
    datasets: Sequence, attrs: Sequence[str]
) -> dict[str, torch.Tensor]:
    """Counts class occurrences of the attributes `attrs`, pooled over ``datasets``.

    Corresponds to ``attribute_class_idx_to_occurrences`` in ``libs/irap_gaim-orig``. The
    counting, which excludes the ignore label, is `irap_data`'s
    :func:`compute_class_occurrence_counts`.

    Args:
        datasets: iRAP datasets whose `info` carries `segment_ids`, `segment_id_to_labels`,
            `class_counts` and `attr_to_value_to_class_idx`. Counts are summed over all of
            them, so joint training on several `train*` splits gets the priors of their union.
        attrs: The attribute names to count.

    Returns:
        Maps an attribute name to an int64 tensor of length `class_counts[attr]`, whose
        element `c` is the number of examples labelled with class `c`.
    """
    per_dataset = [compute_class_occurrence_counts(dataset.info) for dataset in datasets]
    return {attr: torch.from_numpy(sum(counts[attr] for counts in per_dataset))
            for attr in attrs}


def compute_inverse_class_frequencies(class_occurrence_counts: np.ndarray) -> np.ndarray:
    """Computes the inverse frequency `total / count` of each class.

    Args:
        class_occurrence_counts: (C,) training occurrence counts of the classes.

    Returns:
        (C,) float64 inverse frequencies, with `INVERSE_FREQUENCY_FOR_ABSENT_CLASS` for a
        class without examples.
    """
    occurrences = np.asarray(class_occurrence_counts, dtype=np.float64)
    return np.where(occurrences > 0, occurrences.sum() / np.maximum(occurrences, 1),
                    INVERSE_FREQUENCY_FOR_ABSENT_CLASS)


def compute_class_occurrence_counts_of_targets(
    target_sequences: Sequence[Sequence[int]], num_classes: int
) -> np.ndarray:
    """Counts the class occurrences in the targets of one attribute.

    Args:
        target_sequences: The class indices of the examples of each dataset. They are pooled.
        num_classes: Number of classes of the attribute.

    Returns:
        (C,) int64 occurrence counts.

    Raises:
        ValueError: If a target is outside `[0, num_classes)`.
    """
    targets = np.concatenate([np.asarray(t, dtype=np.int64) for t in target_sequences])
    if len(targets) > 0 and (targets.min() < 0 or targets.max() >= num_classes):
        raise ValueError(f"The targets have values in [{targets.min()}, {targets.max()}], outside"
                         f" the {num_classes} classes of the attribute.")
    return np.bincount(targets, minlength=num_classes)


def compute_balanced_recall_class_weights(
    class_occurrence_counts: np.ndarray, class_recalls: np.ndarray | None = None
) -> torch.Tensor:
    """Calculates the class weights of the dynamic balanced-recall loss for one attribute.

    This corresponds to `calculate_new_class_weights` in the original iRAP GAIM code.

    Args:
        class_occurrence_counts: (C,) training occurrence counts of the classes.
        class_recalls: (C,) validation recalls of the classes. `None` before any evaluation
            has run, in which case the recalls of a random classifier (`1 / C`) are assumed,
            as in the original.

    Returns:
        (C,) float32 weights.
    """
    inverse_frequencies = compute_inverse_class_frequencies(class_occurrence_counts)
    num_classes = len(inverse_frequencies)
    recalls = (np.full(num_classes, 1 / num_classes, dtype=np.float64) if class_recalls is None
               else np.asarray(class_recalls, dtype=np.float64))
    weights = inverse_frequencies * (1.0 - recalls) + np.sqrt(inverse_frequencies) * recalls
    return torch.tensor(weights, dtype=torch.float32)


def compute_class_recalls(class_stats: Mapping[str, torch.Tensor]) -> np.ndarray:
    """Computes per-class recalls from confusion-matrix statistics.

    Args:
        class_stats: The (C,) counts 'tp' and 'actual' of
            `vidlu.metrics.confusion_matrix_class_stats`.

    Returns:
        (C,) float64 recalls. A class with no examples gets recall 1, matching the original's
        `recall_score(..., zero_division=1)`.
    """
    true_positives = class_stats["tp"].cpu().numpy().astype(np.float64)
    actual = class_stats["actual"].cpu().numpy().astype(np.float64)
    return np.where(actual == 0, 1.0, true_positives / np.maximum(actual, 1))


def _calculate_attr_to_class_weights(
    attr_to_class_occurrence_counts: dict[str, torch.Tensor],
    attr_to_class_recalls: dict[str, np.ndarray] | None = None,
) -> dict[str, torch.Tensor]:
    """Calculates the class weights of every attribute (see
    `compute_balanced_recall_class_weights`).

    Args:
        attr_to_class_occurrence_counts: Maps an attribute name to its per-class training
            occurrence counts.
        attr_to_class_recalls: Maps an attribute name to its per-class validation recalls.
            `None` before any evaluation has run. An attribute the validation metric does not
            cover gets recall 1, the same convention as a class with no validation examples.

    Returns:
        Maps an attribute name to a float32 weight tensor, for every attribute in
        `attr_to_class_occurrence_counts`.
    """
    def get_class_recalls(attr: str, num_classes: int) -> np.ndarray | None:
        if attr_to_class_recalls is None:
            return None
        return attr_to_class_recalls.get(attr, np.ones(num_classes))

    return {attr: compute_balanced_recall_class_weights(
                counts.numpy(), get_class_recalls(attr, len(counts)))
            for attr, counts in attr_to_class_occurrence_counts.items()}


def _get_all_train_datasets(trainer_data: Mapping, extension_name: str) -> dict:
    """Returns the ``train*`` splits of `trainer_data` (`get_training_data`)."""
    datasets = get_training_data(trainer_data)
    if not datasets:
        raise ValueError(f"{extension_name} found no training split in trainer.data (expected a"
                         f" key starting with 'train'); got {list(trainer_data)}.")
    return datasets


def _get_first_split_name_with_prefix(trainer_data: Mapping, prefix: str,
                                      extension_name: str) -> str:
    """Returns the first split of `trainer_data` whose name starts with `prefix`.

    Only the first: evaluation runs per split, and each split's metric is reset once reported,
    so reacting to every one would let the last split's (or an already-reset metric's) recalls
    silently overwrite the rest.
    """
    name = next((name for name in trainer_data if name.startswith(prefix)), None)
    if name is None:
        raise ValueError(f"{extension_name} found no validation split in trainer.data starting"
                         f" with '{prefix}'; got {list(trainer_data)}.")
    return name


def _get_split_metric(trainer, split_name: str, metric_type: type, extension_name: str):
    """Returns the first metric of type `metric_type` among the metrics of `split_name`.

    Resolved per split: `trainer.metrics` may be a `{split_name: metrics}` mapping, and asking
    without the split name would return the first entry's metrics, whose confusion
    matrix belongs to a different split (and has since been reset).
    """
    metric = next((m for m in trainer.get_metrics(split_name) if isinstance(m, metric_type)),
                  None)
    if metric is None:
        raise RuntimeError(f"{extension_name}: no {metric_type.__name__} among the metrics of"
                           f" split '{split_name}'.")
    return metric


class DynamicBalancedRecallWeights(TrainerExtension):
    """Re-weights each attribute's cross-entropy from training priors and validation recalls.

    Computes training class occurrence counts once over all ``train*`` splits, so that joint
    training uses the prior distribution of their union. After each evaluation of the tracked
    validation split(s), reads per-class recalls from the metric belonging to that split, then
    recomputes and applies the loss weights.

    Args:
        attrs_to_include: Attribute names to weight; None (the default) means the canonical
            attributes (`irap_data.attrs.get_attrs_to_include`). Attributes with no labelled
            example in the training data are dropped from this set, since neither their
            priors nor their recalls are defined (e.g. iRAP-Vietnam's eight BH-only
            attributes).
        val_split_prefix: Prefix identifying the validation splits. Ignored when
            `recall_split_names` is given.
        train_split_names: Training splits to take occurrence counts from. `None` (the
            default) uses every `trainer.data` key starting with "train", which is what
            `Trainer.get_training_data_loader` trains on.
        recall_split_names: Validation splits to take recalls from. `None` (the default)
            uses the *first* split matching `val_split_prefix`. Naming several splits
            pools their confusion-matrix statistics within each epoch.

    Note:
        Requires a `ConfusionMatricesProvider` metric (e.g.
        `MultiAttributeClassificationMetrics`) among `trainer.metrics`, and a loss
        supporting `set_attrs_idx()` / `set_class_weights()` (i.e.
        `MultiAttributeCrossEntropyLoss`).
    """

    def __init__(
        self,
        attrs_to_include: Sequence[str] | None = None,
        val_split_prefix: str = "val",
        train_split_names: Sequence[str] | None = None,
        recall_split_names: Sequence[str] | None = None,
    ):
        self.attrs_to_include = tuple(
            get_attrs_to_include() if attrs_to_include is None else attrs_to_include)
        self.val_split_prefix = val_split_prefix
        self.train_split_names = None if train_split_names is None else list(train_split_names)
        self.recall_split_names = None if recall_split_names is None else list(recall_split_names)
        self.attr_to_class_occurrence_counts: dict[str, torch.Tensor] | None = None
        self.attr_to_class_weights: dict[str, torch.Tensor] | None = None
        self.attr_to_index: dict[str, int] | None = None
        self.resolved_recall_split_names: list[str] | None = None
        self.loss = None
        self._trainer = None
        self._split_name_to_metric: dict[str, ConfusionMatricesProvider] = {}
        self._pooled_attr_to_class_stats: dict[str, dict[str, torch.Tensor]] = {}
        self._reported_attrs_without_recalls = False

    def initialize(self, trainer):
        if trainer.data is None:
            raise ValueError("DynamicBalancedRecallWeights requires trainer.data to be set.")
        self._trainer = trainer

        train_datasets = self._get_train_datasets(trainer)
        reference_info = next(iter(train_datasets.values())).info
        self.attr_to_index = dict(zip(
            self.attrs_to_include,
            map_attr_names_to_indices(self.attrs_to_include,
                                      list(reference_info.attr_to_value_to_class_idx.keys()))))
        counts = compute_attr_to_class_occurrence_counts(
            list(train_datasets.values()), list(self.attr_to_index))
        # An attribute a release does not annotate has every label ignored, so it has no
        # priors and no recalls. Dropping it here keeps this set equal to the metric's,
        # which `get_irap_metrics` derives the same way via `filter_labeled_attrs`.
        unlabeled = [attr for attr, c in counts.items() if c.sum() == 0]
        if unlabeled:
            log.info(f"DynamicBalancedRecallWeights: not weighting {len(unlabeled)} attributes"
                     f" with no labelled training example: {', '.join(unlabeled)}.")
            for attr in unlabeled:
                del counts[attr], self.attr_to_index[attr]
        if not counts:
            raise ValueError(
                "DynamicBalancedRecallWeights: none of the attributes"
                f" {list(self.attrs_to_include)} has a labelled training example.")
        self.attr_to_class_occurrence_counts = counts

        self.loss = self._check_loss_supports_class_weights(trainer.loss)
        self.loss.set_attrs_idx(list(self.attr_to_index.values()))
        self.attr_to_class_weights = _calculate_attr_to_class_weights(counts)
        self._set_loss_class_weights()

        self.resolved_recall_split_names = self._resolve_recall_split_names(trainer)
        log.info(f"DynamicBalancedRecallWeights: class priors from"
                 f" {', '.join(f'{n} ({len(ds)})' for n, ds in train_datasets.items())};"
                 f" recalls from {', '.join(self.resolved_recall_split_names)}.")

        @trainer.evaluation.epoch_completed.handler
        def on_evaluation_epoch_completed(state):
            split_name = getattr(state, "split_name", None)
            if split_name in self.resolved_recall_split_names:
                self._update_class_weights(split_name)

    def _get_train_datasets(self, trainer) -> dict:
        """The training splits the occurrence counts are taken over, validated."""
        if self.train_split_names is None:
            names = list(_get_all_train_datasets(trainer.data, type(self).__name__))
        else:
            names = self.train_split_names
            if missing := [n for n in names if n not in trainer.data]:
                raise ValueError(
                    f"DynamicBalancedRecallWeights: train splits {missing} are not in"
                    f" trainer.data. Available: {list(trainer.data)}.")

        datasets = {name: trainer.data[name] for name in names}
        for name, dataset in datasets.items():
            num_described = len(dataset.info.segment_ids)
            if num_described != len(dataset):
                raise ValueError(
                    f"Split '{name}' has {len(dataset)} examples but its info describes"
                    f" {num_described}, so class priors computed from it would not match the"
                    f" data the loss sees. This happens when datasets are joined"
                    f" (`a.join(b, info=b.info)` keeps only one info) or subsetted by indexing,"
                    f" `permute` or `split`. Pass the splits separately instead of joining them,"
                    f" and subset with `IRAPDataset.restrict_to_segments`.")
        return datasets

    def _resolve_recall_split_names(self, trainer) -> list[str]:
        """The validation splits whose recalls drive the weight updates."""
        if self.recall_split_names is None:
            return [_get_first_split_name_with_prefix(trainer.data, self.val_split_prefix,
                                                      type(self).__name__)]

        if missing := [n for n in self.recall_split_names if n not in trainer.data]:
            raise ValueError(
                f"DynamicBalancedRecallWeights: recall splits {missing} are not in"
                f" trainer.data. Available: {list(trainer.data)}.")
        return list(self.recall_split_names)

    def _get_confusion_matrices_provider(self, split_name) -> ConfusionMatricesProvider:
        """Returns the metric providing the per-attribute confusion matrices for `split_name`."""
        if split_name not in self._split_name_to_metric:
            self._split_name_to_metric[split_name] = _get_split_metric(
                self._trainer, split_name, ConfusionMatricesProvider, type(self).__name__)
        return self._split_name_to_metric[split_name]

    def _update_class_weights(self, split_name):
        """Recomputes the weights from the just-completed evaluation of `split_name`."""
        attr_to_class_stats = {
            attr: confusion_matrix_class_stats(cm.cpu())
            for attr, cm in self._get_confusion_matrices_provider(split_name)
            .get_confusion_matrices().items()}
        if not attr_to_class_stats:
            raise RuntimeError(
                f"DynamicBalancedRecallWeights: the metric for split '{split_name}' returned no"
                f" statistics. Ensure it has been updated with evaluation data.")

        if not self._reported_attrs_without_recalls:
            self._reported_attrs_without_recalls = True
            if missing := [a for a in self.attr_to_class_occurrence_counts
                           if a not in attr_to_class_stats]:
                log.warning(f"DynamicBalancedRecallWeights: the metric for '{split_name}' does"
                            f" not cover {', '.join(missing)}, which do have training class"
                            f" priors. They are weighted as if perfectly recalled.")

        if split_name == self.resolved_recall_split_names[0]:
            self._pooled_attr_to_class_stats = {}  # a new epoch's pass over the splits
        for attr, stats in attr_to_class_stats.items():
            pooled = self._pooled_attr_to_class_stats.get(attr)
            self._pooled_attr_to_class_stats[attr] = (
                dict(stats) if pooled is None
                else {k: pooled[k] + v for k, v in stats.items()})

        self.attr_to_class_weights = _calculate_attr_to_class_weights(
            self.attr_to_class_occurrence_counts,
            {attr: compute_class_recalls(stats)
             for attr, stats in self._pooled_attr_to_class_stats.items()})
        self._set_loss_class_weights()

    def _set_loss_class_weights(self):
        """Pushes the current weights into the loss, keyed by global attribute index."""
        self.loss.set_class_weights(
            {self.attr_to_index[attr]: w for attr, w in self.attr_to_class_weights.items()})

    @staticmethod
    def _check_loss_supports_class_weights(loss):
        for method in ("set_attrs_idx", "set_class_weights"):
            if not callable(getattr(loss, method, None)):
                raise TypeError(
                    "DynamicBalancedRecallWeights requires the configured loss to support"
                    f" {method}(). Use MultiAttributeCrossEntropyLoss or a compatible wrapper.")
        return loss

    def state_dict(self) -> dict:
        # Only the weights: they carry the previous epoch's recalls and cannot be
        # recovered from the data, whereas the occurrence counts are recomputed in
        # `initialize` -- persisting those would let a checkpoint restore stale counts
        # over freshly computed ones.
        return {"attr_to_class_weights": self.attr_to_class_weights}

    def load_state_dict(self, state_dict: dict):
        if "attr_to_class_weights" not in state_dict:
            raise KeyError(
                f"The DynamicBalancedRecallWeights state holds {sorted(state_dict)} but no"
                f" 'attr_to_class_weights', so it predates this version of the extension."
                f" Start the run from scratch instead of resuming.")
        restored_weights = state_dict["attr_to_class_weights"]
        # Otherwise the attributes without restored weights would be trained unweighted until
        # the next evaluation, e.g. after a change of the canonical attributes.
        if self.attr_to_index is not None and restored_weights.keys() != self.attr_to_index.keys():
            raise ValueError(
                f"The DynamicBalancedRecallWeights state weights {sorted(restored_weights)},"
                f" but this run weights {sorted(self.attr_to_index)}. Pass the attributes of"
                f" the checkpoint as attrs_to_include or start the run from scratch.")
        self.attr_to_class_weights = restored_weights
        if self.loss is not None:
            self._set_loss_class_weights()


ClassWeighting = Literal["inverse_frequency", "balanced_recall"]


class SingleAttributeClassWeights(TrainerExtension):
    """Weights the cross-entropy of a single-attribute classifier by class.

    The class occurrence counts are those of the targets of all ``train*`` splits.

    Args:
        weighting: 'inverse_frequency' keeps the weights `compute_inverse_class_frequencies`
            for the whole training. 'balanced_recall' starts from
            `compute_balanced_recall_class_weights` without recalls and recomputes the weights
            after each evaluation of the validation split, from its recalls.
        val_split_prefix: The first split whose name starts with it provides the recalls.

    Note:
        Requires datasets whose `info` has `class_count` and `targets` (the class index of
        each example), a loss with `set_class_weights()`, and for 'balanced_recall' a
        `ClassificationMetrics` among the metrics of the validation split.
    """

    def __init__(self, weighting: ClassWeighting, val_split_prefix: str = "val"):
        if weighting not in ("inverse_frequency", "balanced_recall"):
            raise ValueError(f"Unknown weighting {weighting!r}; expected 'inverse_frequency' or"
                             f" 'balanced_recall'.")
        self.weighting = weighting
        self.val_split_prefix = val_split_prefix
        self.class_occurrence_counts: np.ndarray | None = None
        self.class_weights: torch.Tensor | None = None
        self.recall_split_name: str | None = None
        self.loss = None
        self._trainer = None

    def initialize(self, trainer):
        if trainer.data is None:
            raise ValueError("SingleAttributeClassWeights requires trainer.data to be set.")
        self._trainer = trainer
        train_datasets = _get_all_train_datasets(trainer.data, type(self).__name__)
        self.class_occurrence_counts = compute_class_occurrence_counts_of_targets(
            [dataset.info.targets for dataset in train_datasets.values()],
            next(iter(train_datasets.values())).info.class_count)

        if not callable(getattr(trainer.loss, "set_class_weights", None)):
            raise TypeError("SingleAttributeClassWeights requires the configured loss to support"
                            " set_class_weights().")
        self.loss = trainer.loss
        self._set_class_weights(self._compute_class_weights(class_recalls=None))

        if self.weighting == "balanced_recall":
            self.recall_split_name = _get_first_split_name_with_prefix(
                trainer.data, self.val_split_prefix, type(self).__name__)

            @trainer.evaluation.epoch_completed.handler
            def on_evaluation_epoch_completed(state):
                if getattr(state, "split_name", None) == self.recall_split_name:
                    self._set_class_weights(self._compute_class_weights(
                        self._get_class_recalls(self.recall_split_name)))

    def _compute_class_weights(self, class_recalls: np.ndarray | None) -> torch.Tensor:
        if self.weighting == "inverse_frequency":
            return torch.tensor(compute_inverse_class_frequencies(self.class_occurrence_counts),
                                dtype=torch.float32)
        return compute_balanced_recall_class_weights(self.class_occurrence_counts, class_recalls)

    def _get_class_recalls(self, split_name: str) -> np.ndarray:
        """Returns the recalls from the just-completed evaluation of `split_name`."""
        metric = _get_split_metric(self._trainer, split_name, ClassificationMetrics,
                                   type(self).__name__)
        return compute_class_recalls(confusion_matrix_class_stats(metric.cm))

    def _set_class_weights(self, class_weights: torch.Tensor) -> None:
        self.class_weights = class_weights
        self.loss.set_class_weights(class_weights)

    def state_dict(self) -> dict:
        # The inverse-frequency weights follow from the data, so only the weights that carry
        # the recalls of the previous epoch are stored.
        return {"class_weights": self.class_weights} if self.weighting == "balanced_recall" else {}

    def load_state_dict(self, state_dict: dict):
        if self.weighting != "balanced_recall":
            return
        restored_weights = state_dict["class_weights"]
        if len(restored_weights) != len(self.class_occurrence_counts):
            raise ValueError(
                f"The SingleAttributeClassWeights state has weights for {len(restored_weights)}"
                f" classes, but the attribute has {len(self.class_occurrence_counts)}.")
        self._set_class_weights(restored_weights)
