"""The iRAP evaluation protocol: which metrics, over which attributes.

The metrics are computed by `vidlu.metrics.MultiAttributeClassificationMetrics`. This module selects metric
names and thresholds, maps iRAP attribute names to output indices and class counts, and adds the
manual review metrics of `irap_evaluation`.
"""

from collections.abc import Sequence

import irap_evaluation as ie
import numpy as np
import torch

from vidlu.metrics import (
    SUPPORT_SUFFIX,
    AccumulatingMetric,
    AttributeSpec,
    ClassificationMetrics,
    DistributionMetricKind,
    MultiAttributeClassificationMetrics,
    OutputKind,
)
from vidlu.utils.collections import NameDict

# iRAP evaluation metric names and defaults.
IRAP_ATTRIBUTE_METRIC_NAMES = ("mF1", "mP", "mR", "MCC")
IRAP_MAIN_METRIC = "mF1"  # "amF1" for the multi-attribute models
# Macro averages over the classes present in the split, as in Kačan et al. (2025), rather than
# counting absent classes as 0.
IRAP_IGNORE_MISSING_CLASSES = True
# Default minimum class support thresholds for restricted metrics (_suppN).
IRAP_CLASS_SUPPORT_THRESHOLDS = (5, 10)


class ManualReviewMetrics(AccumulatingMetric):
    """Computes the manual review proportion of one attribute
    (`irap_evaluation.MANUAL_REVIEW_PROPORTION_METRIC`, e.g. 'MRP90') with `irap_evaluation`,
    so that it is the value that `irap-eval` computes from a prediction file of the same outputs.

    The targets and predicted distributions of all examples are kept until `compute`, because
    the confidence bins of `irap_evaluation.compute_review_curve` are quantiles of the
    confidences of all examples. Means over classes are those of the iRAP protocol
    (`IRAP_IGNORE_MISSING_CLASSES`).

    Args:
        class_count: Number of classes.
        output_kind: What `get_output` returns: 'logits' or 'probs'.
        get_target, get_output: Extract the (N,) integer targets, with -1 for a missing label,
            and the (N, C) outputs from the iteration result.
        metrics: Names of the metrics to return from `compute`.
    """

    def __init__(self, class_count: int, output_kind: OutputKind,
                 get_target=lambda r: r.target, get_output=lambda r: r.out,
                 metrics: Sequence[str] = (ie.MANUAL_REVIEW_PROPORTION_METRIC,)):
        if output_kind == "hard":
            raise ValueError("The manual review metrics need predicted class distributions, but"
                             " output_kind='hard' says the outputs are one-hot.")
        self.class_count = class_count
        self.output_kind = output_kind
        self.get_target = get_target
        self.get_output = get_output
        self.metrics = metrics
        self.reset()

    def reset(self):
        self._target_batches, self._probs_batches = [], []

    @torch.no_grad()
    def update(self, iter_result):
        target = self.get_target(iter_result).flatten()
        out = self.get_output(iter_result)
        if out.shape != (target.shape[0], self.class_count):
            raise ValueError(f"Expected outputs of shape {(target.shape[0], self.class_count)},"
                             f" got {tuple(out.shape)}.")
        out = out.double()
        # A float64 softmax stored as float32, like the distributions of a prediction file
        # (`irap_evaluation.Predictions.from_logits`), so that the confidences are in the same
        # order and equal where they are equal there.
        probs = (out.softmax(1) if self.output_kind == "logits" else out).float()
        # The unlabeled examples are dropped in `compute`: boolean indexing here would wait for
        # the device in every training step.
        self._target_batches.append(target)
        self._probs_batches.append(probs)

    @torch.no_grad()
    def compute(self, metrics: Sequence[str] | None = None) -> dict[str, float]:
        """Computes `metrics` (default: the configured ones), NaN without a labeled example."""
        if self._target_batches:
            targets = torch.cat(self._target_batches).cpu().numpy()
            is_labeled = targets != -1
            targets = targets[is_labeled]
            probs = torch.cat(self._probs_batches).cpu().numpy()[is_labeled]
        else:
            targets = np.zeros(0, dtype=np.int64)
            probs = np.zeros((0, self.class_count), dtype=np.float32)
        statistics = ie.compute_classification_statistics(
            targets, probs.argmax(1), self.class_count, probs=probs)
        computed = ie.compute_classification_metrics(
            statistics, self.metrics if metrics is None else metrics,
            ignore_missing_classes=IRAP_IGNORE_MISSING_CLASSES)
        return {name: value.item() for name, value in computed.items()}

    def __repr__(self):
        return (f"{type(self).__name__}(class_count={self.class_count},"
                f" output_kind={self.output_kind!r}, metrics={self.metrics})")


MANUAL_REVIEW_METRIC_KIND = DistributionMetricKind(
    frozenset({ie.MANUAL_REVIEW_PROPORTION_METRIC}), ManualReviewMetrics)

# The metrics of one attribute that its confusion matrix gives, and whose averages over
# attributes `get_irap_metrics` reports as `a<name>`.
_IRAP_ATTRIBUTE_CONFUSION_MATRIX_METRIC_NAMES = (*IRAP_ATTRIBUTE_METRIC_NAMES, "A")


def get_irap_metric_names(min_class_supports: Sequence[int] = IRAP_CLASS_SUPPORT_THRESHOLDS,
                          output_kind: OutputKind = "logits") -> tuple[str, ...]:
    """The metric names `get_irap_metrics` requests: attribute averages, then per-attribute
    metrics.

    The attribute averages are scalars: those of the per-attribute metrics (the macro metrics
    and the chance-corrected `MCC`) and of accuracy, for probabilistic outputs the proper
    scoring rules `aNLL`, `aBrier` and the class-balanced `amNLL`, and per support threshold the
    restricted `amF1_suppN` (and `amNLL_suppN`) beside the unrestricted ones, so that the two
    can be compared directly rather than one replacing the other. For probabilistic outputs, the
    last average is the manual review proportion (`ManualReviewMetrics`). The per-attribute
    metrics are dicts (attribute -> value). `nc_suppN` is the number of classes entering a
    restricted mean, without which it cannot be read.
    """
    outputs_are_distributions = output_kind != "hard"
    averaged = ["a" + name for name in _IRAP_ATTRIBUTE_CONFUSION_MATRIX_METRIC_NAMES]
    per_attribute = ["mF1", "A", "n", "MCC"]
    if outputs_are_distributions:
        averaged += ["aNLL", "aBrier", "amNLL"]
        per_attribute += ["NLL", "Brier", "mNLL"]
    for n in min_class_supports:
        averaged.append(f"a{IRAP_MAIN_METRIC}{SUPPORT_SUFFIX}{n}")
        per_attribute += [f"{IRAP_MAIN_METRIC}{SUPPORT_SUFFIX}{n}", f"nc{SUPPORT_SUFFIX}{n}"]
        if outputs_are_distributions:
            averaged.append(f"amNLL{SUPPORT_SUFFIX}{n}")
    if outputs_are_distributions:
        averaged.append("a" + ie.MANUAL_REVIEW_PROPORTION_METRIC)
        per_attribute.append(ie.MANUAL_REVIEW_PROPORTION_METRIC)
    return (*averaged, *per_attribute)


def get_irap_metrics(
    dataset,
    class_counts: tuple[int, ...] | None = None,
    attrs_to_include: tuple[str, ...] | None = None,
    min_class_supports: Sequence[int] = IRAP_CLASS_SUPPORT_THRESHOLDS,
    output_kind: OutputKind = "logits",
) -> MultiAttributeClassificationMetrics:
    """Creates the iRAP evaluation metric over the canonical attribute subset.

    Args:
        dataset: Dataset whose `info.attr_to_value_to_class_idx` gives the attribute order
            (and thus the output indices) and whose `info.attr_to_num_labeled` tells which
            attributes have labels.
        class_counts: Number of classes per attribute in the dataset's attribute order.
            None uses `dataset.info.class_counts`.
        attrs_to_include: Attribute names to evaluate. None means the canonical subset
            (`irap_data.attrs.get_attrs_to_include`) minus the attributes with no labeled
            example in `dataset` (e.g. IRAP-Vietnam's BH-only attributes), which would
            otherwise score NaN from an empty confusion matrix.
        min_class_supports: Support thresholds for the restricted variants of the main
            metric; see `get_irap_metric_names`. Pass `()` for the unrestricted metrics only.
        output_kind: What the evaluation step puts in `iter_result.out`: 'logits'
            (`SupervisedStep`, the default), 'probs' (`MultiScaleSupervisedStep`) or 'hard'
            (one-hot pseudo-logits: VLM text parsing, random baselines). The eval steps
            declare theirs as `output_kind`, but metrics come from `--metrics`, not from the
            trainer, so nothing compares the two. A wrong value gives wrong `NLL`/`Brier` and
            manual review proportions, silently for 'logits' vs 'probs'.
            With 'hard' the metrics of predicted distributions are left out.
    """
    from irap_data.attrs import (
        filter_labeled_attrs,
        get_attrs_to_include,
        map_attr_names_to_indices,
    )

    if class_counts is None:
        if not hasattr(dataset, "info") or not hasattr(dataset.info, "class_counts"):
            raise ValueError("Dataset must have info.class_counts or class_counts must be provided")
        class_counts = dataset.info.class_counts

    if attrs_to_include is None:
        attrs_to_include = filter_labeled_attrs(
            get_attrs_to_include(), dataset.info.attr_to_num_labeled)

    indices = map_attr_names_to_indices(attrs_to_include,
                                        dataset.info.attr_to_value_to_class_idx.keys())
    attributes = {}
    for name, idx in zip(attrs_to_include, indices):
        if idx >= len(class_counts):
            raise ValueError(f"Attribute {name!r} has index {idx}, but class_counts has only"
                             f" {len(class_counts)} entries.")
        attributes[name] = AttributeSpec(index=idx, class_count=class_counts[idx])

    return MultiAttributeClassificationMetrics(
        attributes, metrics=get_irap_metric_names(min_class_supports, output_kind),
        output_kind=output_kind, ignore_missing_classes=IRAP_IGNORE_MISSING_CLASSES,
        extra_distribution_metric_kinds=(MANUAL_REVIEW_METRIC_KIND,))


def get_irap_attribute_metric_names(output_kind: OutputKind = "logits") -> tuple[str, ...]:
    """Returns the names of the metrics of one attribute whose averages over attributes
    `get_irap_metrics` reports as `a<name>`: `IRAP_ATTRIBUTE_METRIC_NAMES`, the accuracy `A`, and
    for predicted distributions the manual review proportion."""
    names = _IRAP_ATTRIBUTE_CONFUSION_MATRIX_METRIC_NAMES
    return names if output_kind == "hard" else (*names, ie.MANUAL_REVIEW_PROPORTION_METRIC)


def get_irap_attribute_metrics(class_count: int,
                               output_kind: OutputKind = "logits") -> list[AccumulatingMetric]:
    """Creates the iRAP evaluation metrics of a single attribute, with the definitions of
    `get_irap_metrics`.

    Together they compute `get_irap_attribute_metric_names(output_kind)` and the number of
    examples `n`.

    Args:
        class_count: Number of classes of the attribute.
        output_kind: What the evaluation step puts in `iter_result.out`, see `get_irap_metrics`.
    """
    metrics = [ClassificationMetrics(class_count=class_count,
                                     metrics=(*_IRAP_ATTRIBUTE_CONFUSION_MATRIX_METRIC_NAMES, "n"),
                                     ignore_missing_classes=IRAP_IGNORE_MISSING_CLASSES)]
    if output_kind != "hard":
        metrics.append(ManualReviewMetrics(class_count, output_kind))
    return metrics


def compute_irap_attribute_metrics(targets: torch.Tensor, outputs: torch.Tensor, class_count: int,
                                   output_kind: OutputKind = "logits") -> dict[str, float]:
    """Computes the metrics of `get_irap_attribute_metrics` for the outputs of one attribute.

    Args:
        targets: (N,) class indices.
        outputs: (N, C) outputs of the kind `output_kind`.

    Returns:
        Metric name -> value, for `get_irap_attribute_metric_names(output_kind)` and `n`.
    """
    iter_result = NameDict(target=targets, out=outputs)
    values = {}
    for metric in get_irap_attribute_metrics(class_count, output_kind):
        metric.update(iter_result)
        values.update(metric.compute())
    return values
