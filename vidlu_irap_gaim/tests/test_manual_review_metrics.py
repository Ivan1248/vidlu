"""Tests for the manual review metrics of `get_irap_metrics`: they are the values that
`irap_evaluation` computes from the distributions of all examples.

Synthetic logits and targets only: no model, no GPU.
"""

import math
import types

import irap_evaluation as ie
import numpy as np
import pytest
import torch

from vidlu.utils.collections import NameDict
from vidlu_irap_gaim.metrics import ManualReviewMetrics, get_irap_metric_names, get_irap_metrics

MRP = ie.MANUAL_REVIEW_PROPORTION_METRIC
CLASS_COUNTS = {"x": 4, "y": 2}


def make_irap_metrics(output_kind="logits"):
    info = types.SimpleNamespace(attr_to_value_to_class_idx=dict.fromkeys(CLASS_COUNTS))
    return get_irap_metrics(types.SimpleNamespace(info=info),
                            class_counts=tuple(CLASS_COUNTS.values()),
                            attrs_to_include=tuple(CLASS_COUNTS), output_kind=output_kind)


def make_examples(num_examples=600, seed=0):
    """Makes logits that mostly favor the target, and targets with missing labels for 'x'."""
    g = torch.Generator().manual_seed(seed)
    target = torch.stack([torch.randint(c, (num_examples,), generator=g)
                          for c in CLASS_COUNTS.values()], dim=1)
    outs = tuple(torch.randn(num_examples, c, generator=g)
                 + 1.5 * torch.nn.functional.one_hot(target[:, i], c)
                 for i, c in enumerate(CLASS_COUNTS.values()))
    target[::7, 0] = -1
    return NameDict(out=outs, target=target)


def compute_expected_manual_review_proportions(examples) -> dict[str, float]:
    """Maps each attribute to the manual review proportion of the float32 softmax of all examples,
    as stored in a prediction file."""
    result = {}
    for i, (attr, class_count) in enumerate(CLASS_COUNTS.items()):
        logits = examples.out[i].double().numpy()
        exp = np.exp(logits - logits.max(1, keepdims=True))
        probs = (exp / exp.sum(1, keepdims=True)).astype(np.float32)
        statistics = ie.compute_classification_statistics(
            examples.target[:, i].numpy(), probs.argmax(1), class_count, probs=probs)
        result[attr] = ie.compute_manual_review_proportion(
            ie.compute_review_curve(statistics), ie.MANUAL_REVIEW_TARGET_MF1).item()
    return result


@pytest.mark.parametrize("output_kind", ["logits", "probs"])
def test_manual_review_proportions_of_batches_are_those_of_irap_evaluation(output_kind):
    examples = make_examples()
    expected = compute_expected_manual_review_proportions(examples)
    assert all(0 < v < 1 for v in expected.values())  # A review is needed, but not of everything.

    metrics = make_irap_metrics(output_kind)
    for batch_indices in torch.arange(len(examples.target)).split(64):
        outs = tuple(out[batch_indices] for out in examples.out)
        if output_kind == "probs":
            outs = tuple(out.double().softmax(1) for out in outs)
        metrics.update(NameDict(out=outs, target=examples.target[batch_indices]))
    result = metrics.compute()

    assert result[MRP] == pytest.approx(expected, abs=1e-12)
    assert result["a" + MRP] == pytest.approx(np.mean(list(expected.values())))

    metrics.reset()
    assert all(math.isnan(v) for v in metrics.compute()[MRP].values())


def test_no_review_is_needed_for_correct_predictions():
    target = torch.tensor([0, 1, 2, 1, -1])
    metric = ManualReviewMetrics(class_count=3, output_kind="logits")
    metric.update(NameDict(out=5 * torch.nn.functional.one_hot(target.clamp(min=0), 3).float(),
                           target=target))
    assert metric.compute() == {MRP: 0.0}


def test_hard_outputs_have_no_manual_review_metrics():
    assert not any(MRP in name for name in get_irap_metric_names(output_kind="hard"))
    assert {MRP, "a" + MRP} <= set(get_irap_metric_names(output_kind="probs"))
    metrics = make_irap_metrics("hard")
    metrics.update(make_examples())
    assert MRP not in metrics.compute()
    with pytest.raises(ValueError, match="output_kind='hard'"):
        ManualReviewMetrics(class_count=3, output_kind="hard")
