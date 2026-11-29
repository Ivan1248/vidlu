"""Tests of `losses.MultiAttributeCrossEntropyLoss` and `losses.ClassWeightedCrossEntropyLoss`."""

import pytest
import torch
import torch.nn.functional as F

from vidlu_irap_gaim.losses import ClassWeightedCrossEntropyLoss, MultiAttributeCrossEntropyLoss


def _make_outputs() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    return torch.randn(2, 3), torch.randn(2, 4)


def test_an_attribute_without_labeled_targets_is_left_out_of_the_mean():
    outputs = _make_outputs()
    targets = torch.tensor([[0, -1], [2, -1]])
    assert torch.allclose(MultiAttributeCrossEntropyLoss()(outputs, targets),
                          F.cross_entropy(outputs[0], targets[:, 0]))


def test_an_attribute_whose_targets_have_no_class_weight_is_left_out_of_the_mean():
    outputs = _make_outputs()
    targets = torch.tensor([[0, 1], [2, 2]])
    loss_f = MultiAttributeCrossEntropyLoss()
    loss_f.set_class_weights({1: torch.tensor([1.0, 0.0, 0.0, 1.0])})
    assert torch.allclose(loss_f(outputs, targets), F.cross_entropy(outputs[0], targets[:, 0]))


def test_a_batch_without_labeled_targets_gives_a_zero_loss():
    loss = MultiAttributeCrossEntropyLoss()(_make_outputs(), torch.full((2, 2), -1))
    assert loss.item() == 0.0


def test_nan_outputs_give_a_nan_loss():
    outputs = (torch.full((2, 3), torch.nan), _make_outputs()[1])
    loss = MultiAttributeCrossEntropyLoss()(outputs, torch.tensor([[0, 1], [2, 3]]))
    assert loss.isnan()


def test_class_weighted_cross_entropy():
    torch.manual_seed(0)
    logits, target = torch.randn(8, 3), torch.tensor([0, 1, 2, 0, 1, 2, 0, -1])
    loss = ClassWeightedCrossEntropyLoss()
    assert loss(logits, target) == pytest.approx(
        F.cross_entropy(logits, target, ignore_index=-1))
    weights = torch.tensor([1.0, 2.0, 5.0])
    loss.set_class_weights(weights)
    assert loss(logits, target) == pytest.approx(
        F.cross_entropy(logits, target, weight=weights, ignore_index=-1))
    with pytest.raises(ValueError, match="another attribute"):
        loss(torch.randn(8, 2), torch.zeros(8, dtype=torch.int64))
