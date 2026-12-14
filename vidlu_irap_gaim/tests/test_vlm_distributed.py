"""Tests of VLM fine-tuning with distributed training: 2 processes on the CPU (gloo), with a
stand-in for the classifier, so that no weights, network or GPU are needed.

The workers are module-level functions, because the processes are started with `spawn`.
"""
import types

import pytest
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import vidlu.utils.distributed as vud
from vidlu.utils.collections import NameDict
from vidlu_irap_gaim.vlm.finetuning.model import Qwen3VLClassifier
from vidlu_irap_gaim.vlm.finetuning.steps import VLMTrainStep

NUM_PROCESSES = 2


class _StubClassifier(nn.Module):
    """Has the interface of a VLM classifier that `VLMTrainStep` uses: `tokenize_batch`, which
    `DistributedDataParallel` doesn't expose, and a forward pass that returns the loss. The loss
    is the sum of the outputs of a linear layer for the images, so the gradient of the weight is
    the sum of the images."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.linear.weight)

    def tokenize_batch(self, images, prompts, responses, targets):
        return dict(input_ids=images, target=targets)

    def forward(self, input_ids):
        return NameDict(loss=self.linear(input_ids).sum())


def _make_batch(value: float) -> dict:
    return dict(image=torch.full((1, 3), value), prompt=["p"], response=["r"],
                target=torch.zeros(1, 1, dtype=torch.long))


def _check_training_step_with_gradient_accumulation():
    model = DistributedDataParallel(_StubClassifier())
    trainer = types.SimpleNamespace(
        model=model, optimizer=torch.optim.SGD(model.parameters(), lr=1.0))
    step = VLMTrainStep(amp=False, gradient_accumulation_steps=2)
    weight = model.module.linear.weight
    # The processes get different data.
    batch = _make_batch(float(vud.get_global_rank() + 1))

    step(trainer, batch)
    grads = vud.all_gather(weight.grad)
    assert not torch.equal(grads[0], grads[1]), "No averaging before the last accumulation step."
    assert torch.equal(weight, torch.zeros(1, 3)), "No optimizer step yet."

    step(trainer, batch)
    # Each process accumulated 2 * value / 2 (the loss is divided by the accumulation steps):
    # 1 and 2, averaged to 1.5, and SGD with a learning rate of 1 subtracts that.
    weights = vud.all_gather(weight.detach())
    assert torch.equal(weights[0], weights[1])
    assert torch.equal(weights[0], torch.full((1, 3), -1.5))


def test_the_training_step_averages_the_gradients_once_per_optimizer_step():
    vud.run_in_local_processes(_check_training_step_with_gradient_accumulation, NUM_PROCESSES)


def test_the_adapter_state_cannot_be_saved_through_a_parent_module():
    classifier = Qwen3VLClassifier()  # not loaded, so no weights are needed
    assert "_config" in classifier.state_dict()
    with pytest.raises(RuntimeError, match="parent module or a wrapper"):
        nn.Sequential(classifier).state_dict()
