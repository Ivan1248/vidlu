"""Tests of how data loader workers are seeded and of how data loaders are made distributed that
do not need a process group. Those that do are in `tests/training/test_distributed_training.py`.
"""
import random

import numpy as np
import pytest
import torch
import torch.utils.data as tud

import vidlu.data.utils.data_loaders as vdu
from vidlu.data import DataLoader
from vidlu.utils.rng import seed_global_rngs


class _NumpyRandomPerExample(tud.Dataset):
    """A dataset that returns a random number from the global NumPy RNG for each example. It is
    module-level, because the workers are started with `spawn` on Windows."""

    def __len__(self):
        return 4

    def __getitem__(self, index):
        return np.random.rand()


def test_numpy_random_numbers_of_workers_differ_between_passes():
    data_loader = DataLoader(_NumpyRandomPerExample(), batch_size=2, num_workers=1,
                             generator=torch.Generator().manual_seed(0))
    first, second = (torch.cat(list(data_loader)).tolist() for _ in range(2))
    assert first != second


def test_seed_global_rngs_is_reproducible_and_depends_on_all_of_the_entropy():
    def draw(entropy):
        seed_global_rngs(entropy)
        return torch.rand(1).item(), np.random.rand(), random.random()

    assert draw([5, 0]) == draw([5, 0])
    assert all(a != b for a, b in zip(draw([5, 0]), draw([5, 1])))


def test_a_data_loader_with_a_worker_init_fn_is_not_made_distributed():
    data_loader = tud.DataLoader(list(range(4)), worker_init_fn=lambda worker_id: None)
    with pytest.raises(ValueError, match="worker_init_fn"):
        vdu.make_data_loader_distributed(data_loader, torch.Generator())


@pytest.mark.parametrize("sampler_args", [dict(replacement=True), dict(num_samples=2)])
def test_a_random_sampler_that_does_not_sample_each_example_once_is_not_supported(sampler_args):
    dataset = list(range(4))
    data_loader = tud.DataLoader(dataset, sampler=tud.RandomSampler(dataset, **sampler_args))
    with pytest.raises(NotImplementedError, match="RandomSampler"):
        vdu.make_data_loader_distributed(data_loader, torch.Generator())


def test_the_data_loader_with_another_sampler_has_the_other_arguments():
    dataset = list(range(4))
    data_loader = tud.DataLoader(
        dataset, batch_size=3, num_workers=1, collate_fn=list, pin_memory=True, drop_last=True,
        timeout=7, generator=torch.Generator(), prefetch_factor=5, persistent_workers=True,
        in_order=False)
    sampler = tud.SequentialSampler(dataset)

    copy = vdu._with_sampler(data_loader, sampler, worker_init_fn=None)

    assert copy.sampler is sampler
    for name in vdu._COPIED_DATA_LOADER_ARGUMENTS:
        assert getattr(copy, name) == getattr(data_loader, name), name


def test_an_unknown_data_loader_argument_raises_an_error(monkeypatch):
    dataset = list(range(4))
    data_loader = tud.DataLoader(dataset)
    original_init = tud.DataLoader.__init__

    def init_with_a_new_argument(self, dataset, new_argument=None, **kwargs):
        original_init(self, dataset, **kwargs)

    monkeypatch.setattr(tud.DataLoader, "__init__", init_with_a_new_argument)
    with pytest.raises(TypeError, match="new_argument"):
        vdu._with_sampler(data_loader, tud.SequentialSampler(dataset), worker_init_fn=None)
