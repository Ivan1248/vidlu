"""Tests of distributed training with 2 processes on the CPU (gloo).

The workers are module-level functions, because the processes are started with `spawn`.
"""
from functools import partial
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import vidlu.data.utils.data_loaders as vdu
import vidlu.torch_utils as vtu
import vidlu.training.steps as vts
import vidlu.utils.distributed as vud
from vidlu.experiments.experiment import get_device
from vidlu.modules.losses import nll_loss_l
from vidlu.training.checkpoint_manager import Checkpoint, CheckpointManager
from vidlu.training.trainers import Trainer

NUM_PROCESSES = 2


def _make_trainer(model, distributed, batch_size=1):
    return Trainer(model=model, loss=nll_loss_l, eval_step=vts.supervised_eval_step,
                   train_step=vts.supervised_train_step, epoch_count=1, batch_size=batch_size,
                   optimizer_f=partial(torch.optim.SGD, lr=0.1), distributed=distributed)


def _labels(data_loader) -> list[int]:
    """Return the labels of one pass, which are the indices of the examples."""
    return torch.cat([y for _, y in data_loader]).tolist()


def _check_gradient_sync():
    torch.manual_seed(0)
    model = DistributedDataParallel(nn.Linear(3, 1))
    # The gradient of the weight is the input, which differs between the processes.
    x = torch.full((1, 3), float(vud.get_global_rank() + 1))

    with vtu.gradient_sync(model, enabled=False):
        model(x).sum().backward()
    grads = vud.all_gather(model.module.weight.grad)
    assert not torch.equal(grads[0], grads[1]), "Without sync, each process keeps its gradient."

    with vtu.gradient_sync(model, enabled=True):
        model(x).sum().backward()
    # Accumulated 2 * 1 and 2 * 2 in the two processes, averaged.
    assert torch.equal(model.module.weight.grad, torch.full((1, 3), 3.))


def test_gradients_are_averaged_only_when_sync_is_enabled():
    vud.run_in_local_processes(_check_gradient_sync, NUM_PROCESSES)


def test_an_explicit_device_in_distributed_training_raises_an_error():
    with pytest.raises(ValueError):
        get_device("cuda:0", distributed=True)


def test_unwrap_from_data_parallel_returns_the_wrapped_module():
    model = nn.Linear(3, 1)
    assert vtu.unwrap_from_data_parallel(model) is model
    assert vtu.unwrap_from_data_parallel(nn.DataParallel(nn.DataParallel(model))) is model


def _check_trainer_state_and_data():
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    trainer = _make_trainer(DistributedDataParallel(model), distributed=True)

    state = trainer.state_dict()
    assert set(state["model"]) == {"weight", "bias"}, "The state is that of the unwrapped model."
    plain_trainer = _make_trainer(nn.Linear(3, 2), distributed=False)
    plain_trainer.load_state_dict(state)
    assert torch.equal(plain_trainer.model.weight, model.weight)
    trainer.load_state_dict(plain_trainer.state_dict())

    dataset = [(torch.zeros(3), i) for i in range(8)]
    full = trainer.get_data_loader(dataset, batch_size=2, shuffle=False, drop_last=False,
                                   num_workers=0)
    assert sum(len(y) for _, y in full) == 8, "Every process evaluates all of the data."

    # Training: each process gets its own half, with the batch size divided by 2.
    trainer.batch_size = 2
    for shuffle, deterministic in [(False, False), (True, False), (True, True)]:
        trainer.deterministic = deterministic
        part = trainer.get_training_data_loader(dataset, shuffle=shuffle, num_workers=0)
        assert [len(y) for _, y in part] == [1] * 4
        all_indices = torch.cat(vud.all_gather(torch.tensor(_labels(part))))
        assert sorted(all_indices.tolist()) == list(range(8))


def test_the_trainer_state_and_how_the_data_are_split_over_the_processes():
    vud.run_in_local_processes(_check_trainer_state_and_data, NUM_PROCESSES)


def _check_that_the_order_continues_from_the_generator_state():
    torch.manual_seed(0)  # `train_rng` is seeded from it and must be the same in all processes.
    trainer = _make_trainer(DistributedDataParallel(nn.Linear(3, 2)), distributed=True,
                            batch_size=2)
    dataset = [(torch.zeros(3), i) for i in range(16)]
    initial_state = trainer.train_rng.get_state()
    data_loader = trainer.get_training_data_loader(dataset, num_workers=0)
    first, second = _labels(data_loader), _labels(data_loader)
    assert first != second, "The order differs between passes."

    # As when training is resumed: the generator state is restored and the data loader is new.
    trainer.train_rng.set_state(initial_state)
    assert _labels(trainer.get_training_data_loader(dataset, num_workers=0)) == first

    # The samplers of a composite data loader get different orders.
    zip_loader = trainer.get_training_data_loader(dataset, dataset, num_workers=0)
    labels_of_components = [torch.cat([b[1] for b in batches]).tolist()
                            for batches in zip(*zip_loader)]
    assert labels_of_components[0] != labels_of_components[1]


def test_the_order_of_the_training_data_continues_from_the_generator_state():
    vud.run_in_local_processes(_check_that_the_order_continues_from_the_generator_state,
                               NUM_PROCESSES)


def _check_that_different_generator_states_raise_an_error():
    dataset = [(torch.zeros(3), i) for i in range(4)]
    generator = torch.Generator().manual_seed(vud.get_global_rank())
    data_loader = vdu.make_data_loader_distributed(
        torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True), generator)
    with pytest.raises(RuntimeError, match="different states"):
        iter(data_loader)


def test_different_generator_states_in_the_processes_raise_an_error():
    vud.run_in_local_processes(_check_that_different_generator_states_raise_an_error,
                               NUM_PROCESSES)


def _check_that_workers_of_processes_are_seeded_differently():
    torch.manual_seed(0)  # `train_rng` is seeded from it and must be the same in all processes.
    trainer = _make_trainer(DistributedDataParallel(nn.Linear(3, 2)), distributed=True,
                            batch_size=2)
    dataset = [(torch.zeros(3), i) for i in range(4)]
    # The workers of each process return a random number for each example.
    data_loader = trainer.get_training_data_loader(_RandomPerExample(dataset), shuffle=False,
                                                   num_workers=1)
    randoms = torch.cat([r for r, _ in data_loader])
    gathered = vud.all_gather(randoms)
    assert not torch.equal(gathered[0], gathered[1])


class _RandomPerExample(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return torch.rand(1), self.dataset[index][1]


def test_the_data_loader_workers_of_the_processes_get_different_seeds():
    vud.run_in_local_processes(_check_that_workers_of_processes_are_seeded_differently,
                               NUM_PROCESSES)


def _check_only_the_main_process_writes_checkpoints(root):
    num_writes = 0
    original_save = Checkpoint.save

    def counting_save(self, path):
        nonlocal num_writes
        num_writes += 1
        original_save(self, path)

    Checkpoint.save = counting_save
    cpman_f = partial(CheckpointManager, checkpoints_root=root, experiment_name="test",
                      n_recent_kept=1, writes_files=vud.is_main_process())
    cpman = cpman_f()
    for i in range(3):
        cpman.save(dict(i=i), dict(i=i))

    assert cpman.saved == ["2"], "Every process keeps the same list of checkpoints."
    # After the barrier at the end of `save`, the checkpoint is written and the others removed.
    assert [p.name for p in (Path(root) / "test").iterdir()] == ["2"]
    assert cpman.load_last()[0] == dict(i=2)
    num_writes_per_process = vud.all_gather(torch.tensor(num_writes))
    assert [n.item() for n in num_writes_per_process] == [3, 0]

    # Every process reads the checkpoints before the main process deletes them.
    restarted = cpman_f(start_mode="restart")
    assert restarted.saved == []
    vud.synchronize()
    assert not (Path(root) / "test").exists()


def test_only_the_main_process_writes_and_removes_checkpoints(tmp_path):
    vud.run_in_local_processes(_check_only_the_main_process_writes_checkpoints, NUM_PROCESSES,
                               args=(str(tmp_path),))
