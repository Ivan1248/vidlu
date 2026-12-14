import copy
import typing as T
from vidlu.utils.func import partial
import dataclasses as dc
from dataclasses import dataclass, InitVar
import logging
from warnings import warn
import os

import torch
from torch import nn

import vidlu.utils.distributed as vud
from vidlu.data import DataLoader, Dataset
import vidlu.data.utils as vdu
import vidlu.modules.utils as vmu
import vidlu.torch_utils as vtu
from vidlu.optim.lr_schedulers import ConstLR
from vidlu.utils.func import params, Empty, Required
from vidlu.utils.collections import NameDict
from vidlu.utils.misc import Event, Stopwatch, broadcast
from vidlu.utils.rng import get_rng_state, set_rng_state, to_cpu
import vidlu.configs.training as vct
from vidlu.training.extensions import TrainerExtension


# EpochLoop based on Ignite Engine #################################################################

def _to_hours_mins_secs(t_s):
    """Converts seconds to hours, minutes, and seconds."""
    m, s = divmod(t_s, 60)
    h, m = divmod(m, 60)
    return h, m, s


class IterState(NameDict):
    """An object that is used to pass internal and user-defined state between event handlers"""

    def __init__(self, **kwargs):
        super().__init__()
        self.reset(**kwargs)

    def reset(self, **kwargs):
        self.iteration = -1
        self.abs_iteration = -1
        self.epoch = -1
        self.result = None
        self.batch = None
        self.batch_count = None
        self.update(**kwargs)


class EpochLoop(object):
    """Runs a given process_function over each batch and emits events..

    Based on Ignite Engine (https://pytorch.org/ignite).

    Args:
        step (Callable): A procedure receiving a handle to the engine
            and the current batch in each iteration, and returns data to be
            stored in the engine's state.

    Example usage:

    .. code-block:: python

        def train_and_store_loss(engine, batch):
            inputs, targets = batch
            outputs = model(inputs)
            loss = loss_fn(outputs, targets).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            return loss.item()

        engine = EpochLoop(train_and_store_loss)
        engine.run(data_loader)
    """

    def __init__(self, step):
        self.logger = logging.getLogger(f"{__name__}.{type(self).__name__}")
        self.logger.addHandler(logging.NullHandler())
        self.step = step
        self.should_terminate = False
        self.should_terminate_epoch = False
        self.state = IterState()

        # events
        self.started = Event()
        self.completed = Event()
        self.epoch_started = Event()
        self.epoch_completed = Event()
        self.iter_started = Event()
        self.iter_completed = Event()

    def terminate(self):
        """Sends a signal for completely terminating after the current iteration.
        """
        self.logger.info(
            "Terminate signaled. Epoch loop will stop after current iteration is finished.")
        self.should_terminate = True

    def terminate_epoch(self):
        """Sends a signal for terminating the current epoch after the current iteration.
        """
        self.logger.info("Terminate current epoch is signaled. Current epoch iteration will stop"
                         + " after current iteration is finished.")
        self.should_terminate_epoch = True

    def _run_once_on_dataset(self):
        for i, batch in enumerate(self.state.data_loader):
            self.state.batch = batch
            self.iter_started(self.state)

            self.state.result = self.step(self, batch)

            self.state.iteration = i
            self.state.abs_iteration += 1
            self.iter_completed(self.state)
            del self.state.batch, self.state.result

            if self.should_terminate or self.should_terminate_epoch:
                break
        self.should_terminate_epoch = False  # `should_terminate` is cleared by `run`

    def run(self, data, max_epochs=1, restart=True, **kwargs):
        """Runs the `process_function` over the passed data.

        Args:
            data (Iterable): 1 or more collections of batches allowing repeated
                iteration (e.g. list or `DataLoader`).
            max_epochs (int, optional): max epochs to run for (default: 1)
            restart (bool, optional): whether to reset the training state before
                running. Default: `True`.
            **kwargs (dict): additional data to be stored in the state.
        Returns:
            IterState: output state
        """
        if restart or self.state is None:
            self.state.reset(metrics={})

        self.state.update(data_loader=data, max_epochs=max_epochs, batch_count=len(data), **kwargs)

        self.logger.info(f"Epoch loop run starting with max_epochs={max_epochs}.")
        with Stopwatch() as sw_total:
            self.started(self.state)

            if self.state.epoch + 1 >= max_epochs:
                warn("All epochs are already completed.")

            while self.state.epoch + 1 < max_epochs and not self.should_terminate:
                self.state.epoch += 1
                self.epoch_started(self.state)

                with Stopwatch() as sw_epoch:
                    self._run_once_on_dataset()

                hours, mins, secs = _to_hours_mins_secs(sw_epoch.time)
                self.logger.info(
                    f"Epoch {self.state.epoch} completed after {hours:02}:{mins:02}:{secs:02}.")
                self.epoch_completed(self.state)

            self.should_terminate = False  # so that a later `run` is not stopped immediately
            self.completed(self.state)

        hours, mins, secs = _to_hours_mins_secs(sw_total.time)
        self.logger.info(f"Epoch loop run completed after {hours:02}:{mins:02}:{secs:02}.")

        return self.state

    def state_dict(self):
        return dict(epoch=self.state.epoch)

    def load_state_dict(self, state_dict):
        self.state.epoch = state_dict['epoch']


# Batch preparation ################################################################################

def default_prepare_batch(batch, feature_type=torch.Tensor, device=None, non_blocking=False):
    """Moves every tensor in a batch to the relevant device.

    Recurses into nested mappings and sequences, so a batch whose entries are themselves
    collections of tensors (e.g. one entry per input modality) is moved whole. Entries
    that are not tensors or collections (ids, strings, other metadata) pass through at
    any depth; only the batch itself is required to be of a supported type, which catches
    a caller passing something that is not a batch.
    """
    if not (isinstance(batch, feature_type) or hasattr(type(batch), "items")
            or (isinstance(batch, T.Sequence) and not isinstance(batch, (str, bytes)))):
        raise TypeError(f"Invalid batch type {type(batch)}")
    return vtu.map_tensors(batch, lambda x: x.to(device=device, non_blocking=non_blocking), 
                           feature_type=feature_type)


# Evaluator and trainer ############################################################################

NUM_WORKERS = int(os.environ.get("VIDLU_NUM_WORKERS",
                                 max(4, min(12, os.cpu_count() // 8))))  # TODO: per GPU
print(f"{NUM_WORKERS=}")


@dataclass
class Evaluator:
    model: nn.Module = Required
    loss: T.Callable = Required
    prepare_batch: T.Callable = default_prepare_batch
    data_loader_f: vdu.TMultiDataLoaderF = partial(
        vdu.auto_data_loader, dl_f=DataLoader, multi_dl_f='zip', num_workers=NUM_WORKERS,
        shuffle=True)
    deterministic: bool = False
    batch_size: T.Union[int, T.Sequence[int]] = 1
    # A single metrics list applies to every split and to the training-progress
    # display. A mapping {split_name: metrics} instead selects metrics per evaluation
    # split (`split_name` passed to `eval`); a split not in the mapping — training,
    # `val_quick`, any unlisted split — falls back to the first entry.
    metrics: T.Union[list, T.Mapping[str, list]] = dc.field(default_factory=list)
    eval_step: T.Callable = Required
    eval_sync: bool = bool(
        int(os.environ.get("VIDLU_SYNCHRONIZE_STEP", 1))) and torch.cuda.is_available()
    distributed: bool = False

    def __post_init__(self):
        self.prepare_batch = partial(self.prepare_batch, device=vmu.get_device(self.model),
                                     non_blocking=False)

        def put_metrics_into_state():
            split_name = getattr(self.evaluation.state, 'split_name', None)
            self.evaluation.state.metrics = self.get_metric_values(split_name)

        def evaluation(engine, batch):
            return self._run_step(self.eval_step, batch, synchronize=self.eval_sync)

        def reset_metrics(state: IterState):
            return self._reset_metrics(getattr(state, 'split_name', None))

        self.evaluation = EpochLoop(evaluation)
        self.evaluation.started.add_handler(reset_metrics)
        self.evaluation.iter_completed.add_handler(self._update_metrics)
        self.evaluation.epoch_completed.add_handler(lambda _: put_metrics_into_state())
        # Also reset after the evaluation, so that training, which can share the metric objects,
        # does not add to the evaluation's counts. On `completed`, because some `epoch_completed`
        # handlers read the metric objects. The computed values remain in `state.metrics`.
        self.evaluation.completed.add_handler(reset_metrics)

    def get_metrics(self, split_name=None):
        """The metric objects active for `split_name`: `self.metrics` if it is a list,
        else the mapping's entry for that split, or its first entry as a fallback."""
        m = self.metrics
        if not isinstance(m, T.Mapping):
            return m
        return m[split_name] if split_name in m else next(iter(m.values()))

    @torch.no_grad()
    def _reset_metrics(self, split_name=None):
        for m in self.get_metrics(split_name):
            m.reset()

    @torch.no_grad()
    def _update_metrics(self, state):
        for m in self.get_metrics(getattr(state, 'split_name', None)):
            m.update(state.result)

    @torch.no_grad()
    def get_metric_values(self, split_name=None, *, reset=False):
        metric_evals = dict()
        for m in self.get_metrics(split_name):
            value = m.compute()
            metric_evals.update(value if isinstance(value, dict) else {m.name: value.compute()})
        if reset:
            self._reset_metrics(split_name)
        return metric_evals

    def _run_step(self, step, batch, synchronize=False):
        batch = self.prepare_batch(batch)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if synchronize:
            torch.cuda.synchronize()
        with Stopwatch() as sw:
            output = step(self, batch)
            if synchronize:
                torch.cuda.synchronize()
        output['freq'] = 1 / sw.time
        if isinstance(output, T.MutableMapping) and torch.cuda.is_available():
            output['mem'] = torch.cuda.max_memory_allocated() // 2 ** 20
        return output

    def get_data_loader(self, *datasets, batch_size, **kwargs):
        """Create a data loader of all of the data with the data loader factory, the batch size,
        and other arguments of the factory.

        In distributed training, every process gets all of the data (see
        `Trainer.get_training_data_loader` for a data loader that splits it).
        """
        if self.deterministic:
            # The base seeds of the workers come from the generator. A caller-provided generator,
            # e.g. `train_rng` for training, takes precedence.
            kwargs.setdefault("generator", torch.Generator().manual_seed(0))
        return self.data_loader_f(*datasets, batch_size=batch_size, **kwargs)

    def eval(self, *datasets, batch_size=None, split_name=None, **kwargs):
        """Evaluate the model on the datasets.

        In distributed training, every process evaluates all of the data, so that the metrics are
        those of the whole data in every process: the metrics are not reduced over processes.
        Evaluation then takes as long as without distributed training.
        """
        data_loader = self.get_data_loader(
            *datasets, drop_last=False, batch_size=batch_size or self.batch_size, shuffle=False)
        return self.evaluation.run(data_loader, split_name=split_name, **kwargs)


def divide_batch_size_over_processes(batch_size: T.Union[int, T.Sequence[int]]):
    if isinstance(batch_size, int):
        num_processes = vud.get_global_size()
        if batch_size % num_processes != 0:
            raise ValueError(
                f"{batch_size=} is not a multiple of the number of processes ({num_processes}).")
        return batch_size // num_processes
    return tuple(map(divide_batch_size_over_processes, batch_size))


# Trainer ##########################################################################################

def get_training_data(data: T.Mapping[str, T.Any]) -> dict[str, T.Any]:
    """The entries of `data` that `Trainer.train` trains on when given no datasets: those whose
    names start with "train"."""
    return {name: ds for name, ds in data.items() if name.startswith("train")}


def get_validation_data(data: T.Mapping[str, T.Any]) -> dict[str, T.Any]:
    """The validation entries of `data`, which `Trainer.eval` evaluates when given no datasets
    if there are any: those whose names start with "val"."""
    return {name: ds for name, ds in data.items() if name.startswith("val")}


class _RngCheckpoint:
    """state_dict/load_state_dict adapter for reproducible-resume RNG state.

    Captures the process-global RNGs together with the trainer's dedicated
    training-loader generator, so a resumed run continues the random stream
    (data shuffling, augmentation, dropout) instead of restarting it.
    """

    def __init__(self, train_rng: torch.Generator):
        self.train_rng = train_rng

    def state_dict(self):
        return dict(global_=get_rng_state(), train_rng=self.train_rng.get_state())

    def load_state_dict(self, state):
        state = to_cpu(state)
        set_rng_state(state["global_"])
        self.train_rng.set_state(state["train_rng"])


# TODO: support for distributed training for metrics and iteration step procedures
@dataclass
class Trainer(Evaluator):
    """A class encapsulating all machine learning algorithm components.

    Additional state should be stored in in the `trainer.training.state`
    dictionary or in a training extension from `trainer.extensions`.
    """
    state_dict_attrs = ('model', 'training', 'optimizer', 'lr_scheduler', 'train_step', 'eval_step',
                        'rng')

    eval_batch_size: T.Union[int, T.Sequence[int]] = None
    # Mapping from split names (e.g., "train", "val", "test") to datasets used by this trainer.
    # Consumers should treat this as read-only. Keys depend on experiment setup.
    data: T.Optional[T.Mapping[str, Dataset]] = None

    epoch_count: int = Required  # optimization
    optimizer_f: T.Callable = None  # optimization; vidlu.optim
    lr_scheduler_f: T.Callable = ConstLR  # optimization; vidlu.optim.lr_schedulers
    jitter: T.Callable = None  # learning
    eval_count: T.Optional[int] = None  # Number of evaluations required per training run. Use if training depends on validation metrics.
    train_step: T.Optional[T.Callable] = Required  # learning; vidlu.training.steps
    extension_fs: InitVar[T.Sequence[T.Callable]] = ()  # learning

    optimizer: T.Any = dc.field(init=False)
    lr_scheduler: T.Any = dc.field(init=False)
    extensions: T.Sequence[TrainerExtension] = dc.field(init=False)

    def __post_init__(self, extension_fs):
        super().__post_init__()

        if self.eval_step is None:
            self.eval_step = self._get_eval_step()

        self.optimizer = self.optimizer_f(
            self.model if isinstance(self.optimizer_f,
                                     vct.OptimizerMaker) else self.model.parameters())

        lr_scheduler_f = self.lr_scheduler_f
        if 'epoch_count' in params(lr_scheduler_f):
            if params(lr_scheduler_f).epoch_count is not Empty:
                raise ValueError(
                    "The parameter epoch_count of lr_scheduler_f should be unassigned.")
            lr_scheduler_f = partial(lr_scheduler_f, epoch_count=self.epoch_count)
        self.lr_scheduler = lr_scheduler_f(optimizer=self.optimizer)

        self.train_rng = torch.Generator()
        self.train_rng.manual_seed(torch.randint(2 ** 63 - 1, ()).item())
        self.rng = _RngCheckpoint(self.train_rng)

        self.training = EpochLoop(lambda e, b: self._run_step(self.train_step, b))
        self.training.epoch_completed.add_handler(lambda e: self.lr_scheduler.step())
        self.training.epoch_started.add_handler(lambda e: self._reset_metrics())
        self.training.iter_completed.add_handler(self._update_metrics)

        self.extensions = [e() for e in extension_fs]
        if len(set(map(type, self.extensions))) < len(self.extensions):
            raise RuntimeError("Multiple extensions of the same type are not allowed. The types are"
                               + f"{', '.join([type(e).__name__ for e in self.extensions])}.")
        for e in self.extensions:
            e.initialize(self)

        self._initialized = True

    def _get_eval_step(self):
        result = self.__dict__['eval_step']
        if result is None:
            if not hasattr(self.train_step, 'eval'):
                result = partial(self.train_step.__call__, eval=True)
            else:
                result = copy.copy(self.train_step)
                result.eval = True
        return result

    def get_training_data_loader(self, *datasets, disable_jittering=False, **kwargs):
        """Create the data loader of the training data, with `train_rng` as its generator.

        In distributed training, each process gets its own part of the data, with the batch size
        divided by the number of processes.
        """
        if len(datasets) == 0:
            datasets = tuple(get_training_data(self.data).values())
            if len(datasets) == 0:
                raise ValueError("No datasets provided for training.")
        if not disable_jittering and self.jitter is not None:
            jitters = broadcast(self.jitter, len(datasets))
            datasets_jitt = [ds.map(jitter) for jitter, ds in zip(jitters, datasets)]
        else:
            datasets_jitt = datasets
        batch_size = (divide_batch_size_over_processes(self.batch_size) if self.distributed else
                      self.batch_size)
        data_loader = self.get_data_loader(*datasets_jitt, drop_last=True, batch_size=batch_size,
                                           generator=self.train_rng, **kwargs)
        if self.distributed:
            data_loader = vdu.make_data_loader_distributed(data_loader, self.train_rng)
        return data_loader

    def train(self, *datasets, restart=False):
        data_loader = self.get_training_data_loader(*datasets)
        return self.training.run(data_loader, max_epochs=self.epoch_count, restart=restart)

    def eval(self, *datasets, batch_size=None, **kwargs):
        if len(datasets) == 0:
            val_splits = list(get_validation_data(self.data).values())
            test_splits = [ds for name, ds in self.data.items() if name.startswith("test")]
            datasets = tuple(val_splits or test_splits)
            if len(datasets) == 0:
                raise ValueError("No datasets provided for evaluation.")
        return super().eval(*datasets,
                            batch_size=self.eval_batch_size if batch_size is None else batch_size,
                            **kwargs)

    def _get_state_dict_attr(self, name):
        """Return the object whose state is saved under `name`. A module is unwrapped from a
        data-parallel wrapper, so that a checkpoint of distributed training has the same keys as
        one of training on one device, and each loads into the model of the other."""
        attr = getattr(self, name)
        return vtu.unwrap_from_data_parallel(attr) if isinstance(attr, torch.nn.Module) else attr

    def state_dict(self):
        return dict(**{k: attr.state_dict() for k in type(self).state_dict_attrs
                       if (hasattr(attr := self._get_state_dict_attr(k), "state_dict"))},
                    extensions={f"{type(e)}": e.state_dict() for e in self.extensions})

    def load_state_dict(self, state_dict):
        for k in self.state_dict_attrs:
            if hasattr(attr := self._get_state_dict_attr(k), "state_dict"):
                if k not in state_dict:  # TODO: remove check
                    warn(f"'{k}' missing from the checkpoint state.")
                    continue
                attr.load_state_dict(state_dict[k])
        for e in self.extensions:
            try:
                e.load_state_dict(state_dict['extensions'][f"{type(e).__name__}"])
            except KeyError:
                for k, v in state_dict['extensions'].items():
                    if f"{type(e).__name__}" in k:
                        e.load_state_dict(v)
                        break
                else:
                    raise KeyError(
                        f"State dict for extension {type(e).__name__} not found in the provided state dict."
                    )
                

    def __getattr__(self, key):
        for e in self.extensions:
            if hasattr(e, key):
                return getattr(e, key)
        raise AttributeError(f'Neither the `Trainer` object nor its extensions'
                             + f' have a "{key}" attribute.')

    def __setattr__(self, key, value):
        if '_initialized' not in self.__dict__ or key in self.__dict__:
            self.__dict__[key] = value
            return
        for e in self.extensions:
            if hasattr(e, key):
                return setattr(e, key, value)
        raise AttributeError(f'Neither the `Trainer` object nor its extensions'
                             + f' have a "{key}" attribute.')
