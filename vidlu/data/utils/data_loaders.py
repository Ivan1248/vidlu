import inspect
import typing as T
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
import torch.utils.data as tud
from torch.utils.data import DistributedSampler, RandomSampler, SequentialSampler, Dataset, Sampler

from vidlu.data import DataLoader, ZipDataLoader, CombinedDataLoader
from vidlu.data.collation import default_collate
from vidlu.data.record import Record
import vidlu.data.utils.samplers as samplers
import vidlu.utils.distributed as vud
from vidlu.utils.misc import broadcast
from vidlu.utils.func import params
from vidlu.utils.rng import seed_global_rngs


# Annotation types

def _1_or_more(type):
    return T.Union[type, T.Sequence[type]]


class TDataLoaderF(T.Protocol):
    def __call__(self, dataset: T.Sequence, **kwargs) -> T.Iterable: ...


class TMultiDataLoaderF(T.Protocol):
    def __call__(self, datasets: _1_or_more(T.Sequence), data_loader_f: _1_or_more(TDataLoaderF),
                 **kwargs) -> T.Iterable: ...


# Factories

def make_data_loaders(data_loader_f, datasets, kwargs):
    dataset_count = len(datasets)
    data_loader_fs = broadcast(data_loader_f, dataset_count, seq_type=list)
    kwargs = {k: broadcast(v, dataset_count, seq_type=list) for k, v in kwargs.items()}
    data_loaders = [dl_f(ds, **{k: kwargs[k][i] for k in kwargs})
                    for i, (ds, dl_f) in enumerate(zip(datasets, data_loader_fs))]
    return data_loaders


def combined_data_loader(*datasets, data_loader_f=tud.DataLoader, collate_fn=None,
                         primary_index='shortest', **kwargs):
    """Merges a fixed number of examples from each dataset into single batches.

    Per-dataset `batch_size` (e.g. `[8, 4]`) sets constant per-source proportions.
    Inner loaders must yield uncollated example lists, so they are built with
    `collate_fn=list` regardless of `data_loader_f` (whose collation is
    irrelevant here); the outer `collate_fn` (default `default_collate`) builds
    the merged batch. `drop_last` must be True so every batch keeps the exact
    per-source counts.
    """
    if not kwargs.get('drop_last', False):
        raise ValueError("combined_data_loader requires drop_last=True to keep "
                         "per-source batch proportions constant.")
    inner_f = partial(data_loader_f, collate_fn=list)
    data_loaders = make_data_loaders(inner_f, datasets, kwargs)
    return CombinedDataLoader(*data_loaders, collate_fn=collate_fn or default_collate,
                              primary_index=primary_index)


def zip_data_loader(*datasets: T.Sequence,
                    data_loader_f: TDataLoaderF = DataLoader,
                    primary_index: T.Optional[
                        T.Union[int, T.Literal['longest', 'shortest', 'equal']]] = 0,
                    **kwargs):
    """Creates a ZipDataLoader instance with `D = len(datasets)` datasets.

    Args:
        datasets: A sequence of `D` datasets.
        data_loader_f: 1 or a sequence of `D` data loader factories.
        primary_index: Index of the dataset that all examples must be sampled
            from in an epoch.
        **kwargs: Data loader (factory) arguments or length `D` sequences of
            arguments. Example: `batch_size=[32, 512], num_workers=2`.

    Returns:
        A ZipDataLoader instance yielding around
        `len(datasets[primary_ds_index]) / batch_size` batches (depending on
        the value of `drop_last)`.
    """
    data_loaders = make_data_loaders(data_loader_f, datasets, kwargs)
    if not all(dl.drop_last for dl in data_loaders):
        raise ValueError("data_loader_f should have drop_last=True.")
    return ZipDataLoader(*data_loaders, primary_index=primary_index)


def auto_data_loader(*datasets,
                     dl_f: TDataLoaderF = DataLoader,
                     multi_dl_f: T.Union[TMultiDataLoaderF, T.Literal['zip', 'combine']] = 'zip',
                     primary_index: T.Optional[T.Union[int, T.Literal['equal']]] = 0,
                     **kwargs):
    if isinstance(multi_dl_f, str):
        multi_dl_f = zip_data_loader if multi_dl_f == 'zip' else combined_data_loader
    return dl_f(*datasets, **kwargs) if len(datasets) == 1 else \
        multi_dl_f(*datasets, data_loader_f=dl_f, primary_index=primary_index,
                   **kwargs)


def mixed_data_loader(*datasets: T.Sequence[Dataset],
                      data_loader_f: TDataLoaderF = DataLoader,
                      dataset_weights: T.Sequence[int] = None,
                      example_weights: T.Sequence[T.Sequence[float]] = None,
                      **kwargs):
    N = sum(len(ds) for ds in datasets)
    if dataset_weights is None:
        dataset_weights = [len(ds) / N for ds in datasets]  # proportional to dataset size
    else:
        if len(dataset_weights) != len(datasets):
            raise RuntimeError(
                "The number of dataset weights does not match the number of datasets.")
        dataset_weights = np.array(dataset_weights) / sum(dataset_weights)
    if example_weights is not None and any(
            len(ew) != len(ds) for ew, ds in zip(example_weights, datasets)):
        raise RuntimeError(
            "Lengths of vectors of example weights do not match lengths of datasets.")

    datasets = [ds.map(lambda r: Record(r, ds_index=i)) for i, ds in enumerate(datasets)]
    ds_all = datasets[0].join(*datasets[1:])
    if example_weights is not None:
        example_weights = list(map(np.array, example_weights))
        weights = sum(
            [list(wd / we.sum() * we) for wd, we in zip(dataset_weights, example_weights)], [])
    else:
        weights = sum([[wd / len(ds)] * len(ds) for ds, wd in zip(datasets, dataset_weights)], [])
    sampler = tud.WeightedRandomSampler(weights=weights,
                                        num_samples=sum(len(ds) for ds in datasets),
                                        replacement=False)
    return data_loader_f(ds_all, sampler=sampler, **kwargs)


def mixed_semisup_collate(batch, collate):
    labeled = collate([r.labeled for r in batch])
    y_l = collate([r.y for lab, r in zip(labeled, batch) if lab])
    x = collate([r.x for lab, r in zip(labeled, batch) if lab]
                + [r.x for lab, r in zip(labeled, batch) if not lab])
    return Record(x_l=x[:len(y_l)], x_u=x[len(y_l):], y_l=y_l)


def multiset_data_loader(
        dataset: T.Tuple[Dataset],
        data_loader_f: TDataLoaderF = DataLoader,
        multiplicities: T.Sequence[T.Sequence[int]] = None,
        **kwargs):
    sampler = samplers.multiset_sampler(multiplicities, dataset)
    return data_loader_f(dataset, sampler=sampler, **kwargs)


# Utilities for composite data loaders

def is_dataloader(obj):
    return 'DataLoader' in type(obj).__name__


def get_children(data_loader, filter_=is_dataloader):
    for k, ch in vars(data_loader).items():
        if filter_(ch):
            yield ch
        elif isinstance(ch, T.Sequence) and len(ch) > 0 and filter_(ch[0]):
            yield from ch


def get_components(data_loader, filter_=is_dataloader):
    for dl in get_children(data_loader, filter_=filter_):
        yield from get_components(dl, filter_=filter_)
    yield data_loader


def update_components(data_loader, func, filter_=is_dataloader):
    for k, ch in vars(data_loader).items():
        if filter_(ch):
            setattr(data_loader, k, update_components(ch, func, filter_=filter_))
        elif isinstance(ch, T.Sequence) and len(ch) > 0 and filter_(ch[0]):
            setattr(data_loader, k, [update_components(c, func, filter_=filter_) for c in ch])
    return func(data_loader)


def is_sampler(obj):
    return 'Sampler' in type(obj).__name__


def get_samplers(data_loader, filter_=is_sampler):
    for dl in get_components(data_loader):
        yield from get_children(dl, filter_=filter_)


# Distributed training


class _DistributedDataLoaderWrapper:
    def __init__(self, data_loader, order_generator: torch.Generator) -> None:
        """A wrapper of a data loader with `DistributedSampler`s that sets the epoch of each
        sampler before each pass.

        A `DistributedSampler` orders the data with a permutation seeded with its seed plus its
        epoch. The epochs are drawn from `order_generator`, one per sampler, so that the order
        differs between passes and between the samplers of a composite data loader, and continues
        from the state of `order_generator`, e.g. when training is resumed from a checkpoint.

        Args:
            data_loader: The data loader, or a composite data loader, with `DistributedSampler`s.
            order_generator: The generator of the epochs. It must have the same state in all
                processes, so that their parts of the data are disjoint.
        """
        self.__dict__.update(data_loader.__dict__)
        self.data_loader = data_loader
        self.order_generator = order_generator

    def __len__(self):
        return len(self.data_loader)

    def __iter__(self):
        samplers = [s for s in get_samplers(self.data_loader) if isinstance(s, DistributedSampler)]
        # `DistributedSampler` seeds with seed + epoch, and the seeds are 0 (see
        # `_get_distributed_sampler`), so the epochs are below the limit of `manual_seed`.
        epochs = torch.randint(2 ** 62, (len(samplers),), generator=self.order_generator).tolist()
        epochs_of_processes = [None] * dist.get_world_size()
        dist.all_gather_object(epochs_of_processes, epochs)
        if any(e != epochs for e in epochs_of_processes):
            raise RuntimeError(
                "The order generator has different states in different processes, so their parts"
                f" of the data would overlap. Sampler epochs of the processes: {epochs_of_processes}.")
        for sampler, epoch in zip(samplers, epochs):
            sampler.set_epoch(epoch)
        return iter(self.data_loader)


def _get_distributed_sampler(data_loader: tud.DataLoader) -> DistributedSampler:
    sampler = data_loader.sampler
    if not isinstance(sampler, (RandomSampler, SequentialSampler)):
        raise NotImplementedError(
            f"Distributed training supports data loaders that sample in random or sequential"
            f" order, not with {type(sampler).__name__}.")
    if isinstance(sampler, RandomSampler) and (sampler.replacement
                                               or sampler._num_samples is not None):
        raise NotImplementedError(
            "Distributed training supports a RandomSampler that samples each example once per"
            f" pass, not with {sampler.replacement=} and {sampler._num_samples=}.")
    return DistributedSampler(data_loader.dataset, shuffle=isinstance(sampler, RandomSampler),
                              seed=0)


# The arguments of `torch.utils.data.DataLoader` that `_with_sampler` copies from the attributes of
# the same names, and those that it does not copy: the sampler replaces `shuffle` and
# `batch_sampler`.
_COPIED_DATA_LOADER_ARGUMENTS = (
    "dataset", "batch_size", "num_workers", "collate_fn", "pin_memory", "drop_last", "timeout",
    "multiprocessing_context", "generator", "prefetch_factor", "persistent_workers",
    "pin_memory_device", "in_order")
_REPLACED_DATA_LOADER_ARGUMENTS = (
    "self", "shuffle", "sampler", "batch_sampler", "worker_init_fn")


def _with_sampler(data_loader: tud.DataLoader, sampler: Sampler,
                  worker_init_fn: T.Callable | None) -> tud.DataLoader:
    """Create a data loader with the arguments of `data_loader`, but with `sampler` and
    `worker_init_fn`.

    A `DataLoader` doesn't allow its sampler to be replaced, so it is created anew, as a
    `torch.utils.data.DataLoader`. That is equivalent for subclasses that only change the defaults
    of the arguments, e.g. `vidlu.data.DataLoader`, as their values are taken from `data_loader`.

    Raises:
        TypeError: If `data_loader` overrides how it iterates, e.g. `SingleDataLoader`, or has a
            batch sampler of its own, so that it cannot be created anew from its arguments. Also if
            `torch.utils.data.DataLoader` has an argument that is neither copied nor replaced,
            e.g. one that a later version of PyTorch adds.
    """
    if type(data_loader).__iter__ is not tud.DataLoader.__iter__ \
            or data_loader.batch_size is None:
        raise TypeError(f"{type(data_loader).__name__} cannot be made distributed: it overrides"
                        f" iteration or has a batch sampler of its own.")
    if unknown := (set(inspect.signature(tud.DataLoader.__init__).parameters)
                   - {*_COPIED_DATA_LOADER_ARGUMENTS, *_REPLACED_DATA_LOADER_ARGUMENTS}):
        raise TypeError(f"DataLoader arguments {sorted(unknown)} would not be copied to the"
                        " distributed data loader.")
    return tud.DataLoader(
        **{name: getattr(data_loader, name) for name in _COPIED_DATA_LOADER_ARGUMENTS},
        sampler=sampler, worker_init_fn=worker_init_fn)


def _seed_worker_of_process(worker_id: int, rank: int):
    """Seed the random number generators of a data loader worker so that they differ between
    the workers of a process and between processes.

    PyTorch seeds `random`, `torch` and NumPy in each worker from the data loader's base seed and
    the worker index, and `torch.initial_seed()` is their sum. The base seed can be the same in
    all processes, so this function reseeds them with the rank mixed in.
    """
    seed_global_rngs([torch.initial_seed(), rank])


def make_data_loader_distributed(data_loader, order_generator: torch.Generator):
    """Set up a data loader for distributed training: each process gets its own part of the
    data, and the workers of different processes get different random seeds.

    Based on `lightning.Fabric._setup_dataloader`, without depending on Lightning.

    Args:
        data_loader: The data loader, or a composite data loader (e.g. `ZipDataLoader`), whose
            component data loaders are made distributed. They get a `worker_init_fn` that seeds
            each worker differently in each process.
        order_generator: The generator that the order of the data is drawn from before each
            pass. It must have the same state in all processes (see
            `_DistributedDataLoaderWrapper`).

    Returns:
        The data loader in a wrapper that sets the epochs of the samplers before each pass.

    Raises:
        ValueError: If a component data loader has a `worker_init_fn`, which would be replaced.
    """
    rank = vud.get_global_rank()

    def update(dl):
        if not hasattr(dl, 'sampler'):
            return dl
        if dl.worker_init_fn is not None:
            raise ValueError(f"The data loader has a worker_init_fn ({dl.worker_init_fn}), which"
                             " would be replaced in distributed training.")
        return _with_sampler(dl, _get_distributed_sampler(dl),
                             partial(_seed_worker_of_process, rank=rank))

    data_loader = update_components(data_loader, update)
    return _DistributedDataLoaderWrapper(data_loader, order_generator)
