# Based on https://github.com/facebookresearch/detectron2/blob/main/detectron2/utils/comm.py.
# Assumes that torchrun is used for multi-node training.

import os

import torch
import torch.distributed as dist

"""
The get_*_rank and get_*_world_size functions assume that torchrun is used to create processes and 
the environment.
https://pytorch.org/docs/stable/elastic/run.html
"""

IS_MULTI_NODE = 'GROUP_RANK' in os.environ


def distributed_is_enabled() -> bool:
    """Returns whether distributed training is initialized.

    Distributed training is initialized if init_process_group has been called."""
    return dist.is_available() and dist.is_initialized()


def get_group_rank(multi_node=IS_MULTI_NODE):
    """Returns the rank of the worker group. A number between 0 and max_nnodes. When running a
    single worker group per node, this is the rank of the node."""
    if not multi_node or not distributed_is_enabled():
        return 0
    return int(os.environ['GROUP_RANK'])


def get_global_size(multi_node=IS_MULTI_NODE) -> int:
    """Returns the number of all processes on all nodes."""
    if not distributed_is_enabled():
        return 1
    if multi_node:
        return int(os.environ['WORLD_SIZE'])
    return dist.get_world_size()


def get_local_size(multi_node=IS_MULTI_NODE) -> int:
    """Returns the size of the local (per-machine) process group."""
    if not distributed_is_enabled():
        return 1
    if multi_node:
        return int(os.environ['LOCAL_WORLD_SIZE'])
    return dist.get_world_size()


def get_global_rank(multi_node=IS_MULTI_NODE) -> int:
    """Returns the rank of the current process within all processes on all nodes."""
    if not distributed_is_enabled():
        return 0
    if multi_node:
        return int(os.environ['RANK'])
    return dist.get_rank()


def get_local_rank(multi_node=IS_MULTI_NODE) -> int:
    """Returns the rank of the current process within the local (per-machine) process group.

    This should be usually used only for assigning a device within the node."""
    if not distributed_is_enabled():
        return 0
    if multi_node:
        return int(os.environ['LOCAL_RANK'])
    return dist.get_rank()


def get_local_device() -> torch.device:
    """Return the CUDA device of the current process: the one with the index of the local rank."""
    return torch.device("cuda", get_local_rank())


def is_main_process() -> bool:
    return get_global_rank() == 0


def run_in_local_processes(function, num_processes: int, args: tuple = ()):
    """Run `function(*args)` in `num_processes` new processes on this machine, which form a
    process group with the `gloo` backend, and wait for them to finish.

    For tests and debugging of distributed code without `torchrun`. A process gets its rank from
    `get_global_rank`. An exception in a process is raised in the caller. The processes are started
    with `spawn`, so `function` must be importable by its name, e.g. a module-level function.
    """
    import socket
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_run_in_process_group, args=(num_processes, port, function, args),
             nprocs=num_processes, join=True)


def _run_in_process_group(rank, num_processes, port, function, args):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                            world_size=num_processes)
    try:
        function(*args)
    finally:
        dist.destroy_process_group()


def all_gather(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Return `tensor` of every process of the process group, in the order of the ranks. The
    tensors must have the same shape in all processes."""
    tensors = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(tensors, tensor.contiguous())
    return tensors


def synchronize():
    """Helper function to synchronize (barrier) among all processes when using distributed training

    Modified from https://github.com/facebookresearch/detectron2/blob/main/detectron2/utils/comm.py
    """
    if not distributed_is_enabled():
        return
    if get_global_size() == 1:
        return
    if dist.get_backend() == dist.Backend.NCCL:
        # This argument is needed to avoid warnings. It's valid only for NCCL backend.
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()
