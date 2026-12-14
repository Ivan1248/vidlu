import argparse
import contextlib as ctx
import dataclasses as dc
import os
import shlex
import subprocess
import sys
import traceback
import warnings
from datetime import datetime, timedelta
from pathlib import Path

# noinspection PyUnresolvedReferences
import _context  # vidlu, dirs  # noqa: F401
import dirs
import torch
import torch.distributed as dist

import vidlu.experiments.experiment as ve
import vidlu.torch_utils as vtu
import vidlu.utils.distributed as vud
from vidlu import factories
from vidlu.data import clean_up_dataset_cache
from vidlu.experiments.experiment import (
    TrainingExperiment,
    TrainingExperimentFactoryArgs,
    get_experiment_command,
    get_rng_seed,
    open_experiment,
    seed_rngs,
)
from vidlu.training import get_training_data
from vidlu.training.checkpoint_manager import find_checkpoint_dir
from vidlu.utils import debug
from vidlu.utils.func import Empty, call_with_assignable_args
from vidlu.utils.misc import indent_print, query_user
from vidlu.utils.rng import seed_global_rngs


def log_run(status, result=None):
    try:
        import fcntl
    except ImportError as ex:
        from unittest.mock import Mock
        fcntl = Mock()

    if (d := len('start') - len(status)) > 0:
        status += ' ' * d
    try:
        with (dirs.experiments / 'runs.txt').open('a') as runs_file:
            prefix = f"[{status} {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
            fcntl.flock(runs_file, fcntl.LOCK_EX)
            args = [a if i < 2 or len(a) == 0 or a[0] == '-' else f'"{a}"'
                    for i, a in enumerate(sys.argv)]
            runs_file.write(f"{prefix} {' '.join(args)}\n")
            if result is not None:
                runs_file.write(f"{result}\n")
            runs_file.write(f"\n")
            fcntl.flock(runs_file, fcntl.LOCK_UN)
    except IOError as e:
        warnings.warn(str(e))
        traceback.print_exc()
        print(e)


def fetch_remote_experiment(args, dirs):
    remote_name, port, *_ = f'{args.remote}:'.split(':')
    dir = shlex.quote(str(Path(dirs.saved_states) / ve.get_experiment_path(args))).strip("'")
    cmd = ["rsync", "-azvLO", "--relative", "--delete", f"{remote_name}:{dir}/", f"/"]
    if len(port) > 0:
        cmd += [f"--rsh", f"ssh -p{port}"]
    print("Running " + " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        warnings.warn(f"Experiment state transfer had errors: {result}")
        if not query_user("Experiment state transfer had errors. Continue?", default='n'):
            exit()


def get_profiler():
    from torch.autograd.profiler import profile
    return profile(use_cuda=torch.cuda.is_available())


def make_factory_args(args, **factory_arg_overrides) -> TrainingExperimentFactoryArgs:
    """Returns the experiment arguments in the command-line arguments `args`, with overrides."""
    factory_args = call_with_assignable_args(TrainingExperimentFactoryArgs, args.__dict__)
    return dc.replace(factory_args, **factory_arg_overrides)


@torch.no_grad()
def approximate_pop_stats(exp, stats_dataset):
    """Evaluates with an approximation of populations stats in batchnorms"""

    def hook(module, input):
        module.training = True

    hooks = []
    for m in exp.trainer.model.modules():
        if "Norm" in type(m).__name__ and hasattr(m, "track_running_stats"):
            m.reset_running_stats()
            m.momentum = None
            m.track_running_stats = True
            m.training = True
            hooks.append(m.register_forward_pre_hook(hook))

    print(f'\nComputing approximate population statistics...')
    exp.trainer.eval(stats_dataset)
    for h in hooks:
        h.remove()
    exp.trainer.model.eval()


def eval_on_test_sets(exp, prefix="test"):
    for name, ds in exp.data.items():
        if name.startswith(prefix):
            print(f"Evaluating on {name} {getattr(ds, 'identifier', '')} ({len(ds)} examples)...")
            exp.trainer.eval(ds, split_name=name)


def set_up_dry_run(exp):
    exp.cpman.save = lambda *args, **kwargs: print("Dry run: not saving a checkpoint.")
    print(f"\nDry run: experiment initialized. Directory:\n{exp.cpman.experiment_dir}")


def train(args):
    try:
        if args.distributed:
            dist.init_process_group(os.environ.get("VIDLU_DIST_INIT", 'nccl'))
            # The current device is that of collective operations and of kernels that run on it
            # (e.g. Triton), so each process uses its own.
            torch.cuda.set_device(vud.get_local_device())

        if args.resume == "restart" \
                and not query_user("Are you sure you want to restart the experiment?",
                                   default='y'):
            exit()

        if args.remote and args.resume not in [None, "restart"]:
            fetch_remote_experiment(args, dirs)

        # Tracking is disabled in a dry run because it has effects outside the experiment.
        factory_args = make_factory_args(args, tracker=None if args.dry_run else args.tracker)
        with open_experiment(factory_args, dirs) as exp:
            train_experiment(args, exp)
    finally:
        if args.distributed and dist.is_initialized():
            dist.destroy_process_group()


def train_experiment(args, exp: TrainingExperiment):
    """Trains and evaluates the experiment `exp` of the command-line arguments `args`."""
    if args.dry_run:
        set_up_dry_run(exp)

    is_resuming = args.resume not in (None, "restart")
    (print if is_resuming else exp.logger.log)(
        "Resume command:\n\x1b[0;30;42m" + get_experiment_command(args) + "\x1b[0m")
    (print if is_resuming else exp.logger.log)(f"RNG seed: {get_rng_seed(args.seed)}")

    if vud.distributed_is_enabled():
        # Every process has the same global RNG state, which the experiment and the loaded
        # checkpoint need, e.g. for `Trainer.train_rng`. From here on, the processes need
        # different random streams, e.g. for dropout and data augmentation in the main process.
        seed_global_rngs([torch.randint(2 ** 63 - 1, ()).item(), vud.get_global_rank()])

    with get_profiler() if args.profile else ctx.suppress() as prof:
        if not args.no_init_eval:
            print('\nEvaluating initially...')
            eval_on_test_sets(exp, prefix="val")
        if not args.dry_run:
            log_run('cont.' if args.resume else 'start')

        print(('\nContinuing' if args.resume not in (
            "restart", None) else 'Starting') + ' training...')
        training_datasets = get_training_data(exp.data)

        torch.cuda.empty_cache()
        exp.trainer.train(*training_datasets.values(), restart=False)

        if args.eval_with_pop_stats:
            with vtu.preserve_state(exp.trainer.model):
                approximate_pop_stats(exp, exp.data.train)
                print(f'\nEvaluating using approximate population statistics...')
                eval_on_test_sets(exp, prefix="val")

        if not args.dry_run:
            log_run('done', str(exp.cpman.id_to_perf))

        if args.train_eval:
            for name, ds in training_datasets.items():
                print(f'\nEvaluating on training data ({name})...')
                try:
                    exp.trainer.eval(ds, split_name=name)
                except ValueError as e:
                    if 'not enough values to unpack' in e.args[0]:
                        warnings.warn(e.args[0])
                    else:
                        raise
        print(exp.cpman.id_to_perf)

    if args.profile:
        print(prof.key_averages().table(sort_by="self_cuda_time_total"))

    exp.cpman.remove_old_checkpoints()
    print(f"\nRNG seed: {get_rng_seed(args.seed)}")
    print(f'State saved in\n{exp.cpman.last_checkpoint_path}')

    if dirs.cache is not None:
        cache_cleanup_time = int(os.environ.get("VIDLU_DATA_CACHE_CLEANUP_TIME", 60))
        clean_up_dataset_cache(dirs.cache / 'datasets', timedelta(days=cache_cleanup_time))


def get_experiment_dir(args):
    a = call_with_assignable_args(TrainingExperimentFactoryArgs, args.__dict__)
    return dirs.saved_states / ve.get_experiment_path(a)


def get_path(args):
    print(get_experiment_dir(args))


def get_checkpoint_path(args):
    """Prints the path of one checkpoint, which inference tools can be pointed at directly."""
    print(find_checkpoint_dir(get_experiment_dir(args), which=args.which))


def test(args):
    if not args.resume:
        warnings.warn("`resume` is set to `False`. The initial parameters will be tested.")

    # Tracking is disabled in a dry run because it has effects outside the experiment.
    factory_args = make_factory_args(args, tracker=None if args.dry_run else args.tracker)
    with open_experiment(factory_args, dirs, track_checkpoint_evaluation=True) as e:
        if args.dry_run:
            set_up_dry_run(e)

        if (module_arg := args.module) is not None:
            # Only the first ':' separates the module, as the expression can contain ':'.
            module_name, _, expression = module_arg.partition(':')
            expression = expression or 'run'
            from vidlu.extensions import extensions, import_extension_module
            module = import_extension_module(module_name)
            if expression.isidentifier():
                result = getattr(module, expression)(e)
            else:
                eval_globals = {**vars(module), **extensions}
                result = eval(expression, eval_globals, locals())
        else:
            print('Starting evaluation (test/val):...')
            eval_on_test_sets(e, prefix="test")
            print('Starting evaluation (train):...')
            e.trainer.eval(e.data.train, split_name="train")


# Argument parsing #################################################################################


def add_standard_arguments(parser, func):
    # learner configuration
    parser.add_argument("data", type=str, help=factories.get_data.help)
    parser.add_argument("input_adapter", type=str, default=Empty,
                        help='A string representing input adaptation to the model, '
                             + 'e.g. "id", "standardize".')
    parser.add_argument("model", type=str, help=factories.get_model.help)
    parser.add_argument("trainer", type=str, help=factories.get_trainer.help)
    parser.add_argument("--evaluator", type=str, help=factories.get_trainer.help)
    parser.add_argument("--params", type=str, default=None,
                        help='The name of the file containing parameters.')
    parser.add_argument("--metrics", type=str, default="",
                        help='A comma-separated list of metrics.')
    parser.add_argument("--main_metrics", type=str, default="",
                        help='Comma-separated list of metric names replacing the default'
                             + ' main metrics; the first metric determines best checkpoint selection.')
    parser.add_argument("--imports", type=str, default="",
                        help="List of package names optional aliases to be imported into the factory namespace.")
    parser.add_argument("--pre", type=str, default="",
                        help="Expression to evaluate in the factory namespace before calling the factories")
    parser.add_argument("--attach", type=str, default="[]", help="List of objects")
    parser.add_argument("--eval_with_pop_stats", action='store_true',
                        help="Computes actual population statistics for batchnorm layers.")

    # device
    parser.add_argument("-d", "--device", type=str, help="PyTorch device.",
                        default=None)
    parser.add_argument("--num_nodes", type=int, help="Number of compute nodes.",
                        default=None)
    parser.add_argument("--distributed", help="", action='store_true')
    # experiment result saving, state checkpoints
    parser.add_argument("-e", "--experiment_suffix", type=str, default=None,
                        help="Experiment ID suffix, which must not contain '@'. Separates runs"
                             + " of the same configuration and seed.")
    parser.add_argument("--remote", type=str, default=None,
                        help="Network identifier of another computer to resume experiments from.")
    parser.add_argument("-r", "--resume", action='store', nargs="?",
                        choices=["strict", "?", "best", "restart"], default=None, const="strict",
                        help="Resume training from checkpoint of the same experiment. "
                             + "? - can start new training if there are no checkpoints, "
                             + "best - resumes from the best checkpoint, "
                             + "restart - deletes checkpoints and restarts the experiment.")
    parser.add_argument("--no_init_eval", action='store_true',
                        help="Skip testing before training.")
    parser.add_argument("--no_train_eval", action='store_true',
                        help="No evaluation on the training set.")  # TODO: remove
    parser.add_argument("--train_eval", action='store_true',
                        help="Evaluation on the training set.")
    parser.add_argument("--quick_eval_count", type=int, default=25,
                        help="Number of quick evaluations (on val_quick) per training run.")
    parser.add_argument("-s", "--seed", type=int, default=None,
                        help="Training seed, which is part of the experiment ID as"
                             + " '<experiment_suffix>@<seed>', so `test` needs the seed of the"
                             + " training run. Without it, the experiment ID has no seed and the"
                             + " RNGs are seeded with 0.")
    parser.add_argument("--deterministic", action='store_true',
                        help="Usage of deterministic operations.")
    parser.add_argument("--factory_version", type=int, default=2)
    # reporting, debugging
    parser.add_argument("--tracker", type=str, choices=["wandb"], default=None,
                        help="Experiment tracking backend. Configure via the WANDB_PROJECT,"
                             + " WANDB_ENTITY and WANDB_MODE environment variables. `test` logs"
                             + " to the existing run of the training, under the split names"
                             + " '<split>_best', '<split>_last' or '<split>_init'.")
    parser.add_argument("--dry_run", action='store_true',
                        help="Run the experiment without saving checkpoints, logging the run, or tracking.")
    parser.add_argument("--debug", help="", action='store_true')
    parser.add_argument("--print_calls", help="", action='store_true')
    parser.add_argument("--profile", help="Enable CUDA profiling.", action='store_true')
    parser.add_argument("--warnings_as_errors", help="Raise errors instead of warnings.",
                        action='store_true')
    parser.add_argument("-v", "--verbosity", type=int, help="Console output verbosity.", default=2)
    parser.set_defaults(func=func)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Experiment running script')
    subparsers = parser.add_subparsers()

    parser_train = subparsers.add_parser("train")
    add_standard_arguments(parser_train, train)

    parser_get_path = subparsers.add_parser("get_path")
    add_standard_arguments(parser_get_path, get_path)

    parser_get_checkpoint_path = subparsers.add_parser("get_checkpoint_path")
    add_standard_arguments(parser_get_checkpoint_path, get_checkpoint_path)
    parser_get_checkpoint_path.add_argument(
        "--which", type=str, choices=["best", "last"], default="best",
        help="Whether to print the best-performing or the most recent checkpoint.")

    parser_test = subparsers.add_parser("test")
    add_standard_arguments(parser_test, test)
    parser_test.add_argument("-m", "--module", type=str, default=None,
                             help="'<module>[:<procedure>]' calls <procedure> (default: run)"
                                  + " of <module> with the experiment. '<module>:<expression>',"
                                  + " e.g. 'irap_gaim.tools.inference:run(e, split=\"val\")',"
                                  + " evaluates <expression> with the names of <module>, the"
                                  + " extensions and the experiment `e`.")

    args = parser.parse_args()

    debug.set_traceback_format(call_pdb=args.debug, verbose=args.verbosity > 2)

    with indent_print("Arguments:"):
        print(args)

    if args.deterministic:
        # torch.backends.cudnn.benchmark = False
        # torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)

    seed_rngs(args.seed)

    if args.debug:
        print("Debug: Autograd anomaly detection on.")
        torch.autograd.set_detect_anomaly(True)
    if args.print_calls:
        debug.trace_calls(depth=122,
                          filter_=lambda frame, *a, **k: "vidlu" in frame.f_code.co_filename
                                                         and not frame.f_code.co_name[0] in "_<")

    if args.warnings_as_errors:
        debug.set_warnings_with_traceback()

    args.func(args)
