import contextlib
import hashlib
import json
import os
import random
import re
import time
import typing as T
import warnings
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

import vidlu.modules as vm
import vidlu.utils.distributed as vud

# from torch.utils.tensorboard import SummaryWriter
from vidlu import factories
from vidlu.example_rows import UnsupportedBatchError, make_example_rows
from vidlu.tracking import TableCell, WandbTracker, get_wandb_run_id_path
from vidlu.training import CheckpointManager, EpochLoop, IterState, Trainer, get_validation_data
from vidlu.utils.logger import Logger
from vidlu.utils.misc import Stopwatch, indent_print, query_user, try_input
from vidlu.utils.path import to_valid_path

DEFAULT_INTERACT_SHORTCUTS: T.Mapping[str, str] = {"i": "embed()", "skip": "loop.terminate()"}


class MetricTracker(T.Protocol):
    """Optional sink for scalar metrics, images and example tables (e.g. a TensorBoard/W&B
    backend).

    A no-op seam: `report_metrics` calls this when a tracker is supplied, so a
    backend can be plugged in later without touching call sites. None is the
    default everywhere, which disables tracking.
    """

    def log_scalars(self, metrics: T.Mapping[str, T.Any], step: int,
                    split: str | None = None) -> None: ...

    def log_images(self, images: T.Mapping[str, T.Any], step: int,
                   split: str | None = None) -> None: ...

    def log_table(self, name: str, rows: T.Sequence[T.Mapping[str, TableCell]], step: int,
                  split: str | None = None) -> None: ...

    def finish(self, exit_code: int = 0) -> None: ...


def get_checkpoint_evaluation_split_name(
        split_name: str, checkpoint_resumption: T.Literal["best", "last"] | None) -> str:
    """Returns the split name under which an evaluation of `split_name` with the loaded
    checkpoint is tracked: `<split>_best`, `<split>_last`, or `<split>_init` if no checkpoint was
    loaded (see `TrainingExperiment.checkpoint_resumption`)."""
    return f"{split_name}_{'init' if checkpoint_resumption is None else checkpoint_resumption}"


class CheckpointEvaluationTracker:
    """A `MetricTracker` that logs evaluations of the model as loaded by an experiment to
    `tracker` under the split names of `get_checkpoint_evaluation_split_name`, so that they do
    not mix with the per-epoch history of the training run that `tracker` continues.

    Raises:
        ValueError: When something is logged without a split name, which would put it among
            the keys of the training run without a split.
    """

    def __init__(self, tracker: MetricTracker,
                 checkpoint_resumption: T.Literal["best", "last"] | None):
        self.tracker = tracker
        self.checkpoint_resumption = checkpoint_resumption

    def _get_split_name(self, split: str | None) -> str:
        if split is None:
            raise ValueError("A checkpoint evaluation is tracked only with a split name.")
        return get_checkpoint_evaluation_split_name(split, self.checkpoint_resumption)

    def log_scalars(self, metrics: T.Mapping[str, T.Any], step: int,
                    split: str | None = None) -> None:
        self.tracker.log_scalars(metrics, step, split=self._get_split_name(split))

    def log_images(self, images: T.Mapping[str, T.Any], step: int,
                   split: str | None = None) -> None:
        self.tracker.log_images(images, step, split=self._get_split_name(split))

    def log_table(self, name: str, rows: T.Sequence[T.Mapping[str, TableCell]], step: int,
                  split: str | None = None) -> None:
        self.tracker.log_table(name, rows, step, split=self._get_split_name(split))

    def finish(self, exit_code: int = 0) -> None:
        self.tracker.finish(exit_code=exit_code)


@dataclass
class TrainingExperimentFactoryArgs:
    data: str
    input_adapter: str
    model: str
    trainer: str
    metrics: str
    params: T.Optional[str]
    attach: str
    imports: str
    pre: str
    experiment_suffix: str
    quick_eval_count: int
    resume: T.Literal["strict", "?", "best", "restart"] | None
    tracker: T.Literal["wandb"] | None
    device: torch.device | None
    verbosity: int
    deterministic: bool
    factory_version: int
    distributed: bool | None
    main_metrics: str = ""
    seed: int | None = None  # the training seed, part of the experiment ID if not None


# Component factories (or factory wrappers) ########################################################


def get_report_iters(eval_count, iter_count, type_=set):
    """Evenly distributes 0-based iteration indices."""
    if eval_count > iter_count:
        return type_(range(eval_count))
    return type_(np.unique(np.linspace(0.5, iter_count + 0.5, eval_count + 1, dtype=int)[1:] - 1))


def to_dhm_str(time):
    time = int(time)
    d, time_d = divmod(time, 24 * 60 * 60)
    h, time_h = divmod(time_d, 60 * 60)
    m = time_h // 60
    return " ".join([f"{v}{k}" for k, v in dict(d=d, h=h, m=m).items() if v > 0])


# def find_best_epoch(epoch_to_main_metrics, metrics_to_perf):
#     epochs = list(epoch_to_main_metrics.keys())
#     perfs = list(map(metrics_to_perf, epoch_to_main_metrics.values()))
#     argmax = np.argmax(perfs)
#     return epochs[argmax]


def training_progress_step(training_state: IterState) -> int:
    """Computes a monotonic global step from the training loop's state.

    Unlike `IterState.abs_iteration`, this stays monotonic across resumed runs
    because `epoch` is checkpointed while `abs_iteration` is not. Returns 0
    before training has started (`batch_count` unknown).
    """
    ts = training_state
    if ts.get("batch_count") is None:
        return 0
    return max(ts.epoch, 0) * ts.batch_count + ts.iteration % ts.batch_count


def report_metrics(
        state: IterState, is_training: bool, metrics: dict, epoch: int, epoch_count: int,
        split_name=None, line_width=120,
        special_format: T.Mapping[str, T.Callable[[str, T.Any], str]] = None,
        prefix=None, array_prec=2, scalar_prec=4, logger: Logger = None,
        tracker: "MetricTracker | None" = None, step: int | None = None,
        console_filter=lambda k, v: not isinstance(v, T.Mapping)):
    def fmt(v, scalar_prec=scalar_prec):
        with np.printoptions(precision=array_prec, threshold=4 if is_training else None,
                             linewidth=line_width, floatmode='maxprec_equal', suppress=True):
            if isinstance(v, (float, np.floating)):
                return (f"{v:.{scalar_prec}f}".lstrip('0') if v >= 1e-3 else
                        f"{v:.2e}")
            elif isinstance(v, dict):
                return "{" + ", ".join(
                    f"{k}: {fmt(val, scalar_prec=array_prec)}" for k, val in v.items()) + "}"
            elif isinstance(v, np.ndarray) and v.ndim > 1:
                return f"\n{v}"
            else:
                return re.sub(r'(^|[\s\[\(])0\.', r'\1.', str(v))

    default_format = lambda k, v: f'{k}={fmt(v)}'
    special_format = special_format or {}

    def make_eval_str(metrics):
        parts, line_len = [], 0
        for k, v in metrics.items():
            parts.append(special_format.get(k, default_format)(k, v))
            if len(lines := parts[-1].splitlines()) > 1 or \
                    line_len + len(parts[-1]) > line_width:
                line_len = len(lines[-1])
                parts[-1] = f"\n{parts[-1]}"
        return ', '.join(parts)

    with indent_print():
        epoch_fmt, iter_fmt = f'{len(str(epoch_count))}d', f'{len(str(state.batch_count))}d'
        iter_ = state.iteration % state.batch_count
        if prefix is None:
            prefix = (
                f'{format(epoch + 1, epoch_fmt)}.{format(iter_ % state.batch_count + 1, iter_fmt)}' if is_training else
                f'{format(epoch + 1, epoch_fmt)} {split_name or "(?)"}')
        console_metrics = {k: v for k, v in metrics.items() if console_filter(k, v)}
        logger.log(f"{prefix}: {make_eval_str(console_metrics)}")
        # logger.log(f"Epoch to performance: {cpman.id_to_perf}")
        if tracker is not None:
            # The tracker gets all metrics, not just the ones shown on the console.
            tracker.log_scalars(metrics,
                                step=state.abs_iteration if step is None else step,
                                split="train" if is_training else split_name)


class TrainingCallback:
    """Base for callbacks with auto-wiring by naming convention.

    Subclasses define methods like `on_training_epoch_started`, `on_evaluation_iter_completed`.
    These are auto-bound to `trainer.training.epoch_started`, `trainer.evaluation.iter_completed`, etc.
    """

    def attach(self, trainer: Trainer):
        """Binds handlers by naming convention: on_<loop>_<event> -> trainer.<loop>.<event>."""
        self.detach()
        self.trainer = trainer
        self._handles = []
        for name in dir(self):
            if not name.startswith("on_"):
                continue
            parts = name.split("_", 2)  # ["on", loop, event_name]
            if len(parts) < 3:
                continue
            loop = getattr(trainer, parts[1], None)
            event = getattr(loop, parts[2], None) if loop else None
            if event is not None:
                self._handles.append(event.add_handler(getattr(self, name)))

    def detach(self):
        """Removes handlers and drops the trainer reference."""
        for h in getattr(self, "_handles", []):
            h.remove()
        self._handles = []
        self.trainer = None


class ProgressMonitor(TrainingCallback):
    def __init__(self, logger: Logger, eval_count, epoch_count, min_train_report_count=800,
                 line_width=120, special_format=None, tracker: "MetricTracker | None" = None):
        self.logger = logger
        self.tracker = tracker
        self.eval_count = eval_count
        self.epoch_count = epoch_count
        self.min_train_report_count = min_train_report_count
        self.line_width = line_width
        self.special_format = special_format or {}

        self.batch_count = None
        self.report_iters = None  # Computed on first epoch when batch_count is known
        self.epoch_time = -1
        self.inter_epoch_time = -1
        self.eval_time = -1
        self.sw_epoch = Stopwatch()
        self.sw_inter_epoch = Stopwatch()
        self.sw_eval = Stopwatch()

    def on_training_epoch_started(self, state: IterState):
        """Restarts epoch time measurement, prints the estimated remaining time of training /
        evaluation and other information."""
        es = state
        self.sw_epoch.reset().start()

        # Inline _update_report_iters
        if self.report_iters is None:
            self.batch_count = es.batch_count
            report_count = max(1, self.min_train_report_count // self.epoch_count)
            self.report_iters = get_report_iters(report_count, self.batch_count)

        time_left_training = (1 - es.epoch / es.max_epochs) * (es.max_epochs * self.epoch_time)
        time_left = time_left_training + (1 - es.epoch / es.max_epochs) * (
                self.eval_count * self.eval_time)

        info_str = (f"Epoch {es.epoch + 1}/{es.max_epochs}:"
                    + f" {es.batch_count} batches,"
                    + f" lr=({', '.join(f'{x:.2e}' for x in self.trainer.lr_scheduler.get_last_lr())}),"
                    + f" devices={{{os.environ.get('CUDA_VISIBLE_DEVICES', '0')}}}")
        if self.epoch_time > 0:
            info_str += f", left {to_dhm_str(time_left)} ({self.epoch_time:0.0f}s+{self.eval_time:0.0f}s per epoch)"
        self.logger.log(info_str)

    def on_training_started(self, state: IterState):
        """Creates a progress bar for training (manual updates, no data loader mutation)."""
        total = state.batch_count * state.max_epochs
        # Resume is epoch-granular, so `state.epoch + 1` completed epochs precede this run
        # (`state.epoch == -1` on a fresh start, giving `initial=0`).
        self.train_pbar = tqdm(total=total, initial=(state.epoch + 1) * state.batch_count, 
                               desc="Training", leave=True, dynamic_ncols=True)

    def on_training_completed(self, state: IterState):
        if hasattr(self, 'train_pbar'):
            self.train_pbar.close()

    def on_training_epoch_completed(self, state: IterState):
        self.epoch_time = self.sw_epoch.time
        self.sw_inter_epoch.reset().start()

    def on_training_iter_completed(self, state: IterState):
        self.train_pbar.update(1)
        iter_ = state.iteration % state.batch_count
        if iter_ in self.report_iters:
            step = training_progress_step(state)
            metrics = self.trainer.get_metric_values(reset=True)
            report_metrics(state, is_training=True, metrics=metrics,
                           epoch=self.trainer.training.state.epoch, epoch_count=self.epoch_count,
                           line_width=self.line_width, special_format=self.special_format,
                           logger=self.logger, tracker=self.tracker, step=step)
            if self.tracker is not None:
                lrs = self.trainer.lr_scheduler.get_last_lr()
                self.tracker.log_scalars(
                    {"lr": lrs[0]} if len(lrs) == 1 else
                    {f"lr.{i}": lr for i, lr in enumerate(lrs)},
                    step=step, split=None)

    def on_evaluation_started(self, state: IterState):
        """Creates a progress bar for evaluation (manual updates, no data loader mutation)."""
        self.eval_pbar = tqdm(total=state.batch_count, desc="Evaluation", leave=True,
                              dynamic_ncols=True)

    def on_evaluation_completed(self, state: IterState):
        if hasattr(self, 'eval_pbar'):
            self.eval_pbar.close()

    def on_evaluation_iter_completed(self, state: IterState):
        self.eval_pbar.update(1)

    def on_evaluation_epoch_started(self, state: IterState):
        self.inter_epoch_time = self.sw_inter_epoch.time
        self.sw_eval.reset().start()

    def on_evaluation_epoch_completed(self, state: IterState):
        self.eval_time = self.sw_eval.time
        split_name = getattr(state, 'split_name', None)
        metrics = state.metrics
        report_metrics(state, is_training=False, metrics=metrics,
                       epoch=self.trainer.training.state.epoch, epoch_count=self.epoch_count,
                       split_name=split_name, line_width=self.line_width,
                       special_format=self.special_format, logger=self.logger,
                       tracker=self.tracker,
                       step=training_progress_step(self.trainer.training.state))

    def __repr__(self):
        return f"ProgressMonitor(eval_count={self.eval_count}, epoch_count={self.epoch_count}, min_train_report_count={self.min_train_report_count}, line_width={self.line_width}, special_format={self.special_format})"


def get_main_metric_value(metrics: T.Mapping[str, T.Any], main_metrics: T.Sequence[str],
                          split_name: str):
    """Retrieves the primary evaluation metric value for checkpoint selection.

    Args:
        metrics: Dictionary mapping metric names to evaluated values.
        main_metrics: Ordered sequence of main metric names. If empty, defaults to
            the first metric in `metrics`.
        split_name: Name of the evaluated split (used for diagnostic error messages).

    Returns:
        The value of the primary metric.
    """
    if len(main_metrics) == 0:
        return next(iter(metrics.values()))
    name = main_metrics[0]
    if name not in metrics:
        raise KeyError(
            f"The main metric {name!r} is not among the metrics produced on split"
            f" {split_name!r}: {sorted(metrics)}. Main-metric names have to match a key the"
            f" metrics produce, so either pass `--main_metrics` naming one of those, or extend"
            f" `--metrics` with a metric that produces {name!r}.")
    return metrics[name]


def get_checkpoint_val_data_key(data: T.Mapping[str, T.Any]) -> str | None:
    """The key of the validation data entry whose main metric ranks the checkpoints in
    `define_training_loop_actions`: the first key of `get_validation_data(data)`, None if there is
    none."""
    return next(iter(get_validation_data(data)), None)


class ValidationCheckpointHandler(TrainingCallback):
    """Evaluates the validation data entries (`get_validation_data`) at the evaluation epochs
    `eval_epochs` and saves a checkpoint ranked by the main metric on the entry
    `checkpoint_val_data_key`, or no checkpoint if it is None.

    Raises:
        ValueError: If `checkpoint_val_data_key` is not the key of a validation data entry.
    """

    def __init__(self, data, cpman: CheckpointManager, main_metrics: T.Sequence[str],
                 eval_epochs: T.Collection[int], logger: Logger,
                 checkpoint_val_data_key: str | None):
        if checkpoint_val_data_key is not None and (
                checkpoint_val_data_key not in get_validation_data(data)):
            raise ValueError(f"The checkpoints cannot be ranked by {checkpoint_val_data_key!r},"
                             f" which is not among the validation data entries"
                             f" {list(get_validation_data(data))}.")
        self.data = data
        self.cpman = cpman
        self.main_metrics = main_metrics
        self.eval_epochs = eval_epochs
        self.logger = logger
        self.checkpoint_val_data_key = checkpoint_val_data_key

    def on_training_epoch_completed(self, state: IterState):
        if state.epoch not in self.eval_epochs:
            return

        for name, ds in get_validation_data(self.data).items():
            es_val = self.trainer.eval(ds, split_name=name)

            if name == self.checkpoint_val_data_key:
                perf = get_main_metric_value(es_val.metrics, self.main_metrics, name)
                self.cpman.save(self.trainer.state_dict(),
                                summary=dict(logger=self.logger.state_dict(),
                                             perf=perf,
                                             log=self.logger.as_text(),
                                             epoch=state.epoch))

    def __repr__(self):
        return (f"ValidationCheckpointHandler({list(self.data.keys())}, cpman={self.cpman},"
                f" main_metrics={self.main_metrics}, eval_epochs={sorted(self.eval_epochs)},"
                f" checkpoint_val_data_key={self.checkpoint_val_data_key!r})")


class QuickValidationHandler(TrainingCallback):
    """Schedules periodic in-epoch evaluation on a small validation dataset (val_quick).

    Enabled when data contains a "val_quick" key. Does not affect checkpointing.
    quick_eval_count is the total number of quick validations for the whole
    training run, distributed evenly across all iterations (like eval_count).

    This callback only decides *when* to run the eval. Reporting (console and
    tracker) is handled by ProgressMonitor's `on_evaluation_epoch_completed`,
    which fires for every completed evaluation, including the one triggered here.
    """

    def __init__(self, data, quick_eval_count: int = 5, epoch_count: int = 1):
        self.val_quick_ds = data.get("val_quick")
        self.quick_eval_count = quick_eval_count
        self.report_iters = None
        self.epoch_count = epoch_count

    def on_training_iter_completed(self, state: IterState):
        if self.val_quick_ds is None:
            return
        if self.report_iters is None:
            total_iters = self.epoch_count * state.batch_count
            self.report_iters = get_report_iters(self.quick_eval_count, total_iters)
        if state.abs_iteration in self.report_iters:
            self.trainer.eval(self.val_quick_ds, split_name="val_quick")

    def __repr__(self):
        return f"QuickValidationHandler(quick_eval_count={self.quick_eval_count})"


class ExampleReporter(TrainingCallback):
    """Logs the first examples of a batch, with the step result, as a tracker table named
    "examples" (see `make_example_rows`).

    The reported batches are the first training batch of each epoch in `eval_epochs` and the
    first batch of each evaluation on a split in `split_names`. The names of the columns that
    `make_example_rows` omits are logged once per split. A batch that `make_example_rows` cannot
    render (`UnsupportedBatchError`) is not reported, which is logged once per split, so that
    reporting does not stop training.
    """

    def __init__(self, tracker: MetricTracker, logger: Logger, eval_epochs: T.Collection[int],
                 split_names: T.Collection[str], max_num_rows: int = 8):
        self.tracker = tracker
        self.logger = logger
        self.eval_epochs = eval_epochs
        self.split_names = split_names
        self.max_num_rows = max_num_rows
        self._logged_split_names = set()

    def _log_once_per_split(self, split: str, message: str):
        if split not in self._logged_split_names:
            self._logged_split_names.add(split)
            self.logger.log(message)

    def _report(self, state: IterState, split: str, step: int):
        try:
            rows, omitted_column_names = make_example_rows(state.batch, state.result,
                                                           self.max_num_rows)
        except UnsupportedBatchError as e:
            self._log_once_per_split(split, f"Examples of {split!r} are not reported: {e}")
            return
        self._log_once_per_split(split, f"Example columns omitted from the {split!r} tracker"
                                        f" table: {', '.join(omitted_column_names) or '(none)'}.")
        self.tracker.log_table("examples", rows, step=step, split=split)

    def on_training_iter_completed(self, state: IterState):
        if state.epoch in self.eval_epochs and state.iteration == 0:
            self._report(state, "train", step=training_progress_step(state))

    def on_evaluation_iter_completed(self, state: IterState):
        # Evaluation epochs need no check: validation runs only in them and initially.
        split_name = getattr(state, 'split_name', None)
        if state.iteration == 0 and split_name in self.split_names:
            self._report(state, split_name,
                         step=training_progress_step(self.trainer.training.state))

    def __repr__(self):
        return (f"ExampleReporter(eval_epochs={sorted(self.eval_epochs)},"
                f" split_names={sorted(self.split_names)}, max_num_rows={self.max_num_rows})")


class InteractiveController(TrainingCallback):
    def __init__(self, data, cpman, logger, main_metrics,
                 interact_shortcuts=DEFAULT_INTERACT_SHORTCUTS, training_callbacks=None):
        self.data = data
        self.cpman = cpman
        self.logger = logger
        self.main_metrics = main_metrics
        self.interact_shortcuts = dict() if interact_shortcuts is None else interact_shortcuts
        self.sleepiness = 0
        self.training_callbacks = training_callbacks or []

        def populate_interactive_shell_namespace():
            import vidlu.utils.presentation.visualization as visualization
            from IPython import embed
            self.__dict__.update({"visualization": visualization, "embed": embed})

        populate_interactive_shell_namespace()

    def interact(self, state: IterState, loop: EpochLoop):
        if (optional_input := try_input()) is None:
            return

        namespace = {**vars(self).copy(), "state": state, "loop": loop}
        cmd = self.interact_shortcuts.get(optional_input, optional_input)
        print(f"Iteration: {state.iteration}, namespace: " + ", ".join(namespace.keys()))
        try:
            # The compile call is needed to print the value if `cmd` is an expression
            code = compile(cmd, "<input>", "single")
            exec(code, globals(), namespace)
            for k in vars(self).keys():
                if k in namespace:
                    if getattr(self, k) is not namespace[k]:
                        print(f"Setting attribute \"{k}\" to {namespace[k]}")
                        setattr(self, k, namespace[k])
        except Exception as e:
            print(f'Cannot execute \"{optional_input}\". Error:\n{e}.')

    def on_training_epoch_started(self, state: IterState):
        if self.sleepiness > 0:
            print(f"Warning: {self.sleepiness}s of sleep per epoch.")

    def on_training_iter_completed(self, state: IterState):
        self.interact(state, loop=self.trainer.training)
        if self.sleepiness > 0:
            time.sleep(self.sleepiness / state.batch_count)

    def on_evaluation_iter_completed(self, state: IterState):
        self.interact(state, loop=self.trainer.evaluation)
        if self.sleepiness > 0:
            time.sleep(self.sleepiness / state.batch_count)

    def __repr__(self):
        return f"InteractiveController(sleepiness={self.sleepiness}, main_metrics={self.main_metrics}, training_callbacks={self.training_callbacks}, interact_shortcuts={self.interact_shortcuts})"


def define_training_loop_actions(
        trainer: Trainer,
        cpman: CheckpointManager,
        data: dict[str, T.Sequence],
        logger: Logger,
        main_metrics: T.Sequence[str],
        eval_count: int | None = None,
        min_train_report_count: int = 800,
        interact_shortcuts: dict[str, str] | None = DEFAULT_INTERACT_SHORTCUTS,
        special_format: dict[str, callable] = {'mem': lambda k, v: f'{v}MiB',
                                               'freq': lambda k, v: f'{v:.1f}/s',
                                               'freq_max': lambda k, v: f'freq_max={k, v:.1f}'},
        line_width: int = 120,
        quick_eval_count: int = 8000,
        tracker: "MetricTracker | None" = None) -> T.Sequence[TrainingCallback]:
    """
    Args:
        quick_eval_count: Total number of quick validations for the training run when val_quick is in data.
    """
    if trainer.eval_count is not None:
        if eval_count is not None and eval_count != trainer.eval_count:
            raise ValueError("eval_count and trainer.eval_count cannot both be set.")
        eval_count = trainer.eval_count
        if 'VIDLU_EVAL_COUNT' in os.environ:
            warnings.warn(f"Overriding VIDLU_EVAL_COUNT={os.environ['VIDLU_EVAL_COUNT']} with"
                          f"trainer.eval_count={trainer.eval_count} to ensure proper training behavior.")
    elif eval_count is None:
        eval_count = int(os.environ.get('VIDLU_EVAL_COUNT', 200))
    eval_epochs = get_report_iters(eval_count, trainer.epoch_count)

    callbacks = [ProgressMonitor(
        logger=logger, eval_count=eval_count, epoch_count=trainer.epoch_count,
        min_train_report_count=min_train_report_count, line_width=line_width,
        special_format=special_format, tracker=tracker),
        ValidationCheckpointHandler(
            data=data, cpman=cpman, main_metrics=main_metrics, eval_epochs=eval_epochs,
            logger=logger, checkpoint_val_data_key=get_checkpoint_val_data_key(data))]
    if "val_quick" in data:
        callbacks.append(QuickValidationHandler(
            data=data, quick_eval_count=quick_eval_count,
            epoch_count=trainer.epoch_count))
    if tracker is not None:
        # val_quick is evaluated many times per epoch, and its first batch is that of val.
        callbacks.append(ExampleReporter(
            tracker=tracker, logger=logger, eval_epochs=eval_epochs,
            split_names=set(get_validation_data(data)) - {"val_quick"}))
    callbacks.append(InteractiveController(data=data, cpman=cpman, logger=logger,
                                           main_metrics=main_metrics,
                                           interact_shortcuts=interact_shortcuts,
                                           training_callbacks=callbacks))

    # Attach components
    for callback in callbacks:
        callback.attach(trainer)

    return callbacks


# Experiment #######################################################################################

def get_device(device_id: T.Optional[T.Union[str, int]], distributed: bool):
    if distributed:
        if device_id is None:
            rank = vud.get_local_rank()
            return torch.device(rank)
        else:
            warnings.warn("The device argument should be set to None for distributed"
                          + " training on multiple devices.")
    if device_id is None:
        if torch.cuda.device_count() == 0 \
                and not query_user("No GPU found. Do you want to use a CPU?",
                                   default='y', timeout=10):
            raise RuntimeError("No GPU available.")
        return torch.device("cuda:0" if torch.cuda.device_count() > 0 else "cpu")
    elif device_id == "auto":
        from vidlu import gpu_utils
        return torch.device(
            gpu_utils.get_first_available_device(max_gpu_util=0.5, no_processes=False))
    else:
        return torch.device(device_id)


def get_experiment_command(training_args, prefix="run.py train "):
    """Builds the ``run.py train ...`` command line that (re)starts the experiment.

    `prefix` is prepended before the arguments; pass ``""`` to get only the
    arguments (e.g. for storing in a tracker).
    """
    a = training_args
    return (f'{prefix}"{a.data}" "{a.input_adapter}" "{a.model}"'
            + f' "{a.trainer}"'
            + ('' if a.params is None else f' --params "{a.params}"')
            + ('' if a.device is None else f' --device "{a.device}"')
            + f' --metrics "{a.metrics}"'
            + (f' --main_metrics "{a.main_metrics}"' if a.main_metrics else '')
            + (f' --tracker {a.tracker}' if a.tracker else '')
            + f' -e {a.experiment_suffix or NO_EXPERIMENT_SUFFIX}'
            + ('' if a.seed is None else f' -s {a.seed}')
            + (' -r best' if a.resume == "best" else ' -r'))


def get_training_config(training_args) -> dict[str, str]:
    """The arguments that define the training configuration: the experiment ID parts without the
    run part (see `get_run_id`), which separates runs of the same configuration."""
    a = training_args
    return dict(data=a.data, input_adapter=a.input_adapter, model=a.model, trainer=a.trainer,
                params=a.params or "")


def get_rng_seed(seed: int | None) -> int:
    """The seed of the RNGs: the training seed, or 0 without one.

    The training seed stays None without one, since it is part of the experiment ID (see
    `get_run_id`).
    """
    return 0 if seed is None else seed


def seed_rngs(seed: int | None) -> None:
    """Seeds the RNGs of Python, NumPy and PyTorch with `get_rng_seed(seed)`, the state that an
    experiment with the training seed `seed` is created from."""
    # https://discuss.pytorch.org/t/difference-between-torch-manual-seed-and-torch-cuda-manual-seed/13848/7
    rng_seed = get_rng_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(rng_seed)
    for seed_rng in [torch.manual_seed, np.random.seed, random.seed]:
        seed_rng(rng_seed)


RUN_ID_SEED_SEPARATOR = "@"
NO_EXPERIMENT_SUFFIX = "_"  # the suffix in the experiment ID and command if there is none


def get_run_id(experiment_suffix: str | None, seed: int | None) -> str:
    """The last experiment ID part: `<suffix>@<seed>`, or `<suffix>` without a seed, with
    `NO_EXPERIMENT_SUFFIX` for no suffix.

    Raises:
        ValueError: If `experiment_suffix` contains `RUN_ID_SEED_SEPARATOR`, which would make the
            run ID ambiguous.
    """
    suffix = experiment_suffix or NO_EXPERIMENT_SUFFIX
    if RUN_ID_SEED_SEPARATOR in suffix:
        raise ValueError(f"The experiment suffix {suffix!r} must not contain"
                         f" {RUN_ID_SEED_SEPARATOR!r}, which separates it from the seed.")
    return suffix if seed is None else f"{suffix}{RUN_ID_SEED_SEPARATOR}{seed}"


def get_experiment_id_parts(training_args):
    a = training_args
    return [*get_training_config(a).values(), get_run_id(a.experiment_suffix, a.seed)]


def get_method_string(training_args) -> str:
    """`<trainer>_<model>_<hash>`, where `<hash>` consists of the first 8 hexadecimal characters
    of the SHA-256 of the training configuration (`get_training_config`).

    The string differs between training configurations and does not depend on evaluation
    arguments, e.g. `metrics` or `device`. It does not depend on the experiment suffix and the
    seed either, so the runs of a configuration have the same method string.
    """
    a = training_args
    config_values = list(get_training_config(a).values())
    config_hash = hashlib.sha256(json.dumps(config_values).encode()).hexdigest()
    return f"{a.trainer}_{a.model}_{config_hash[:8]}"


def get_experiment_path(training_args):
    path = "/".join(get_experiment_id_parts(training_args))
    return f'{to_valid_path(path, split_long_names=True)}'


def get_checkpoint_resumption(resume) -> T.Literal["best", "last"]:
    """The checkpoint that `TrainingExperimentFactoryArgs.resume` resumes from."""
    return "best" if resume == "best" else "last"


def load_checkpoint_for_resume(cpman, resume, map_location=None):
    load = cpman.load_best if get_checkpoint_resumption(resume) == "best" else cpman.load_last
    return load(map_location=map_location)


def get_loaded_checkpoint(cpman: CheckpointManager,
                          resume) -> T.Literal["best", "last"] | None:
    """Returns the checkpoint that `TrainingExperiment.from_args` loads with `cpman`: the one
    that `resume` resumes from, or None if no checkpoint is loaded."""
    return get_checkpoint_resumption(resume) if cpman.resuming_required else None


def create_checkpoint_manager(training_args: TrainingExperimentFactoryArgs, checkpoints_root):
    a = training_args
    experiment_id = get_experiment_path(training_args)
    cpman = CheckpointManager(
        checkpoints_root, experiment_name=experiment_id, experiment_info=training_args,
        separately_saved_state_parts=("model",), n_best_kept=1,
        start_mode=('start' if a.resume is None else
                    'restart' if a.resume == "restart" else
                    'resume_or_start' if a.resume == "?" else
                    'resume'),
        perf_func=lambda s: s.get('perf', 0),
        log_func=lambda s: s.get('log', ""),
        name_suffix_func=lambda s: f"{s['epoch']}_{s['perf']:.3f}")
    return cpman


def _this_process_tracks(training_args: TrainingExperimentFactoryArgs) -> bool:
    """Returns whether this process tracks: a tracker is selected and the process is the main one.

    Raises:
        ValueError: If the selected tracker is unknown.
    """
    if training_args.tracker is None or not vud.is_main_process():
        return False
    if training_args.tracker != "wandb":
        raise ValueError(f"Unknown tracker: {training_args.tracker!r}. Supported: \"wandb\".")
    return True


def make_tracker(training_args: TrainingExperimentFactoryArgs,
                 experiment_dir: Path) -> "MetricTracker | None":
    """Creates the metric-tracking backend selected by `training_args.tracker`, which starts or
    continues the tracker run of the experiment in `experiment_dir`.

    Returns:
        The tracker, or None when tracking is disabled or in non-main distributed processes.
    """
    a = training_args
    if not _this_process_tracks(a):
        return None
    # device is not serializable and tracker is redundant in the stored config.
    non_config_fields = {"device", "tracker"}
    assert non_config_fields <= vars(a).keys(), "Excluded field renamed in the args dataclass?"
    config = {k: v for k, v in vars(a).items() if k not in non_config_fields}
    config["command"] = get_experiment_command(a)
    return WandbTracker(run_id_path=get_wandb_run_id_path(experiment_dir),
                        resume=None if a.resume in (None, "restart") else "allow",
                        run_name=get_experiment_command(a, ""), config=config)


def make_checkpoint_evaluation_tracker(
        training_args: TrainingExperimentFactoryArgs, experiment_dir: Path,
        checkpoint_resumption: T.Literal["best", "last"] | None) -> "MetricTracker | None":
    """Creates a `CheckpointEvaluationTracker` that logs to the existing run of the tracker
    selected by `training_args.tracker`, the training run of the experiment in
    `experiment_dir`, without changing its name and configuration.

    Returns:
        The tracker, or None when tracking is disabled or in non-main distributed processes.

    Raises:
        FileNotFoundError, ValueError: If the experiment has no tracker run (see
            `vidlu.tracking.read_wandb_run_id`).
    """
    if not _this_process_tracks(training_args):
        return None
    return CheckpointEvaluationTracker(
        WandbTracker(run_id_path=get_wandb_run_id_path(experiment_dir), resume="must"),
        checkpoint_resumption)


def load_parameters(model, params_str, params_dir):
    parameters, dest = factories.get_translated_parameters(params_str=params_str,
                                                           params_dir=params_dir)
    module = vm.get_submodule(model, dest)
    try:
        module.load_state_dict(parameters, strict=True)
    except RuntimeError as e:
        warnings.warn(str(e))
        module.load_state_dict(parameters, strict=False)


def make_factory_namespace(training_args: TrainingExperimentFactoryArgs, dirs) -> dict:
    """The namespace that the factory strings of `training_args` are evaluated in, without the
    experiment that `TrainingExperiment.from_args` adds."""
    namespace = factories.make_namespace(training_args.imports, training_args.pre)
    namespace.update(dirs=dirs)
    return namespace


def _check_dirs(dirs):
    for name in ['datasets', 'cache', 'saved_states', 'pretrained']:
        dirs_ = getattr(dirs, name)
        if isinstance(dirs_, (str, Path)):
            dirs_ = [dirs_]
        for d in dirs_:
            if d is None or not Path(d).is_dir():
                raise NotADirectoryError(f"dirs.{name}={getattr(dirs, name)} is not"
                                         f" a directory path or a sequence thereof.")


def get_device_and_distributed_flag(device_id, distributed_arg: bool | None):
    print(f"{distributed_arg=}")
    if distributed_arg is None:
        distributed_arg = vud.distributed_is_enabled()
    print(f"enabled {distributed_arg=}")
    if distributed_arg:
        print(f"\nDistributed training: global rank: {vud.get_global_rank()},"
              + f" local rank: {vud.get_local_rank()},"
              + f" number of processes: {vud.get_global_size()}")
    device = get_device(device_id, distributed_arg)
    print(f"device: {device}")
    return device, distributed_arg


def make_model_distributed(model):
    model = DistributedDataParallel(model, device_ids=[vud.get_local_rank()])
    for m in model.modules():
        if type(m).__name__.startswith("Batch"):
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            break
    return model


def init_model(model_str: str, input_adapter_str: str, verbosity, device, distributed: bool,
               data, namespace: dict):
    print(model_str)
    with Stopwatch() as sw:
        model = factories.get_model(model_str, input_adapter_str=input_adapter_str,
                                    data=data, device=device, namespace=namespace,
                                    verbosity=verbosity)
        if distributed:
            model = make_model_distributed(model)
    print(f"Model initialized in {sw.time:.2f} s.")
    return model


def get_trainer_and_metrics(trainer_str, metrics_str, deterministic, distributed, model,
                            verbosity, namespace: dict, *, data=None, main_metrics_str=""):
    print(trainer_str)
    trainer = factories.get_trainer(trainer_str, model=model, data=data, verbosity=verbosity,
                                    deterministic=deterministic, distributed=distributed,
                                    namespace=namespace)
    # TODO: distributed metrics
    metrics, main_metrics = factories.get_metrics(
        metrics_str, trainer, data=data, namespace=namespace, main_metrics_str=main_metrics_str)
    trainer.metrics = metrics
    return trainer, (metrics, main_metrics)


@dataclass
class TrainingExperiment:
    model: nn.Module
    trainer: Trainer
    data: Namespace
    cpman: CheckpointManager
    attachments: T.Sequence[object]
    logger: Logger
    tracker: "MetricTracker | None" = None
    checkpoint_resumption: T.Literal["best", "last"] | None = None
    training_args: TrainingExperimentFactoryArgs | None = None  # what `from_args` was given

    @property
    def checkpoint_val_data_key(self) -> str | None:
        """The key of the data entry that ranks the checkpoints (see
        `ValidationCheckpointHandler`), as `define_training_loop_actions` chooses it."""
        return get_checkpoint_val_data_key(self.data)

    @staticmethod
    def from_args(training_args: TrainingExperimentFactoryArgs, dirs, *,
                  cpman: CheckpointManager | None = None,
                  tracker: "MetricTracker | None" = None):
        """Creates the experiment of `training_args`. It does not start or finish a tracker run
        (see `open_experiment`).

        Args:
            cpman: The checkpoint manager of the experiment. None creates it with
                `create_checkpoint_manager`.
            tracker: The tracker that the experiment logs to, or None for no tracking.
        """
        _check_dirs(dirs)
        logger = Logger(emit=tqdm.write)
        a = training_args

        factory_namespace = make_factory_namespace(a, dirs)
        factory_namespace["experiment"] = experiment = Namespace()

        with indent_print("\nSetting device and setting up distributed training..."):
            device, distributed = get_device_and_distributed_flag(a.device, a.distributed)

        if cpman is None:
            with indent_print('\nInitializing checkpoint manager...'):
                cpman = create_checkpoint_manager(a, dirs.saved_states)
        experiment.cpman, experiment.tracker = cpman, tracker
        resuming_required = cpman.resuming_required
        checkpoint_resumption = get_loaded_checkpoint(cpman, a.resume)

        try:
            with indent_print('\nInitializing data...'):
                print(a.data)
                with Stopwatch() as sw:
                    experiment.data = data = factories.get_prepared_data_for_trainer(
                        a.data, dirs.datasets, dirs.cache, namespace=factory_namespace,
                        factory_version=a.factory_version)
                print(f"Data initialized in {sw.time:.2f} s.")

            with indent_print('\nInitializing model...'):
                experiment.model = model = init_model(
                    a.model, a.input_adapter, a.verbosity, device, distributed, data,
                    namespace=factory_namespace)

            with indent_print('\nInitializing trainer and evaluation...'):
                trainer, (metrics, main_metrics) = get_trainer_and_metrics(
                    a.trainer, a.metrics, a.deterministic, distributed, model,
                    a.verbosity, namespace=factory_namespace, data=experiment.data,
                    main_metrics_str=a.main_metrics)
                # Trainer already receives data via factory; avoid post-construction mutation.
                experiment.trainer = trainer

            define_training_loop_actions(trainer, cpman, experiment.data, logger,
                                         main_metrics=main_metrics, tracker=tracker,
                                         quick_eval_count=a.quick_eval_count)
        finally:
            if resuming_required:
                state, summary, _ = load_checkpoint_for_resume(cpman, a.resume, map_location=device)
                logger.load_state_dict(summary['logger'])
                logger.print_all()

        experiment.attachments = eval(training_args.attach, dict(), factory_namespace)

        if resuming_required:
            trainer.load_state_dict(state)
        elif a.params is not None:
            with indent_print("\nLoading parameters..."):
                print(a.params)
                load_parameters(model, a.params, dirs.pretrained)

        return TrainingExperiment(**experiment.__dict__,
                                  checkpoint_resumption=checkpoint_resumption, logger=logger,
                                  training_args=training_args)


@contextlib.contextmanager
def open_experiment(training_args: TrainingExperimentFactoryArgs, dirs, *,
                    track_checkpoint_evaluation: bool = False) -> T.Iterator[TrainingExperiment]:
    """Creates the experiment of `training_args` with its tracker, and finishes the tracker run
    when the `with` block ends, with exit code 1 if an exception propagates, also from the
    creation of the experiment.

    Args:
        track_checkpoint_evaluation: Whether the tracker logs evaluations of the loaded
            checkpoint to the existing tracker run of the experiment
            (`make_checkpoint_evaluation_tracker`) instead of tracking training
            (`make_tracker`).
    """
    with indent_print('\nInitializing checkpoint manager and tracker...'):
        cpman = create_checkpoint_manager(training_args, dirs.saved_states)
        tracker = (make_checkpoint_evaluation_tracker(
                       training_args, cpman.experiment_dir,
                       get_loaded_checkpoint(cpman, training_args.resume))
                   if track_checkpoint_evaluation
                   else make_tracker(training_args, cpman.experiment_dir))
    try:
        yield TrainingExperiment.from_args(training_args, dirs, cpman=cpman, tracker=tracker)
    except BaseException:
        if tracker is not None:
            tracker.finish(exit_code=1)
        raise
    if tracker is not None:
        tracker.finish(exit_code=0)
