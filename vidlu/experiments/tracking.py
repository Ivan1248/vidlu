"""Experiment-tracking backends, and updating the summary of an ended W&B run."""

import os
import typing as T
from pathlib import Path

import numpy as np
import PIL.Image as pimg

from vidlu.utils import tree

# The cell types of a tracker table row (`log_table`). The unions also work with `isinstance`.
PlainTableCell = str | int | float | bool | None
TableCell = PlainTableCell | pimg.Image

WANDB_RUN_ID_FILE_NAME = "wandb_run_id.txt"

# The states of a W&B run whose process has ended (see `update_wandb_run_summary`).
_ENDED_WANDB_RUN_STATES = ("finished", "failed", "crashed", "killed")


def get_wandb_run_id_path(experiment_dir: str | os.PathLike) -> Path:
    """Returns the file in which the `WandbTracker` of an experiment stores its W&B run id."""
    return Path(experiment_dir) / WANDB_RUN_ID_FILE_NAME


def read_wandb_run_id(run_id_path: Path) -> str:
    """Reads the W&B run id stored at `run_id_path`.

    Raises:
        FileNotFoundError: If `run_id_path` does not exist.
        ValueError: If `run_id_path` is empty.
    """
    if not run_id_path.exists():
        raise FileNotFoundError(f"There is no W&B run: {run_id_path} does not exist.")
    if not (run_id := run_id_path.read_text().strip()):
        raise ValueError(f"There is no W&B run: {run_id_path} is empty.")
    return run_id


class MetricTracker(T.Protocol):
    """A sink for the scalar metrics, images and example tables of an experiment, e.g. a W&B
    backend (`WandbTracker`)."""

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
    loaded (`checkpoint_resumption` is None)."""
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


def get_wandb_project() -> str:
    """Returns the W&B project of the runs: `WANDB_PROJECT`, or "vidlu" if it is not set."""
    return os.environ.get("WANDB_PROJECT", "vidlu")


def add_split_prefix(payload: T.Mapping[str, T.Any], split: str | None) -> dict:
    """Returns `payload` with the keys `<split>/<key>`, or unchanged keys if `split` is None."""
    return dict(payload) if split is None else {f"{split}/{k}": v for k, v in payload.items()}


def flatten_scalars(metrics: T.Mapping[str, T.Any]) -> dict:
    """Flattens nested dicts to dotted keys and keeps only scalar values.

    Numpy scalars and 0-d arrays are converted to Python scalars. Arrays with
    `ndim >= 1` (e.g. confusion matrices) and other non-scalar values are
    dropped.
    """
    out = {}
    for path, v in tree.flatten(metrics, tree_type=T.Mapping):
        key = ".".join(map(str, path))
        if isinstance(v, (bool, int, float, np.floating, np.integer)):
            out[key] = v.item() if isinstance(v, (np.floating, np.integer)) else v
        elif isinstance(v, np.ndarray) and v.ndim == 0:
            out[key] = v.item()
    return out


def _import_wandb():
    try:
        import wandb
    except ImportError as e:
        raise ImportError(
            'The "wandb" tracker requires the wandb package: pip install wandb.') from e
    return wandb


class WandbTracker:
    """A `MetricTracker` backed by Weights & Biases.

    The run id is persisted to `run_id_path` so that a resumed experiment
    continues the same W&B run. The W&B entity/project/mode are configured via
    the standard `WANDB_ENTITY`/`WANDB_PROJECT`/`WANDB_MODE` environment
    variables (the project defaults to "vidlu", see `get_wandb_project`).

    Args:
        run_id_path: File in which the W&B run id is persisted.
        resume: Which run is tracked:
            - None: a new run.
            - "allow": the run whose id is stored at `run_id_path` if the file exists, else a
              new run.
            - "must": the run whose id is stored at `run_id_path`. It is an error if the file
              does not exist or if W&B has no such run in the project.
        run_name: Display name of the run (e.g. the vidlu experiment name). None keeps the name
            of a continued run.
        config: Serializable experiment configuration stored with the run. None keeps the
            configuration of a continued run.

    Raises:
        FileNotFoundError, ValueError: See `read_wandb_run_id`, if `resume` is "must", or if
            it is "allow" and `run_id_path` exists.
    """

    def __init__(self, run_id_path: Path, resume: T.Literal["allow", "must"] | None,
                 run_name: str | None = None, config: T.Mapping[str, T.Any] | None = None):
        wandb = _import_wandb()
        self._wandb = wandb
        run_id = (read_wandb_run_id(run_id_path)
                  if resume == "must" or (resume == "allow" and run_id_path.exists()) else None)
        self._run = wandb.init(project=get_wandb_project(), name=run_name, id=run_id,
                               resume=resume if run_id else None,
                               config=None if config is None else dict(config))
        run_id_path.parent.mkdir(parents=True, exist_ok=True)
        run_id_path.write_text(self._run.id)
        # Start the step clamping (`_clamp_step`) from the first step of a continued run, so
        # that e.g. the evaluation of a continued experiment is not logged at a step that W&B
        # drops as lower than the run's step. `Run.starting_step` comes from the resume response
        # (`Run._set_run_obj` in wandb 0.28.1). `Run.step` is 0 for a continued run.
        self._last_step = self._run.starting_step

    def _clamp_step(self, step: int) -> int:
        # W&B requires non-decreasing steps; clamping absorbs edge cases such as
        # the initial evaluation before any training step.
        self._last_step = max(int(step), self._last_step)
        return self._last_step

    def _log(self, payload: T.Mapping[str, T.Any], step: int, split: str | None) -> None:
        """Applies the split prefix, clamps the step, and logs a non-empty payload."""
        payload = add_split_prefix(payload, split)
        step = self._clamp_step(step)
        if payload:
            self._wandb.log(payload, step=step)

    def log_scalars(self, metrics: T.Mapping[str, T.Any], step: int,
                    split: str | None = None) -> None:
        self._log(flatten_scalars(metrics), step, split)

    def log_images(self, images: T.Mapping[str, T.Any], step: int,
                   split: str | None = None) -> None:
        """Logs images (tensors, ndarrays, PIL images, or `wandb.Image`s)."""
        self._log({k: v if isinstance(v, self._wandb.Image) else self._wandb.Image(v)
                   for k, v in images.items()}, step, split)

    def log_table(self, name: str, rows: T.Sequence[T.Mapping[str, TableCell]], step: int,
                  split: str | None = None) -> None:
        """Logs rows with equal keys as a `wandb.Table`. PIL image cells become `wandb.Image`s.

        Raises:
            ValueError: If `rows` is empty or the rows have different keys.
            TypeError: If a cell is not a `TableCell`.
        """
        if len(rows) == 0:
            raise ValueError(f"Table {name!r} has no rows.")
        columns = list(rows[0])
        if any(list(row) != columns for row in rows):
            raise ValueError(f"The rows of table {name!r} have different keys.")
        self._log({name: self._wandb.Table(
            columns=columns,
            data=[[self._to_table_cell(row[c], column=c) for c in columns] for row in rows])},
            step, split)

    def _to_table_cell(self, value, column: str):
        if isinstance(value, pimg.Image):
            return self._wandb.Image(value)
        if isinstance(value, PlainTableCell):
            return value
        raise TypeError(f"Unsupported table cell type {type(value)} in column {column!r}.")

    def finish(self, exit_code: int = 0) -> None:
        self._wandb.finish(exit_code=exit_code)


# Summary of an ended run ##########################################################################

def get_wandb_run_path(experiment_dir: str | os.PathLike) -> str:
    """Returns `<project>/<run id>`, the W&B run of the `WandbTracker` of the experiment in
    `experiment_dir`, in the project of `get_wandb_project`. The W&B public API takes the
    entity from `WANDB_ENTITY` or the default entity of the user, as `wandb.init` does.

    Raises:
        FileNotFoundError, ValueError: See `read_wandb_run_id`.
    """
    return f"{get_wandb_project()}/{read_wandb_run_id(get_wandb_run_id_path(experiment_dir))}"


def to_summary_items(split_to_metrics: T.Mapping[str, T.Mapping[str, T.Any]]) -> dict:
    """Returns the scalars of `split_to_metrics` under the keys that `WandbTracker.log_scalars` logs
    the metrics of a split with: `<split>/<key>`, with the keys of `flatten_scalars`.

    Raises:
        ValueError: If two scalars get the same key.
    """
    items = {}
    for split, metrics in split_to_metrics.items():
        for key, value in add_split_prefix(flatten_scalars(metrics), split).items():
            if key in items:
                raise ValueError(f"Two summary items have the key {key!r}.")
            items[key] = value
    return items


def update_wandb_run_summary(run_path: str, summary_items: T.Mapping[str, T.Any], *,
                             dry_run: bool = False) -> None:
    """Sets `summary_items` in the summary of the W&B run `run_path` through the W&B public
    API, without logging a step. The other summary items are kept.

    Only a run whose process has ended is updated, since the process of a running run sends its
    whole summary, which replaces the items set here.

    Args:
        dry_run: Whether to only check that the run exists and has ended, without writing.

    Raises:
        RuntimeError: If the process of the run has not ended.
    """
    run = _import_wandb().Api().run(run_path)
    if run.state not in _ENDED_WANDB_RUN_STATES:
        raise RuntimeError(f"The W&B run {run_path} is {run.state}. Only the summary of a run"
                           f" that is {', '.join(_ENDED_WANDB_RUN_STATES)} can be updated.")
    if not dry_run:
        run.summary.update(dict(summary_items))
