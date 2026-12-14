"""Copies existing results of a training experiment into the summary of its W&B run, without
logging steps (`vidlu.experiments.tracking.update_wandb_run_summary`):

- the evaluations of the best and the last checkpoint of the base model, under
  `<split>_best/<metric>` and `<split>_last/<metric>`, the keys of evaluations of a loaded
  checkpoint (`vidlu.experiments.tracking.get_checkpoint_evaluation_split_name`);
- the averages of the summaries of sequential enhancement (`seq.pipeline.train_seq_enh`), under
  `seq_enh/<configuration ID>/<split>/<metric>` for the best checkpoints of the LSTMs and
  `seq_enh/<configuration ID>_last/<split>/<metric>` for the last ones
  (`seq.pipeline.get_lstm_checkpoint_suffix`), and those of the base model on the same segments
  under `seq_enh/<configuration ID>/base_on_seq_enh_segments/<split>/<metric>`.

Usage:
    python -m vidlu_irap_gaim.tools.wandb_results <experiment directory> --base_results <JSON> --dry_run
"""

import argparse
import json
import typing as T
from pathlib import Path

from vidlu.experiments.tracking import (get_checkpoint_evaluation_split_name, get_wandb_run_path,
                                        to_summary_items, update_wandb_run_summary)

from vidlu_irap_gaim.seq.pipeline import get_lstm_checkpoint_suffix, get_seq_enh_output_dir

SEQ_ENH_KEY_PREFIX = "seq_enh"


def get_base_split_to_metrics(
        checkpoint_to_split_to_metrics: T.Mapping[str, T.Mapping[str, T.Mapping]]) -> dict:
    """Converts checkpoint -> split -> metrics to `<split>_<checkpoint>` -> metrics.

    Raises:
        ValueError: If a checkpoint is not "best" or "last".
    """
    split_to_metrics = {}
    for checkpoint, checkpoint_split_to_metrics in checkpoint_to_split_to_metrics.items():
        if checkpoint not in ("best", "last"):
            raise ValueError(f"The checkpoint {checkpoint!r} is not 'best' or 'last'.")
        for split, metrics in checkpoint_split_to_metrics.items():
            split_to_metrics[get_checkpoint_evaluation_split_name(split, checkpoint)] = metrics
    return split_to_metrics


def get_seq_enh_split_to_metrics(summary: T.Mapping[str, T.Any], configuration_id: str) -> dict:
    """Maps `seq_enh/<configuration_id>/<split>` to the averages of sequential enhancement with
    the best checkpoints of the LSTMs, `seq_enh/<configuration_id>_last/<split>` to those with
    the last ones, and `seq_enh/<configuration_id>/base_on_seq_enh_segments/<split>` to those of
    the base model on the same segments, from a summary of `train_seq_enh`. Summaries written
    before the last checkpoints were evaluated have no averages of them."""
    prefix = f"{SEQ_ENH_KEY_PREFIX}/{configuration_id}"
    last_prefix = prefix + get_lstm_checkpoint_suffix("last")
    split_to_metrics = {}
    for split, averages in summary["averages"].items():
        split_to_metrics[f"{prefix}/{split}"] = averages["seq_enh"]
        if "seq_enh_last" in averages:
            split_to_metrics[f"{last_prefix}/{split}"] = averages["seq_enh_last"]
        split_to_metrics[f"{prefix}/base_on_seq_enh_segments/{split}"] = averages["base"]
    return split_to_metrics


def find_seq_enh_summary_paths(experiment_dir: str | Path) -> list[Path]:
    """Finds the summary files of sequential enhancement in the experiment directory, on any base
    checkpoint (see `seq.pipeline.get_seq_enh_summary_path`)."""
    return sorted(Path(experiment_dir).glob(f"{get_seq_enh_output_dir('', '*').name}/*.json"))


def _load_seq_enh_summary(path: Path) -> dict:
    summary = json.loads(path.read_text())
    if "averages" not in summary:
        raise ValueError(f"{path} is not a summary of train_seq_enh: it has no 'averages'.")
    return summary


def _check_configuration_ids_are_unique(summary_paths: T.Sequence[Path]) -> None:
    """Raises a ValueError if two summaries are of the same configuration, i.e. on different base
    checkpoints, since their keys do not name the base checkpoint."""
    configuration_ids = [p.stem for p in summary_paths]
    if repeated := sorted({i for i in configuration_ids if configuration_ids.count(i) > 1}):
        raise ValueError(f"There are summaries of the configurations {repeated} on more than one"
                         f" base checkpoint: {[str(p) for p in summary_paths]}. Give those of"
                         f" one base checkpoint with seq_enh_summaries.")


def update_wandb_results(experiment_dir: str | Path, base_results: str | Path | None = None,
                         seq_enh_summaries: T.Sequence[str | Path] | None = None,
                         dry_run: bool = False) -> dict:
    """Sets the results in the summary of the W&B run of the experiment and prints them.

    Args:
        experiment_dir: The directory of the training experiment, with its W&B run ID (see
            `vidlu.experiments.tracking.get_wandb_run_path`).
        base_results: A JSON file with the evaluations of the base model,
            `{<checkpoint>: {<split>: {<metric>: <value>}}}`, with the checkpoint "best" or
            "last". Nested metric values become dotted keys
            (`vidlu.experiments.tracking.flatten_scalars`).
        seq_enh_summaries: Summary files of `train_seq_enh`, named by the configuration ID
            (`seq.pipeline.get_seq_enh_summary_path`). None for all of the experiment.
        dry_run: Whether to only check the run and print the items, without writing.

    Returns:
        The summary items.

    Raises:
        ValueError: If there are no results.
    """
    run_path = get_wandb_run_path(experiment_dir)
    split_to_metrics = {}
    if base_results is not None:
        split_to_metrics.update(
            get_base_split_to_metrics(json.loads(Path(base_results).read_text())))
    summary_paths = (find_seq_enh_summary_paths(experiment_dir) if seq_enh_summaries is None
                     else [Path(p) for p in seq_enh_summaries])
    _check_configuration_ids_are_unique(summary_paths)
    for path in summary_paths:
        split_to_metrics.update(
            get_seq_enh_split_to_metrics(_load_seq_enh_summary(path), configuration_id=path.stem))
    if not (summary_items := to_summary_items(split_to_metrics)):
        raise ValueError(f"There are no results to write for {experiment_dir}.")
    print(f"Summary items of the W&B run {run_path}:")
    for key, value in summary_items.items():
        print(f"  {key}: {value}")
    update_wandb_run_summary(run_path, summary_items, dry_run=dry_run)
    print("Dry run: nothing was written." if dry_run else
          f"Wrote {len(summary_items)} summary items.")
    return summary_items


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment_dir", type=Path,
                        help="The directory of the training experiment (`run.py get_path`).")
    parser.add_argument("--base_results", type=Path, default=None,
                        help='JSON file {"best"|"last": {<split>: {<metric>: <value>}}}.')
    parser.add_argument("--seq_enh_summaries", type=Path, nargs="*", default=None,
                        help="Summary files of train_seq_enh. Default: all of the experiment.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Check the run and print the items without writing.")
    args = parser.parse_args()
    update_wandb_results(args.experiment_dir, base_results=args.base_results,
                         seq_enh_summaries=args.seq_enh_summaries, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
