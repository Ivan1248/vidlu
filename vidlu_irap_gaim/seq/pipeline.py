"""Single-command sequential-enhancement pipeline.

Runs the whole sequential-enhancement stage (output extraction and caching, and
per-attribute LSTM training) from one command, on top of a trained base
classifier experiment:

  python scripts/run.py test <data> <input_adapter> <model> <trainer> -e _ -r best \\
    -m "irap_gaim:train_seq_enh(e, KACAN_PAPER_SEQ_ENH)"

The outputs and targets of the base model are cached per base checkpoint and `output_data`
(`get_output_cache_dir`) and reused on reruns. Each attribute's LSTM is trained as a regular
vidlu experiment, reproducible with the printed `run.py train` command.
`write_seq_enh_predictions` then writes prediction files of the trained models.
"""

import dataclasses as dc
import datetime
import functools
import hashlib
import json
import math
import typing as T
from pathlib import Path

import numpy as np
import torch
from irap_data import IGNORE_LABEL_INDEX, ContextWindow, is_unlabeled_split

import vidlu.modules.utils as vmu
from vidlu.metrics import mean_over_defined_attributes
from vidlu.training.checkpoint_manager import WhichCheckpointArg, get_checkpoint_index
from vidlu.utils.path import create_file_atomic

from ..metrics import (IRAP_MAIN_METRIC, compute_irap_attribute_metrics,
                       get_irap_attribute_metric_names)
from .configurations import LSTMOptions, SeqEnhConfiguration
from .dataset import (PackedSegmentArray, check_split_groups_have_outputs, load_splits,
                      make_seq_enh_prediction_data, make_smoothing_window,
                      resolve_attribute_index)
from .feats import (SegmentOutputDirs, extract_features, get_segment_output_dirs,
                    iter_prepared_model_inputs, pack_features, read_attribute_slices,
                    write_data_output_attributes)

# Part of the cache key, so that an output directory of another layout is not reused. Version 2:
# the outputs include the targets, and the logits are float32.
OUTPUT_CACHE_FORMAT_VERSION = 2
# The file of an output cache directory that records what its outputs were extracted with.
OUTPUT_CACHE_PROVENANCE_FILE_NAME = "provenance.json"


# Output cache #####################################################################################

def get_output_cache_root(output_cache_root, vidlu_cache_dir) -> Path:
    """Returns `output_cache_root`, or `<vidlu_cache_dir>/seq_enh_outputs` if it is None.

    Args:
        vidlu_cache_dir: The cache directory of vidlu (`dirs.cache`).
    """
    return Path(vidlu_cache_dir) / "seq_enh_outputs" if output_cache_root is None else Path(
        output_cache_root)


def get_output_cache_dir(output_cache_root, experiment_name: str, checkpoint_name: str | None,
                         output_data: str | None, *,
                         format_version: int = OUTPUT_CACHE_FORMAT_VERSION) -> Path:
    """Returns the output cache directory of a base checkpoint (see `make_output_cache_dir`)."""
    key_parts = [experiment_name, checkpoint_name or "", output_data or "",
                 f"format {format_version}"]
    key = hashlib.sha1("\n".join(key_parts).encode()).hexdigest()[:12]
    return Path(output_cache_root) / key


def make_output_cache_dir(output_cache_root, experiment_name: str, checkpoint_name: str | None,
                          output_data: str | None, feat_dtype: str, *,
                          format_version: int = OUTPUT_CACHE_FORMAT_VERSION) -> Path:
    """Resolves and validates the output cache directory of a base checkpoint.

    Args:
        output_cache_root: Base cache directory path.
        experiment_name: Identifier string of the base experiment.
        checkpoint_name: Checkpoint name string, or None for parameters that were not loaded
            from a checkpoint of the experiment.
        output_data: Data factory string of the datasets that the outputs are extracted for,
            or None for the datasets of the base experiment.
        feat_dtype: Data type string for extracted features ('float16' or 'float32').
        format_version: The version of the layout of the outputs, part of the key. Defaults to
            that of the outputs of sequential enhancement.

    Returns:
        Path to the cache directory, which holds the outputs and
        `OUTPUT_CACHE_PROVENANCE_FILE_NAME`.

    Raises:
        RuntimeError: If existing provenance in the directory does not match arguments.
    """
    cache_dir = get_output_cache_dir(output_cache_root, experiment_name, checkpoint_name,
                                     output_data, format_version=format_version)
    cache_dir.mkdir(parents=True, exist_ok=True)
    provenance = dict(experiment=str(experiment_name), checkpoint=checkpoint_name,
                      output_data=output_data, feat_dtype=str(feat_dtype),
                      format_version=format_version)
    provenance_path = cache_dir / OUTPUT_CACHE_PROVENANCE_FILE_NAME
    if provenance_path.exists():
        with provenance_path.open() as f:
            recorded = json.load(f)
        differing = {k: (recorded.get(k), v) for k, v in provenance.items()
                     if recorded.get(k) != v}
        if differing:
            raise RuntimeError(
                f"The output cache {cache_dir} was created with "
                + ", ".join(f"{k}={old!r}, not {new!r}" for k, (old, new) in differing.items())
                + ". Mixing them in one directory would corrupt the packed outputs. Delete the"
                  " directory to extract again, or pass a different `output_cache_root`.")
    else:
        with provenance_path.open("w") as f:
            json.dump(provenance, f, indent=2)
    return cache_dir


def get_restored_checkpoint_name(cpman) -> str:
    """Returns the name of the checkpoint directory that the checkpoint manager `cpman` loaded.

    Raises:
        RuntimeError: If the experiment was not restored from a checkpoint.
    """
    if cpman.loaded_checkpoint_name is None:
        raise RuntimeError(
            "The base experiment was not restored from a checkpoint. Run with `-r` (last"
            " checkpoint) or `-r best`, and the same `-e` suffix as the training run, so that"
            " outputs are extracted with trained weights.")
    return cpman.loaded_checkpoint_name


def make_output_datasets(exp, output_data: str | None, dirs) -> dict:
    """Makes the datasets whose segments get outputs.

    Args:
        exp: The base experiment.
        output_data: Data factory string, or None for the datasets of the base experiment.
            The datasets are prepared like those of the base experiment.

    Raises:
        ValueError: If `output_data` does not cover the data of the base experiment (see
            `check_output_datasets_cover_base_datasets`).
        RuntimeError: If the datasets lack a split that the windows of their splits read (see
            `check_output_datasets_cover_split_groups`).
    """
    if output_data is None:
        datasets = dict(exp.data)
    else:
        from vidlu import factories
        from vidlu.experiments.experiment import make_factory_namespace

        training_args = exp.training_args
        datasets = dict(factories.get_prepared_data_for_trainer(
            output_data, dirs.datasets, dirs.cache,
            namespace=make_factory_namespace(training_args, dirs),
            factory_version=training_args.factory_version))
        check_output_datasets_cover_base_datasets(datasets, exp.data)
    check_output_datasets_cover_split_groups(datasets)
    return datasets


def check_output_datasets_cover_split_groups(output_datasets: T.Mapping) -> None:
    """Checks, before outputs are extracted for `output_datasets`, that they have segments of
    every split that the windows of their labeled splits read (see
    `check_split_groups_have_outputs`), e.g. 'unlabeled_val' for 'val' on iRAP-Vietnam.

    The labeled splits are the datasets named like a labeled split of `splits.json` in the
    metadata directory of the datasets.

    Raises:
        RuntimeError: If a split of the split group of such a dataset has segments, but none of
            them is in `output_datasets`.
    """
    metadata_dir = next(iter(output_datasets.values())).info["metadata_dir"]
    split_to_segment_ids = load_splits(metadata_dir)
    output_segment_ids = {sid for dataset in output_datasets.values()
                          for sid in dataset.info["segment_ids"]}
    labeled_splits = [name for name in output_datasets
                      if name in split_to_segment_ids and not is_unlabeled_split(name)]
    check_split_groups_have_outputs(split_to_segment_ids, labeled_splits,
                                    output_segment_ids.__contains__)


def check_output_datasets_cover_base_datasets(output_datasets: T.Mapping,
                                              base_datasets: T.Mapping) -> None:
    """Checks that each split of the base data that the output data also has is contained in
    it, with the same attributes and classes, context window (which includes whether frames may
    be missing) and metadata directory, so that the base model gets the inputs it was trained on,
    the saved targets are of its heads, and every segment it was trained or evaluated on gets
    outputs.

    Raises:
        ValueError: If a common split differs in these, or if no split is common.
    """
    common_names = [name for name in base_datasets if name in output_datasets]
    if not common_names:
        raise ValueError(f"The output data has the splits {list(output_datasets)}, none of which"
                         f" is a split of the base experiment ({list(base_datasets)}).")
    for name in common_names:
        base_info, output_info = base_datasets[name].info, output_datasets[name].info
        for key in ("class_counts", "attr_to_value_to_class_idx", "context_window",
                    "metadata_dir"):
            if _to_tuple_if_list(base_info[key]) != _to_tuple_if_list(output_info[key]):
                raise ValueError(
                    f"The split {name!r} of the output data has {key}={output_info[key]!r},"
                    f" but the base experiment has {base_info[key]!r}.")
        num_missing = len(set(base_info["segment_ids"]) - set(output_info["segment_ids"]))
        if num_missing:
            raise ValueError(
                f"{num_missing} of the {len(base_info['segment_ids'])} segments of the split"
                f" {name!r} of the base experiment are not in the output data.")


def _to_tuple_if_list(value):
    """Returns `value` as a tuple if it is a list, so that sequences compare by content."""
    return tuple(value) if isinstance(value, list) else value


def extract_seq_enh_outputs(exp, *, output_data: str | None = None, feat_dtype: str = "float16",
                            output_cache_root=None, dirs=None) -> Path:
    """Extracts and caches the per-segment outputs of a restored base model and the targets.

    Segments that have their outputs are skipped, so the function can be called again.
    Two processes must not extract into one cache directory at the same time.

    Args:
        exp: Restored base `TrainingExperiment` instance.
        output_data: Data factory string of the datasets to extract for (`make_output_datasets`),
            e.g. the base data without a segment filter.
        feat_dtype: Numerical precision for cached features ('float16' or 'float32').
        output_cache_root: Optional root directory of the output caches.
        dirs: Directory paths configuration namespace.

    Returns:
        The cache directory, whose outputs are in `get_segment_output_dirs` of it, with the
        attributes of the base model's heads (`write_data_output_attributes`).
    """
    if dirs is None:
        import dirs  # scripts/dirs.py, importable when running through scripts/run.py

    checkpoint_name = get_restored_checkpoint_name(exp.cpman)
    cache_dir = make_output_cache_dir(get_output_cache_root(output_cache_root, dirs.cache),
                                      exp.cpman.experiment_name, checkpoint_name, output_data,
                                      feat_dtype)
    # One flat directory per output kind, holding every split: segment IDs are globally
    # unique, so a split is a selection of IDs rather than a directory.
    output_dirs = get_segment_output_dirs(cache_dir)

    print(f"Sequential enhancement: output cache at {cache_dir}")
    for name, dataset in make_output_datasets(exp, output_data, dirs).items():
        stats = extract_features(exp.trainer, dataset, output_dirs, feat_dtype=feat_dtype,
                                 desc=f"Extracting outputs ({name})")
        print(f"  {name}: {stats['saved']} segments extracted, {stats['skipped']} cached.")
    # After the extraction, so that the class counts are checked against the extracted heads.
    write_data_output_attributes(cache_dir, get_base_info(exp))
    # Packed once here rather than lazily per attribute, so the cost is paid once and visibly.
    for directory in output_dirs.directories:
        pack_features(directory)
    return cache_dir


def get_base_info(exp) -> T.Mapping:
    """Returns the `info` of a dataset of the base experiment `exp`, with the attributes of the
    base model's heads (`attr_to_value_to_class_idx`), which all its datasets share.

    Individual keys are read from it, since converting the whole (lazy) info mapping could force
    evaluation of unrelated expensive entries.
    """
    return next(iter(exp.data.values())).info


# LSTM experiments #################################################################################

# The encoder each input type is read with, as a factory-string fragment. `labels` is a
# predicted class (embedded), `logits` and `feats` are vectors passed through.
INPUT_TYPE_TO_ENCODER_STR = {
    "feats": "irap_gaim.IdentityEncoder(input_dim=data.train.info.feat_dim)",
    "logits": "irap_gaim.IdentityEncoder(input_dim=data.train.info.class_count)",
    "labels": "irap_gaim.LabelEmbeddingEncoder(num_embeddings=data.train.info.class_count)",
}


def make_lstm_model_str(lstm_options: LSTMOptions) -> str:
    """Makes the model factory string of an attribute's LSTM. It states the size, so that the
    experiment path records it."""
    encoders_str = ",".join(f"{name}={INPUT_TYPE_TO_ENCODER_STR[name]}"
                            for name in lstm_options.input_types)
    # The window of the model comes from the dataset: `classified_index` rather than the
    # sequence midpoint, so the local-context output is read at the classified segment whatever
    # window `context_offsets` describes, and whether its positions may be missing.
    return (f"irap_gaim.GeneralLSTMModel,n_classes=data.train.info.class_count,"
            f"classified_index=data.train.info.classified_index,"
            f"allow_missing_positions=data.train.info.allow_missing_positions,"
            f"hidden_dim={lstm_options.hidden_dim},n_layers={lstm_options.num_layers},"
            f"input_encoders=dict({encoders_str})")


# The iRAP metrics for the single attribute the LSTM predicts. Accuracy alone is misleading
# here: iRAP attributes are strongly imbalanced, so a class-frequency predictor already scores
# high accuracy.
LSTM_METRICS = "irap_gaim.get_irap_attribute_metrics(data.train.info.class_count)"


def make_lstm_experiment_args(*, output_dir, attribute, metadata_dir, context_offsets,
                              allow_missing_positions: bool, lstm_options: LSTMOptions,
                              trainer_str: str, main_metrics_str: str, resume, tracker, device,
                              seed: int):
    """Constructs experiment factory arguments for a single-attribute LSTM training run, with
    the metrics `LSTM_METRICS`.

    Args:
        output_dir: Directory of the base model's cached outputs.
        attribute: Attribute index or name.
        metadata_dir: Path to metadata directory.
        context_offsets: Offsets of the smoothing window around the classified segment.
        allow_missing_positions: Whether the windows may have missing positions.
        lstm_options: The inputs and the size of the model.
        trainer_str: Trainer factory string.
        main_metrics_str: Primary metric string.
        resume: Checkpoint resume mode.
        tracker: Experiment tracker specification.
        device: Target execution device.
        seed: Training seed.

    Returns:
        TrainingExperimentFactoryArgs instance.
    """
    from vidlu.experiments.experiment import TrainingExperimentFactoryArgs

    offsets_str = str(tuple(context_offsets)).replace(" ", "")
    input_types_str = str(tuple(lstm_options.input_types)).replace(" ", "")
    data_str = (f"irap_gaim.make_seq_enh_data(output_dir='{Path(output_dir).as_posix()}',"
                f"attribute={attribute!r},metadata_dir='{Path(metadata_dir).as_posix()}',"
                f"context_offsets={offsets_str},input_types={input_types_str},"
                f"allow_missing_positions={allow_missing_positions})")
    return TrainingExperimentFactoryArgs(
        data=data_str, input_adapter="id", model=make_lstm_model_str(lstm_options),
        trainer=trainer_str, metrics=LSTM_METRICS, main_metrics=main_metrics_str, params=None,
        attach="[]",
        # `alias=module`, not Python's `module as alias`: `parse_aliased_imports_expression`
        # strips spaces and splits on '=', so the latter reaches importlib as one name.
        imports="irap_gaim=vidlu_irap_gaim",
        pre="", experiment_suffix=str(attribute), quick_eval_count=100, resume=resume,
        tracker=tracker, device=device, verbosity=1, deterministic=False,
        factory_version=2, distributed=False, seed=seed)


def make_configured_lstm_experiment_args(
        configuration: SeqEnhConfiguration, attribute: int, attribute_name: str, *, output_dir,
        metadata_dir, main_metrics_str: str, resume, tracker, device, seed: int):
    """Returns `make_lstm_experiment_args` with the window, the model and the trainer of the
    attribute in `configuration`, which `train_seq_enh` trains and `write_seq_enh_predictions`
    loads.

    Args:
        attribute: The attribute index.
        attribute_name: Its name, which selects its LSTM options.
        Other arguments: See `make_lstm_experiment_args`.
    """
    return make_lstm_experiment_args(
        output_dir=output_dir, attribute=attribute, metadata_dir=metadata_dir,
        context_offsets=configuration.context_offsets,
        allow_missing_positions=configuration.allow_missing_positions,
        lstm_options=configuration.get_lstm_options(attribute_name),
        trainer_str=configuration.lstm_trainer, main_metrics_str=main_metrics_str,
        resume=resume, tracker=tracker, device=device, seed=seed)


def get_lstm_resume(lstm_checkpoint: WhichCheckpointArg) -> str:
    """The `resume` of the experiment arguments that loads `lstm_checkpoint` of a trained LSTM:
    the checkpoint with the best validation main metric, or that of the last epoch."""
    return {"best": "best", "last": "strict"}[lstm_checkpoint]


@dc.dataclass(frozen=True)
class CheckpointEvaluation:
    """The evaluation of a checkpoint of an LSTM experiment.

    Attributes:
        checkpoint_name: The name of the checkpoint directory.
        split_to_metrics: Split name -> metric name -> value, for the evaluation splits.
    """

    checkpoint_name: str
    split_to_metrics: T.Mapping[str, T.Mapping[str, float]]


@dc.dataclass(frozen=True)
class LSTMExperimentResult:
    """The evaluation of an attribute's LSTM experiment.

    Attributes:
        best: The evaluation of the checkpoint with the best validation main metric.
        last: The evaluation of the checkpoint of the last epoch.
        split_to_segment_ids: Split name -> the classified segments, in example order.
        per_epoch: The evaluation of the checkpoint of every evaluated epoch (see
            `get_per_epoch_metrics`), or None if the experiment did not keep them.
    """

    best: CheckpointEvaluation
    last: CheckpointEvaluation
    split_to_segment_ids: T.Mapping[str, tuple[str, ...]]
    per_epoch: list[dict] | None = None


#: File in an LSTM experiment directory with the evaluation of every evaluated epoch.
PER_EPOCH_METRICS_FILE_NAME = "per_epoch_metrics.json"


def get_evaluation_datasets(data: T.Mapping) -> dict:
    """Returns the entries of `data` that an LSTM experiment is evaluated on: the non-empty `val*`
    and `test*` splits."""
    return {name: ds for name, ds in data.items()
            if name.startswith(("val", "test")) and len(ds) > 0}


def evaluate_on_datasets(trainer, split_to_dataset: T.Mapping, metric_names) -> dict:
    """Evaluates the trainer's current model on each dataset: split name -> metric name -> value."""
    split_to_metrics = {}
    for name, ds in split_to_dataset.items():
        metrics = trainer.eval(ds, split_name=name).metrics
        split_to_metrics[name] = {k: metrics[k] for k in metric_names}
    return split_to_metrics


def get_per_epoch_metrics(lstm_exp, split_to_dataset: T.Mapping, metric_names) -> list | None:
    """Returns the evaluation of the checkpoint of every evaluated epoch of a trained LSTM
    experiment.

    The evaluations are computed from the checkpoints and written to
    `PER_EPOCH_METRICS_FILE_NAME` in the experiment directory, or read from there if they were
    computed before. They show the learning curves and allow choosing the epoch by the test
    score as the original code does (`select_epoch_on_test`).

    Returns:
        A list with an entry `{"checkpoint", "num_epochs", "splits"}` per evaluated epoch, in
        order, `"splits"` mapping split names to metrics. None if the experiment does not have
        a checkpoint of each evaluated epoch, e.g. because old checkpoints were deleted during
        training.

    Raises:
        RuntimeError: If the written evaluations are not those of the experiment's checkpoints,
            or lack a split of `split_to_dataset` or a metric of `metric_names`.
    """
    cpman, trainer = lstm_exp.cpman, lstm_exp.trainer
    path = cpman.experiment_dir / PER_EPOCH_METRICS_FILE_NAME
    if path.exists():
        per_epoch = json.loads(path.read_text())
        if not_evaluated := set(cpman.saved) - {e["checkpoint"] for e in per_epoch}:
            raise RuntimeError(f"{path} does not have the checkpoints {sorted(not_evaluated)}"
                               f" of the experiment. It may be from an earlier training.")
        for entry in per_epoch:
            if missing := [f"{split}/{name}" for split in split_to_dataset for name in metric_names
                           if name not in entry["splits"].get(split, {})]:
                raise RuntimeError(
                    f"{path} does not have the metrics {missing} of the checkpoint"
                    f" {entry['checkpoint']}. It may be from an earlier version of the metrics."
                    f" Delete it to evaluate the best and the last checkpoint again.")
        return per_epoch
    # A checkpoint is saved at each evaluated epoch, with consecutive indices from 0, so a gap
    # means that checkpoints were deleted.
    checkpoint_names = list(cpman.saved)
    if [get_checkpoint_index(n) for n in checkpoint_names] != list(range(len(checkpoint_names))):
        print(f"No per-epoch metrics: the experiment has the checkpoints {checkpoint_names}, not"
              f" one of each evaluated epoch.")
        return None
    per_epoch = []
    for name, (state, summary, _) in zip(checkpoint_names, cpman.load_all()):
        trainer.load_state_dict(state)
        per_epoch.append(dict(
            checkpoint=name, num_epochs=summary["epoch"] + 1,
            splits=to_json_value(evaluate_on_datasets(trainer, split_to_dataset, metric_names))))
    create_file_atomic(path, lambda f: json.dump(per_epoch, f, indent=1), mode="w")
    return per_epoch


def select_epoch_on_test(per_epoch: T.Sequence[T.Mapping]) -> T.Mapping:
    """Returns the entry of `per_epoch` with the highest test mF1, the first of equal ones.

    This is how the original code chooses the reported epoch of an LSTM: `seq_enh.py:230` of
    irap_gaim at commit e8aabad sorts the epochs by `sorted(t[1].items())[0]`, the `'test'`
    entry of `{'val': ..., 'test': ...}`. It is optimistic and only for comparison.
    """
    return max(per_epoch, key=lambda entry: entry["splits"]["test"]["mF1"])


def evaluate_lstm_checkpoint(lstm_exp, checkpoint_kind: WhichCheckpointArg,
                             split_to_dataset: T.Mapping, metric_names,
                             per_epoch: T.Sequence[T.Mapping] | None) -> CheckpointEvaluation:
    """Returns the evaluation of the best or the last checkpoint of a trained LSTM experiment.

    It is taken from the entry of the checkpoint in `per_epoch`. Without `per_epoch`, the
    checkpoint is loaded into the trainer and evaluated.

    Args:
        lstm_exp: The LSTM experiment, with its checkpoints.
        checkpoint_kind: 'best' for the checkpoint with the best validation main metric, 'last'
            for that of the last epoch.
        split_to_dataset, metric_names: The splits and the metrics of the evaluation.
        per_epoch: The evaluations of `get_per_epoch_metrics`, or None.
    """
    cpman = lstm_exp.cpman
    checkpoint_path, load = ((cpman.best_checkpoint_path, cpman.load_best)
                             if checkpoint_kind == "best"
                             else (cpman.last_checkpoint_path, cpman.load_last))
    checkpoint_name = checkpoint_path.name
    if per_epoch is None:
        print(f"Evaluating the {checkpoint_kind} checkpoint, {checkpoint_name}.")
        state, _, _ = load()
        lstm_exp.trainer.load_state_dict(state)
        split_to_metrics = evaluate_on_datasets(lstm_exp.trainer, split_to_dataset, metric_names)
    else:
        [entry] = [e for e in per_epoch if e["checkpoint"] == checkpoint_name]
        split_to_metrics = {split: {name: entry["splits"][split][name] for name in metric_names}
                            for split in split_to_dataset}
    return CheckpointEvaluation(checkpoint_name, to_json_value(split_to_metrics))


def _train_lstm_experiment(args, dirs) -> LSTMExperimentResult:
    """Builds and trains one LSTM experiment, and evaluates the checkpoint of every evaluated
    epoch (`get_per_epoch_metrics`) and the best and the last checkpoint
    (`evaluate_lstm_checkpoint`) on the validation and test splits. A finished experiment is
    only evaluated."""
    from vidlu.experiments.experiment import get_experiment_command, open_experiment, seed_rngs
    from vidlu.training import get_training_data

    print("\nLSTM experiment command (standalone-reproducible):\n"
          + get_experiment_command(args))
    # The RNG state that `run.py train` creates an experiment from, so that the printed
    # command reproduces this run.
    seed_rngs(args.seed)
    with open_experiment(args, dirs) as lstm_exp:
        # The checkpoint of every evaluated epoch is kept until `get_per_epoch_metrics` has
        # evaluated it. The checkpoint manager deletes old checkpoints when it saves one.
        lstm_exp.cpman.n_recent_kept = math.inf
        lstm_exp.trainer.train(*get_training_data(lstm_exp.data).values(), restart=False)

        metric_names = (*get_irap_attribute_metric_names(), "n")
        split_to_dataset = get_evaluation_datasets(lstm_exp.data)
        per_epoch = get_per_epoch_metrics(lstm_exp, split_to_dataset, metric_names)
        best = evaluate_lstm_checkpoint(lstm_exp, "best", split_to_dataset, metric_names,
                                        per_epoch)
        # Without `per_epoch`, a checkpoint is evaluated anew, so the best one is not twice.
        last = (best if lstm_exp.cpman.last_checkpoint_path == lstm_exp.cpman.best_checkpoint_path
                else evaluate_lstm_checkpoint(lstm_exp, "last", split_to_dataset, metric_names,
                                              per_epoch))
        split_to_segment_ids = {name: tuple(ds.info.segment_ids)
                                for name, ds in split_to_dataset.items()}
        # After the evaluation, which may load the best and the last checkpoint.
        lstm_exp.cpman.remove_old_checkpoints(n_recent_kept=1)
    return LSTMExperimentResult(best=best, last=last, split_to_segment_ids=split_to_segment_ids,
                                per_epoch=per_epoch)


# Attributes #######################################################################################

def get_evaluated_attribute_indices(base_info) -> list[int]:
    """Retrieves indices of attributes evaluated by the base multi-attribute experiment.

    Args:
        base_info: Dataset `info` mapping containing `attr_to_num_labeled` and `attr_to_value_to_class_idx`.

    Returns:
        List of integer attribute indices with labeled training examples.
    """
    from irap_data.attrs import (get_attrs_to_include, filter_labeled_attrs,
                                 map_attr_names_to_indices)

    names = filter_labeled_attrs(get_attrs_to_include(), base_info["attr_to_num_labeled"])
    return map_attr_names_to_indices(names, list(base_info["attr_to_value_to_class_idx"].keys()))


def get_configured_attribute_indices(configuration: SeqEnhConfiguration,
                                     evaluated_attributes: T.Sequence[int],
                                     ordered_attrs: T.Sequence[str]) -> list[int]:
    """Returns the indices of the attributes that get a model in `configuration`.

    Args:
        evaluated_attributes: Indices of the attributes that the base model is evaluated on.
        ordered_attrs: The attribute names in index order.

    Returns:
        `evaluated_attributes` if the configuration names no attributes. Otherwise the named
        attributes that are among them, in the order of the configuration. An attribute that
        the base model is not evaluated on has no labels in this dataset.

    Raises:
        ValueError: If the configuration names an attribute that the metadata does not have.
    """
    if configuration.attributes is None:
        return list(evaluated_attributes)
    if unknown := [a for a in configuration.attributes if a not in ordered_attrs]:
        raise ValueError(f"The configuration {configuration.name!r} names the attributes"
                         f" {unknown}, which the metadata does not have.")
    indices = [ordered_attrs.index(a) for a in configuration.attributes]
    return [i for i in indices if i in set(evaluated_attributes)]


# Scoring ##########################################################################################

def compute_base_metrics_on_segments(output_dirs: SegmentOutputDirs,
                                     attributes: T.Sequence[int],
                                     segment_ids: T.Sequence[str]) -> dict[int, dict[str, float]]:
    """Scores the cached logits of the base model on the labeled ones of `segment_ids`, for
    each attribute of `attributes`, with the cached targets and
    `compute_irap_attribute_metrics`.

    Returns:
        Attribute index -> metric name -> value.
    """
    logit_store = PackedSegmentArray(output_dirs.logits)
    label_store = PackedSegmentArray(output_dirs.labels)
    attribute_slices = read_attribute_slices(output_dirs.logits)
    segment_ids = list(segment_ids)
    attribute_to_metrics = {}
    for attribute in attributes:
        targets = label_store.rows(segment_ids, slice(attribute, attribute + 1))[:, 0]
        is_labeled = targets != IGNORE_LABEL_INDEX
        logits = logit_store.rows(segment_ids, slice(*attribute_slices[attribute]))[is_labeled]
        attribute_to_metrics[attribute] = compute_irap_attribute_metrics(
            torch.from_numpy(targets[is_labeled].astype(np.int64)),
            torch.from_numpy(logits.astype(np.float32)), class_count=logits.shape[1])
    return attribute_to_metrics


def summarize_multi_attribute(attribute_to_split_metrics: dict,
                              evaluated_attributes) -> tuple[dict, list[int]]:
    """Computes attribute-averaged multi-attribute metrics across individual attribute models.

    The averaged metrics are those of `get_irap_attribute_metric_names` that the attributes
    have, under the names `a<name>` of the multi-attribute metrics.

    Args:
        attribute_to_split_metrics: Mapping of attribute index to split metric dictionaries.
        evaluated_attributes: Sequence of attribute indices to aggregate.

    Returns:
        Tuple of `(split_to_metrics, missing_attributes)` where `split_to_metrics` maps
        split names to aggregated metric values.

    Raises:
        RuntimeError: If evaluated attributes have inconsistent metric sets.
    """
    missing = [a for a in evaluated_attributes if a not in attribute_to_split_metrics]
    split_to_values, split_to_metric_names = {}, {}
    for attribute in evaluated_attributes:
        for split_name, metric_values in attribute_to_split_metrics.get(attribute, {}).items():
            names = tuple(n for n in get_irap_attribute_metric_names() if n in metric_values)
            expected = split_to_metric_names.setdefault(split_name, names)
            if names != expected:
                raise RuntimeError(
                    f"On split {split_name!r}, attribute {attribute} has metrics {names} while"
                    f" the attributes before it have {expected}. Averaging them would give each"
                    f" metric a different denominator. Every attribute must be evaluated with"
                    f" the same metrics (`get_irap_attribute_metrics`).")
            metric_to_values = split_to_values.setdefault(split_name, {})
            for name in names:
                metric_to_values.setdefault(name, []).append(metric_values[name])
    # Every metric has one value per attribute (checked above), so any of them counts them.
    # An attribute with an undefined value is dropped from the average, as in
    # `MultiAttributeClassificationMetrics`, so that e.g. `MCC` of an attribute whose split
    # has a single ground-truth class does not make the whole `aMCC` NaN.
    split_to_metrics = {
        split_name: {**{f"a{name}": mean_over_defined_attributes(values)
                        for name, values in metric_to_values.items()},
                     "num_attributes": len(next(iter(metric_to_values.values()), []))}
        for split_name, metric_to_values in split_to_values.items()}
    return split_to_metrics, missing


# Summary ##########################################################################################

def get_seq_enh_configuration_id(configuration: SeqEnhConfiguration,
                                 output_data: str | None) -> str:
    """Returns `<configuration name>_<hash>`, with a hash of the configuration and
    `output_data`, which identifies the sequential enhancement of a base checkpoint."""
    content = json.dumps([dc.asdict(configuration), output_data], sort_keys=True)
    return f"{configuration.name}_{hashlib.sha256(content.encode()).hexdigest()[:8]}"


def get_lstm_checkpoint_suffix(lstm_checkpoint: WhichCheckpointArg) -> str:
    """Returns the suffix of a configuration ID (`get_seq_enh_configuration_id`) that names the
    checkpoint of the LSTMs: '' for the best and '_last' for the last.

    The method name of a base model marks its checkpoint the other way
    (`prediction_files.get_checkpoint_name_suffix`). Here the best checkpoint has no suffix, so
    that a configuration ID without a suffix names the same LSTMs in all prediction files.
    """
    return {"best": "", "last": "_last"}[lstm_checkpoint]


def get_seq_enh_output_dir(base_experiment_dir, base_checkpoint_name: str) -> Path:
    """Returns the directory of the summaries and prediction files of the sequential enhancement of
    a base checkpoint: `<base experiment directory>/seq_enh_<checkpoint>`."""
    return Path(base_experiment_dir) / f"seq_enh_{base_checkpoint_name}"


def get_seq_enh_summary_path(base_experiment_dir, base_checkpoint_name: str,
                             configuration: SeqEnhConfiguration, output_data: str | None) -> Path:
    """Returns the path where the summary of a configuration on a base checkpoint is written:
    `<get_seq_enh_output_dir>/<get_seq_enh_configuration_id>.json`."""
    return (get_seq_enh_output_dir(base_experiment_dir, base_checkpoint_name)
            / f"{get_seq_enh_configuration_id(configuration, output_data)}.json")


def to_json_value(value):
    """Returns `value` with mappings as dicts, sequences as lists and NumPy scalars as Python
    numbers."""
    if isinstance(value, T.Mapping):
        return {str(k): to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_value(v) for v in value]
    return value.item() if hasattr(value, "item") else value


def _print_split_metrics(title: str, split_to_metrics: T.Mapping[str, T.Mapping]) -> None:
    for split_name, metric_values in split_to_metrics.items():
        print(f"  {title} {split_name}: "
              + ", ".join(f"{k}={v}" for k, v in metric_values.items()))


# Pipeline #########################################################################################

def _get_configured_attributes(exp, configuration: SeqEnhConfiguration
                               ) -> tuple[Path, list[str], list[int], list[int]]:
    """Returns the metadata directory and the attribute names of the base experiment's data, and
    the indices of the attributes that the base model is evaluated on and of those that the
    configuration enhances among them.

    The attribute names are those of the data (`get_base_info`), which are the base model's
    heads, not all attributes of the metadata.

    Raises:
        RuntimeError: If the base data has no `metadata_dir` in its `info`.
        ValueError: If the configuration enhances none of the evaluated attributes.
    """
    base_info = get_base_info(exp)
    metadata_dir = base_info.get("metadata_dir")
    if metadata_dir is None:
        raise RuntimeError(
            "The base dataset does not expose metadata_dir on info; expected it from"
            " irap_data.IRAPDataset.")
    ordered_attrs = list(base_info["attr_to_value_to_class_idx"])
    evaluated = get_evaluated_attribute_indices(base_info)
    configured = get_configured_attribute_indices(configuration, evaluated, ordered_attrs)
    if len(configured) == 0:
        raise ValueError(f"None of the attributes of the configuration {configuration.name!r}"
                         f" is evaluated for the base model.")
    return Path(metadata_dir), ordered_attrs, evaluated, configured


def train_seq_enh(exp, configuration: SeqEnhConfiguration, *, output_data: str | None = None,
                  attributes=None, output_cache_root=None, feat_dtype="float16",
                  lstm_main_metric=IRAP_MAIN_METRIC, lstm_resume="?", lstm_tracker=None,
                  dirs=None):
    """Executes the complete sequential enhancement pipeline over a trained base classifier.

    Extracts and caches the per-segment outputs of the base model (`extract_seq_enh_outputs`),
    trains a `GeneralLSTMModel` per attribute, evaluates its best and its last checkpoint, and
    scores the base model from its cached logits on the same segments, so that they are
    comparable. The averages over attributes are printed, and written to
    `get_seq_enh_summary_path` if all attributes of the configuration were run. The best
    checkpoints are the result (`seq_enh`), and the last ones are reported next to them
    (`seq_enh_last`). The summary also has every epoch's evaluation of each LSTM and, as a
    diagnostic, the test averages with the epochs chosen on test as in the original code
    (`select_epoch_on_test`).

    Args:
        exp: Restored base `TrainingExperiment` instance.
        configuration: The attributes, their models, the window and the trainer.
        output_data: Data factory string of the datasets that outputs are extracted for (see
            `extract_seq_enh_outputs`). The LSTM examples are the segments with a window of
            outputs, so data without a segment filter gives more of them.
        attributes: Optional attribute indices or names, a subset of those of the
            configuration, to train only these.
        output_cache_root, feat_dtype: See `extract_seq_enh_outputs`.
        lstm_main_metric: Primary metric for LSTM checkpoint selection.
        lstm_resume: How an LSTM experiment with checkpoints starts: '?' continues it and
            'restart' trains it again.
        lstm_tracker: Optional experiment tracker identifier (e.g. 'wandb').
        dirs: Directory paths configuration namespace.

    Returns:
        The summary, a dictionary of JSON values.
    """
    if dirs is None:
        import dirs  # scripts/dirs.py, importable when running through scripts/run.py

    # Everything the LSTM experiments need is resolved before the (expensive) output
    # extraction, so a misconfiguration fails immediately instead of hours later.
    metadata_dir, ordered_attrs, evaluated, configured = _get_configured_attributes(
        exp, configuration)
    if attributes is None:
        attributes = configured
    else:
        if not isinstance(attributes, (list, tuple)):
            attributes = [attributes]
        # Indices throughout, so that the results can be matched with the configured set.
        attributes = [resolve_attribute_index(a, ordered_attrs) for a in attributes]
        if unconfigured := [ordered_attrs[a] for a in attributes if a not in configured]:
            raise ValueError(f"The attributes {unconfigured} are not among those of the"
                             f" configuration {configuration.name!r}.")
    print(f"Sequential enhancement {configuration.name!r}: training {len(attributes)} of the"
          f" {len(configured)} attributes of the configuration. The base model is evaluated"
          f" on {len(evaluated)} attributes.")
    device = str(vmu.get_device(exp.trainer.model))
    base_checkpoint_name = get_restored_checkpoint_name(exp.cpman)

    cache_dir = extract_seq_enh_outputs(exp, output_data=output_data, feat_dtype=feat_dtype,
                                        output_cache_root=output_cache_root, dirs=dirs)
    output_dirs = get_segment_output_dirs(cache_dir)

    @functools.cache
    def compute_base_split_metrics(split: str) -> dict[int, dict[str, float]]:
        """The base model on the labeled segments of its split `split`, for each trained
        attribute."""
        return compute_base_metrics_on_segments(output_dirs, attributes,
                                                exp.data[split].info["segment_ids"])

    attribute_to_result = {}
    attribute_to_base_metrics = {}
    for attribute in attributes:
        attribute_name = ordered_attrs[attribute]
        print(f"\n=== Sequential enhancement for attribute {attribute_name!r}"
              f" (index {attribute}) ===")
        args = make_configured_lstm_experiment_args(
            configuration, attribute, attribute_name, output_dir=cache_dir,
            metadata_dir=metadata_dir, main_metrics_str=lstm_main_metric, resume=lstm_resume,
            tracker=lstm_tracker, device=device, seed=exp.training_args.seed)
        result = attribute_to_result[attribute] = _train_lstm_experiment(args, dirs)
        attribute_to_base_metrics[attribute] = {
            split: compute_base_metrics_on_segments(output_dirs, [attribute],
                                                    segment_ids)[attribute]
            for split, segment_ids in result.split_to_segment_ids.items()}
        # The best and the last checkpoint are evaluated on the same segments.
        for split, metrics in result.best.split_to_metrics.items():
            num_base_segments = attribute_to_base_metrics[attribute][split]["n"]
            if num_base_segments != metrics["n"]:
                raise RuntimeError(
                    f"The base model was scored on {num_base_segments} segments of the split"
                    f" {split!r} for {attribute_name!r}, but its LSTM on {metrics['n']}.")
            if split in exp.data:
                # Fewer with a smoothing window without missing positions, or with a base model
                # whose context frames are required.
                num_labeled_segments_of_base_split = (
                    compute_base_split_metrics(split)[attribute]["n"])
                print(f"The LSTM of {attribute_name!r} is evaluated on {metrics['n']} of the"
                      f" {num_labeled_segments_of_base_split} labeled segments of the base split"
                      f" {split!r}.")

    seq_enh_averages, not_trained = summarize_multi_attribute(
        {a: r.best.split_to_metrics for a, r in attribute_to_result.items()}, configured)
    seq_enh_last_averages, _ = summarize_multi_attribute(
        {a: r.last.split_to_metrics for a, r in attribute_to_result.items()}, configured)
    base_averages, _ = summarize_multi_attribute(attribute_to_base_metrics, configured)

    # A diagnostic, to compare with the published numbers.
    attribute_to_test_selected = {a: select_epoch_on_test(r.per_epoch)
                                  for a, r in attribute_to_result.items()
                                  if r.per_epoch is not None}
    test_selected_averages, without_per_epoch = summarize_multi_attribute(
        {a: {"test": entry["splits"]["test"]} for a, entry in attribute_to_test_selected.items()},
        configured)

    # The base model on its own evaluation splits, from the cache. These numbers must equal
    # those of the base model's evaluation, which checks the cached targets and logits.
    base_split_to_averages = {}
    for split_name, dataset in exp.data.items():
        if split_name in ("val", "test"):
            split_metrics = compute_base_metrics_on_segments(
                output_dirs, evaluated, dataset.info["segment_ids"])
            averages, _ = summarize_multi_attribute(
                {a: {split_name: m} for a, m in split_metrics.items()}, evaluated)
            base_split_to_averages[split_name] = dict(
                averages[split_name], num_segments=len(dataset.info["segment_ids"]))

    summary = to_json_value(dict(
        date=datetime.date.today().isoformat(),
        base_experiment=str(exp.cpman.experiment_name),
        base_checkpoint=base_checkpoint_name,
        output_data=output_data,
        output_dir=str(cache_dir),
        configuration=dc.asdict(configuration),
        attributes={
            ordered_attrs[a]: dict(
                index=a,
                lstm_options=dc.asdict(configuration.get_lstm_options(ordered_attrs[a])),
                lstm_checkpoint=result.best.checkpoint_name,
                lstm_last_checkpoint=result.last.checkpoint_name,
                splits={split: dict(base=attribute_to_base_metrics[a][split], seq_enh=metrics,
                                    seq_enh_last=result.last.split_to_metrics[split])
                        for split, metrics in result.best.split_to_metrics.items()},
                lstm_checkpoint_selected_on_test=(
                    attribute_to_test_selected[a]["checkpoint"]
                    if a in attribute_to_test_selected else None),
                per_epoch=result.per_epoch)
            for a, result in attribute_to_result.items()},
        averages={split: dict(base=base_averages[split], seq_enh=metrics,
                              seq_enh_last=seq_enh_last_averages[split])
                  for split, metrics in seq_enh_averages.items()},
        seq_enh_epoch_selected_on_test=dict(
            description="Diagnostic, not a result: the test averages with the epoch of each"
                        " attribute chosen by its test mF1, as in the original code"
                        " (`select_epoch_on_test`). Optimistic.",
            test=test_selected_averages.get("test"),
            attributes_without_per_epoch_metrics=[ordered_attrs[a] for a in without_per_epoch]),
        base_on_base_splits=base_split_to_averages,
        not_trained=[ordered_attrs[a] for a in not_trained]))

    print(f"\nSequential enhancement summary ({configuration.name}), averaged over the"
          f" attributes of the configuration that were trained:")
    _print_split_metrics("base model on the LSTM segments,", base_averages)
    _print_split_metrics("sequential enhancement,", seq_enh_averages)
    _print_split_metrics("sequential enhancement with the last checkpoints,",
                         seq_enh_last_averages)
    _print_split_metrics("diagnostic, not a result: sequential enhancement with the epoch chosen"
                         " on test as in the original code,", test_selected_averages)
    if without_per_epoch:
        print(f"  The diagnostic leaves out {len(without_per_epoch)} attributes without"
              f" per-epoch metrics.")
    print("The base model on its own splits, over the attributes it is evaluated on (to be"
          " compared with its evaluation):")
    _print_split_metrics("base model,", base_split_to_averages)
    if not_trained:
        print("  Not trained in this run, and left out of the averages: "
              + ", ".join(ordered_attrs[a] for a in not_trained) + ".")
    else:
        summary_path = get_seq_enh_summary_path(exp.cpman.experiment_dir, base_checkpoint_name,
                                                configuration, output_data)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        create_file_atomic(summary_path, lambda f: json.dump(summary, f, indent=2), mode="w")
        print(f"Summary written to {summary_path}.")
    return summary


# Prediction files #################################################################################

def make_seq_enh_context_window(base_context_window: ContextWindow,
                                smoothing_window: ContextWindow) -> ContextWindow:
    """Returns the context window of sequential enhancement on a base model.

    Sequential enhancement reads the base model's outputs for the segments of its smoothing
    window, and the base model reads frames around each of them. So the offsets are the
    smoothing offsets and their sums with the base offsets, the required range spans the
    smoothing required range and the base required range around each of its positions, and the
    in-split range is that of the smoothing window.

    E.g. the base frames (0, -1, -4), all required, and the complete smoothing window -10..10
    give the offsets 10..-14, all required, of which -10..10 are in-split. With missing
    positions, only the classified segment of the smoothing window is required, so only the base
    required range around it is, and nothing is in-split (see `make_smoothing_window`).

    Args:
        base_context_window: The context window of the base model.
        smoothing_window: The window of the sequential enhancement model around the classified
            segment (`make_smoothing_window`).

    Returns:
        The window, with its offsets in descending order.
    """
    offsets = tuple(sorted(set(smoothing_window.offsets) | {
        smoothing_offset + base_offset for smoothing_offset in smoothing_window.offsets
        for base_offset in base_context_window.offsets}, reverse=True))
    required_positions = set(smoothing_window.required_range) | {
        smoothing_position + base_position
        for smoothing_position in smoothing_window.required_range
        for base_position in base_context_window.required_range}
    return ContextWindow(
        offsets, required_range=range(min(required_positions), max(required_positions) + 1),
        in_split_range=smoothing_window.in_split_range)


def predict_seq_enh_logits(trainer, dataset, *, batch_size: int) -> np.ndarray:
    """Computes the (N, K) logits of the model of an LSTM experiment's trainer
    (`make_lstm_model_str`) for the examples of a `SeqEnhDataset`, in order (see
    `iter_prepared_model_inputs`)."""
    trainer.model.eval()
    with torch.no_grad():
        return np.concatenate(
            [trainer.model(x).float().cpu().numpy()
             for _, x in iter_prepared_model_inputs(trainer, dataset, batch_size=batch_size)])


def write_seq_enh_predictions(exp, configuration: SeqEnhConfiguration, *,
                              prediction_output_data: str, output_data: str | None = None,
                              splits: T.Sequence[str] = ("val", "test"), output_cache_root=None,
                              feat_dtype: str = "float16", output_dir=None,
                              batch_size: int = 512, method_name: str | None = None,
                              other_training_datasets: T.Collection[str] | None,
                              lstm_checkpoint: WhichCheckpointArg = "best",
                              dirs=None) -> dict[str, Path]:
    """Writes `irap_evaluation` prediction files of the trained sequential enhancement of a base
    checkpoint, one per split, with the attributes of the configuration.

    Each attribute's LSTM is loaded from the checkpoint `lstm_checkpoint` of its experiment,
    which `train_seq_enh` with the same arguments trained, and predicts the segments of
    `make_seq_enh_prediction_data`. irap-eval expects predictions for every segment of the
    evaluation sets, whose context segments need no labels, so the outputs are extracted for
    `prediction_output_data`, which can keep the segments that lack a label of some attribute,
    unlike the training data of iRAP-BH.

    The header has the context window of `make_seq_enh_context_window`.

    Args:
        exp: The restored base experiment (`run.py test ... -r best`, or `-r` for the last
            checkpoint).
        configuration, output_data, output_cache_root: As for `train_seq_enh`, to find the LSTM
            experiments.
        feat_dtype: As for `train_seq_enh`, for the outputs of `prediction_output_data`.
        prediction_output_data: Data factory string of the datasets to extract outputs for and
            to predict, with the splits to predict, e.g. the base data with missing attributes
            allowed, restricted to 'val' and 'test' (see `make_output_datasets`).
        splits: The splits to write files for.
        output_dir: Defaults to `get_seq_enh_output_dir` of the base checkpoint.
        batch_size: Number of examples per LSTM forward pass.
        method_name: The method name of the files, e.g.
            `ViT-L-DINOv3-supBH-supVN-c0,-1,-4-SE(paper)`. None for the default of
            `prediction_files.make_seq_enh_model_info`, with the default method name of the base
            model (`prediction_files.make_model_info_from_experiment`) and the configuration ID
            with `get_lstm_checkpoint_suffix`.
        other_training_datasets: Those of the base model (see
            `prediction_files.make_model_info_from_experiment`), required. The LSTMs add none.
        lstm_checkpoint: The checkpoint of each LSTM (`get_lstm_resume`). It is in the
            configuration ID of the model details (`get_lstm_checkpoint_suffix`). With 'last',
            the LSTMs have no early-stopping split.

    Returns:
        Split -> the path of its prediction file.

    Raises:
        RuntimeError: If the output cache of `train_seq_enh` does not exist, or an LSTM does not
            output logits or predicts other segments than the others.
    """
    from vidlu.experiments.experiment import TrainingExperiment
    from vidlu.training import get_training_data

    from ..prediction_files import (get_predicted_dataset, make_model_info_from_experiment,
                                    make_prediction_file_spec, make_seq_enh_model_info,
                                    write_predictions)

    if dirs is None:
        import dirs  # scripts/dirs.py, importable when running through scripts/run.py

    metadata_dir, ordered_attrs, _, configured = _get_configured_attributes(exp, configuration)
    base_checkpoint_name = get_restored_checkpoint_name(exp.cpman)
    cache_root = get_output_cache_root(output_cache_root, dirs.cache)
    training_cache_dir = get_output_cache_dir(cache_root, exp.cpman.experiment_name,
                                              base_checkpoint_name, output_data)
    if not (training_cache_dir / OUTPUT_CACHE_PROVENANCE_FILE_NAME).exists():
        raise RuntimeError(f"The output cache {training_cache_dir} of the trained sequential"
                           f" enhancement does not exist. Run train_seq_enh with the same"
                           f" arguments first.")
    prediction_cache_dir = extract_seq_enh_outputs(
        exp, output_data=prediction_output_data, feat_dtype=feat_dtype,
        output_cache_root=cache_root, dirs=dirs)
    device = str(vmu.get_device(exp.trainer.model))

    split_to_segment_ids: dict[str, tuple[str, ...]] = {}
    split_to_outputs: dict[str, list[np.ndarray]] = {split: [] for split in splits}
    attribute_to_lstm_checkpoint = {}
    for attribute in configured:
        attribute_name = ordered_attrs[attribute]
        args = make_configured_lstm_experiment_args(
            configuration, attribute, attribute_name, output_dir=training_cache_dir,
            metadata_dir=metadata_dir, main_metrics_str=IRAP_MAIN_METRIC,
            resume=get_lstm_resume(lstm_checkpoint), tracker=None, device=device,
            seed=exp.training_args.seed)
        lstm_exp = TrainingExperiment.from_args(args, dirs=dirs)
        if lstm_exp.trainer.eval_step.output_kind != "logits":
            raise RuntimeError(f"The LSTM of {attribute_name!r} outputs"
                               f" {lstm_exp.trainer.eval_step.output_kind}, not logits.")
        attribute_to_lstm_checkpoint[attribute_name] = lstm_exp.cpman.loaded_checkpoint_name
        # The same for every attribute: the LSTM experiments differ only in the attribute and
        # the model.
        lstm_training_splits = tuple(get_training_data(lstm_exp.data))
        lstm_early_stopping_splits = ((lstm_exp.checkpoint_val_data_key,)
                                      if lstm_exp.checkpoint_resumption == "best" else ())
        split_to_dataset = make_seq_enh_prediction_data(
            output_dir=prediction_cache_dir, attribute=attribute, splits=splits,
            context_offsets=configuration.context_offsets, metadata_dir=metadata_dir,
            input_types=configuration.get_lstm_options(attribute_name).input_types,
            allow_missing_positions=configuration.allow_missing_positions)
        for split, dataset in split_to_dataset.items():
            segment_ids = tuple(dataset.info["segment_ids"])
            if split_to_segment_ids.setdefault(split, segment_ids) != segment_ids:
                raise RuntimeError(f"The LSTM of {attribute_name!r} predicts other segments of"
                                   f" the split {split!r} than the LSTMs before it.")
            split_to_outputs[split].append(
                predict_seq_enh_logits(lstm_exp.trainer, dataset, batch_size=batch_size))
        print(f"Predicted {attribute_name!r} ({attribute_to_lstm_checkpoint[attribute_name]}).")

    configuration_id = (get_seq_enh_configuration_id(configuration, output_data)
                        + get_lstm_checkpoint_suffix(lstm_checkpoint))
    model_info = make_seq_enh_model_info(
        make_model_info_from_experiment(
            exp, get_predicted_dataset(exp.data[split] for split in splits),
            other_training_datasets=other_training_datasets),
        configuration_id, method_name=method_name,
        lstm_training_splits=lstm_training_splits,
        lstm_early_stopping_splits=lstm_early_stopping_splits,
        seq_enh_details=to_json_value(dict(
            configuration=dc.asdict(configuration), output_data=output_data,
            prediction_output_data=prediction_output_data,
            training_output_dir=str(training_cache_dir),
            prediction_output_dir=str(prediction_cache_dir),
            attribute_to_lstm_checkpoint=attribute_to_lstm_checkpoint)))
    if output_dir is None:
        output_dir = get_seq_enh_output_dir(exp.cpman.experiment_dir, base_checkpoint_name)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    split_to_path = {}
    for split in splits:
        dataset_info = exp.data[split].info
        spec = make_prediction_file_spec(
            dataset_info, model_info,
            context_window=make_seq_enh_context_window(
                dataset_info["context_window"],
                make_smoothing_window(
                    configuration.context_offsets,
                    allow_missing_positions=configuration.allow_missing_positions)))
        split_to_path[split] = write_predictions(
            output_dir, spec, split_to_segment_ids[split], split_to_outputs[split], "logits",
            attributes=[ordered_attrs[a] for a in configured])
        print(f"Wrote the predictions of {len(split_to_segment_ids[split])} segments of"
              f" {split!r} to {split_to_path[split]}.")
    return split_to_path
