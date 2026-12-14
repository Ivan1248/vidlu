"""Writing `irap_evaluation` prediction files, which `irap-eval` scores, ensembles and exports
without rerunning the model.
"""

import dataclasses as dc
import subprocess
import typing as T
from pathlib import Path

import numpy as np

import irap_evaluation as ie
from irap_data import (BH_DATASET_NAME, VIETNAM_DATASET_NAMES, ClassVocabulary, ContextWindow,
                       load_class_vocabulary)
from vidlu.experiments.experiment import TrainingExperiment, get_method_args, get_method_string
from vidlu.metrics import OutputKind
from vidlu.training import get_training_data

from vidlu_irap_gaim.vlm.predictions import attribute_predictions_to_class_indices
from vidlu_irap_gaim.vlm.response_parser import AttributePrediction


def _get_code_commit() -> str | None:
    """The commit of the vidlu checkout, with `-dirty` if it has uncommitted changes."""
    try:
        completed = subprocess.run(["git", "describe", "--always", "--dirty"],
                                   cwd=Path(__file__).resolve().parent, capture_output=True,
                                   text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


_OUTPUT_KIND_TO_PREDICTIONS_FACTORY = {"logits": ie.Predictions.from_logits,
                             "probs": ie.Predictions.from_probabilities}


def check_output_kind_storable(output_kind: OutputKind) -> None:
    if output_kind not in _OUTPUT_KIND_TO_PREDICTIONS_FACTORY:
        raise ValueError(f"Prediction files need logits or probabilities, not {output_kind!r}"
                         f" outputs. Write parsed VLM responses with write_parsed_predictions.")


@dc.dataclass(frozen=True)
class PredictionFileSpec:
    """What a prediction file of a dataset split holds besides the predictions."""

    header: ie.PredictionHeader
    vocabulary: ClassVocabulary  # the attributes of the dataset, in its order


def is_irap_dataset(dataset_info: T.Mapping[str, T.Any]) -> bool:
    """Whether the dataset is a split of a known iRAP release, which prediction files need."""
    return dataset_info.get("dataset_name") is not None


#: The versions of the datasets that `irap_data` names alike, by dataset name, that the files
#: describe. iRAP-BH: the FPZ version, the only one in use. The files of models of its original
#: version, that of Kačan et al., have "FER".
DATASET_VERSIONS = {BH_DATASET_NAME: "FPZ"}


def make_prediction_file_spec(dataset_info: T.Mapping[str, T.Any],
                              model_info: ie.ModelInfo, *,
                              context_window: ContextWindow | None = None
                              ) -> PredictionFileSpec:
    """Builds the spec of a prediction file for a dataset split.

    The header has the required offsets of the context window as its context offsets, in the
    order of the window, and the in-split offsets in ascending order. The optional offsets, for
    which `irap_evaluation.PredictionHeader` has no field, are added to the model details under
    'optional_context_offsets' if there are any.

    The vocabulary has the attributes of the dataset (`attr_to_value_to_class_idx`), the heads
    of a model trained on it, which may be fewer than those of its `attribute_metadata.json`.

    The versions (`DATASET_VERSIONS`) of the predicted dataset and the model's other training
    datasets are added to the model details under 'dataset_versions' if there are any.

    Args:
        dataset_info: The `info` of an `irap_data.IRAPDataset` split of a known release.
        model_info: The model that makes the predictions. The code commit is added to its
            details under 'commit'.
        context_window: The context window of the model. None for that of the dataset
            (`dataset_info["context_window"]`), for a model whose inputs are only the frames of
            the examples.

    Raises:
        ValueError: If the dataset is not a split of a known iRAP release.
    """
    if not is_irap_dataset(dataset_info):
        raise ValueError("Prediction files need a split of a known iRAP release, built by"
                         " irap_data.make_bh_data or make_vietnam_data.")
    if context_window is None:
        context_window = dataset_info["context_window"]
    details = {"commit": _get_code_commit(), **(model_info.details or {})}
    dataset_names = {dataset_info["dataset_name"], *(model_info.other_training_datasets or ())}
    if versions := {name: version for name, version in DATASET_VERSIONS.items()
                    if name in dataset_names}:
        details["dataset_versions"] = versions
    if context_window.has_optional_offsets:
        details["optional_context_offsets"] = list(context_window.optional_offsets)
    header = ie.PredictionHeader(
        dataset=dataset_info["dataset_name"], split=dataset_info["split"],
        model=dc.replace(model_info, details=details),
        context_offsets=context_window.required_offsets,
        in_split_offsets=tuple(sorted(context_window.in_split_offsets)))
    vocabulary = load_class_vocabulary(dataset_info["metadata_dir"]).restrict_to_attributes(
        dataset_info["attr_to_value_to_class_idx"])
    return PredictionFileSpec(header, vocabulary)


#: (dataset name, split name): a split of a known iRAP release.
DatasetSplit = tuple[str, str]


def _get_source_datasets(dataset) -> list:
    """Return the datasets without parent datasets that `dataset` is derived from, or `dataset`
    itself. A dataset's parents are its `datasets`, e.g. of a join, or its `data` if that is a
    dataset, e.g. of a subset. The `info` of a derived dataset is not used, since a join keeps
    only the `info` of its first dataset."""
    if (parents := getattr(dataset, "datasets", None)) is not None:
        return [source for parent in parents for source in _get_source_datasets(parent)]
    data = getattr(dataset, "data", None)
    if hasattr(data, "info") or hasattr(data, "datasets"):
        return _get_source_datasets(data)
    return [dataset]


def _get_dataset_splits(data_key: str, dataset) -> tuple[DatasetSplit, ...]:
    """Return the splits of known iRAP releases that the examples of the experiment data entry
    `data_key` may come from, in order of appearance.

    The splits are taken from the `info` of the source datasets of `dataset` (see
    `_get_source_datasets`). A subset of a join is taken to come from all joined splits.

    Raises:
        ValueError: If `dataset` is derived from a dataset that is not a split of a known iRAP
            release, e.g. a `ZipDataset`.
    """
    dataset_splits = []
    for source in _get_source_datasets(dataset):
        info = getattr(source, "info", None)
        if info is None or not is_irap_dataset(info):
            raise ValueError(f"The data entry {data_key!r} is derived from a"
                             f" {type(source).__name__} that is not a split of a known iRAP"
                             f" release, so the prediction file cannot name its split.")
        dataset_splits.append((info["dataset_name"], info["split"]))
    return tuple(dict.fromkeys(dataset_splits))


def get_predicted_dataset(datasets: T.Iterable) -> str:
    """Return the iRAP dataset of the data entries whose predictions a model writes.

    Raises:
        ValueError: If they are not of one known iRAP dataset.
    """
    names = {ds.info.get("dataset_name") for ds in datasets}
    if len(names) != 1 or None in names:
        raise ValueError(f"The predicted data entries must be of one known iRAP dataset, not of"
                         f" {sorted(map(str, names))}.")
    return names.pop()


def is_build_of(dataset_name: str, predicted_dataset: str) -> bool:
    """Whether `dataset_name` is `predicted_dataset` or another build of it, e.g. of iRAP-Vietnam,
    whose splits count as the splits of the same names."""
    return dataset_name == predicted_dataset or (
        {dataset_name, predicted_dataset} <= set(VIETNAM_DATASET_NAMES))


def make_model_info_from_experiment(
        experiment: TrainingExperiment, predicted_dataset: str, method_name: str | None = None,
        seed: int | None = None, *,
        other_training_datasets: T.Collection[str] | None) -> ie.ModelInfo:
    """Make the `irap_evaluation.ModelInfo` of the experiment's model as constructed, e.g. as
    loaded by `run.py test`. Its details hold:
    - under 'checkpoint', the experiment directory,
    - under 'checkpoint_name', if a checkpoint was loaded, its name, e.g. '2_2_0.611', whose
      leading number is the index of its epoch,
    - under 'training_config', the method arguments (see `get_method_args`) with the experiment
      suffix,
    - under 'pre', the `pre` argument that the model was constructed with,
    - under 'checkpoint_pre', if a checkpoint was loaded, the `pre` argument of its training run
      (`TrainingExperiment.checkpoint_pre`), which can differ from 'pre'.

    The training and early stopping splits are those of `predicted_dataset` or another build of
    it (`is_build_of`) that the loaded checkpoint was trained or selected on. A split that it was
    both trained and selected on is a training split. Without a checkpoint, no split was used,
    or, with `--params`, the training splits are unknown.

    Args:
        predicted_dataset: The iRAP dataset that the model predicts, e.g. `"iRAP-BH"`.
        method_name: Defaults to the method string of the experiment (see
            `get_method_string`) followed by `get_checkpoint_name_suffix`, so
            that the initial parameters and the best and the last checkpoint of a run are
            different methods with differently named prediction files.
        seed: Defaults to the training seed (`run.py -s`) if a checkpoint was loaded, else None.
        other_training_datasets: The other datasets that the model or its initial parameters
            were trained on, e.g. `("LVD-1689M", "iRAP-BH")`, None if unknown. Required, since
            the experiment does not know those of its initial parameters, e.g. of pretrained
            weights, so that no caller drops them by omission.

    Raises:
        ValueError: If `other_training_datasets` lacks a dataset other than `predicted_dataset`
            that the checkpoint was trained or selected on.
    """
    training_args = experiment.training_args
    if seed is None and experiment.checkpoint_resumption is not None:
        seed = training_args.seed
    training, early_stopping = _get_experiment_dataset_splits(experiment)
    if other_training_datasets is not None and (missing := sorted(
            {d for d, _ in training + early_stopping} - {predicted_dataset}
            - set(other_training_datasets))):
        raise ValueError(f"The other training datasets {sorted(other_training_datasets)} lack"
                         f" {missing}, which the checkpoint was trained or selected on.")
    if experiment.checkpoint_resumption is None and training_args.params is not None:
        training_splits = None  # The parameters may have been fitted on any split.
    else:
        training_splits = tuple(dict.fromkeys(
            split for d, split in training if is_build_of(d, predicted_dataset)))
    early_stopping_splits = tuple(dict.fromkeys(
        split for d, split in early_stopping
        if is_build_of(d, predicted_dataset) and split not in (training_splits or ())))
    training_config = dict(get_method_args(training_args),
                           experiment_suffix=training_args.experiment_suffix)
    details = {"checkpoint": str(experiment.cpman.experiment_dir),
               "training_config": training_config, "pre": training_args.pre}
    if experiment.checkpoint_resumption is not None:
        details["checkpoint_name"] = experiment.cpman.loaded_checkpoint_name
        details["checkpoint_pre"] = experiment.checkpoint_pre
    return ie.ModelInfo(
        method_name=method_name or _get_default_method_name(experiment),
        training_splits=training_splits, early_stopping_splits=early_stopping_splits, seed=seed,
        other_training_datasets=other_training_datasets, details=details)


def make_seq_enh_model_info(base_model_info: ie.ModelInfo, configuration_id: str, *,
                            method_name: str | None = None,
                            lstm_training_splits: T.Sequence[str],
                            lstm_early_stopping_splits: T.Sequence[str],
                            seq_enh_details: T.Mapping[str, T.Any]) -> ie.ModelInfo:
    """Makes the `irap_evaluation.ModelInfo` of sequential enhancement on a base model, with the
    seed of the base model, and the splits of both stages combined by
    `irap_evaluation.make_composite_model_info`.

    Args:
        base_model_info: See `make_model_info_from_experiment`. Its other training datasets are
            kept, since the LSTMs are trained only on the predicted dataset.
        configuration_id: Identifies the sequential enhancement configuration, e.g.
            `kacan_paper_<hash>`. It is added to the details under 'seq_enh', so that a method
            name without it still identifies the LSTMs.
        method_name: The method name of the model, e.g.
            `ViT-L-DINOv3-supBH-supVN-c0,-1,-4-SE(paper)`. None for
            `<base method>+<configuration_id>`.
        lstm_training_splits, lstm_early_stopping_splits: The splits that the LSTMs were
            trained and selected on.
        seq_enh_details: Added to the details under 'seq_enh'.
    """
    lstm_model_info = ie.ModelInfo(configuration_id, training_splits=lstm_training_splits,
                                   early_stopping_splits=lstm_early_stopping_splits,
                                   other_training_datasets=())
    return ie.make_composite_model_info(
        [base_model_info, lstm_model_info],
        method_name=method_name or f"{base_model_info.method_name}+{configuration_id}",
        seed=base_model_info.seed,
        details={**(base_model_info.details or {}),
                 "seq_enh": {"configuration_id": configuration_id, **seq_enh_details}})


def get_checkpoint_name_suffix(checkpoint_resumption: T.Literal["best", "last"] | None) -> str:
    """Returns '_best' for the best checkpoint, '' for the last, and '_init' if no checkpoint
    was loaded."""
    return {"best": "_best", "last": "", None: "_init"}[checkpoint_resumption]


def _get_default_method_name(experiment: TrainingExperiment) -> str:
    """See `make_model_info_from_experiment`."""
    return (get_method_string(experiment.training_args)
            + get_checkpoint_name_suffix(experiment.checkpoint_resumption))


def _get_experiment_dataset_splits(
    experiment: TrainingExperiment,
) -> tuple[tuple[DatasetSplit, ...], tuple[DatasetSplit, ...]]:
    """Return the dataset splits that the loaded checkpoint of the experiment was trained on and
    selected on, none if no checkpoint is loaded."""
    if experiment.checkpoint_resumption is None:
        return (), ()
    data = experiment.data
    training = tuple(dict.fromkeys(  # e.g. a labeled subset and the rest of "train"
        dataset_split for key, ds in get_training_data(data).items()
        for dataset_split in _get_dataset_splits(key, ds)))
    if experiment.checkpoint_resumption == "last":
        return training, ()
    if (key := experiment.checkpoint_val_data_key) is None:
        raise ValueError("The best checkpoint was loaded, but no data entry ranks checkpoints.")
    return training, _get_dataset_splits(key, data[key])


def _write_predictions_to_dir(output_dir: str | Path, predictions: ie.Predictions,
                              header: ie.PredictionHeader) -> Path:
    """Writes `predictions` to a file in `output_dir` named by
    `irap_evaluation.make_prediction_file_name`."""
    path = Path(output_dir) / ie.make_prediction_file_name(header.model.method_name,
                                                            header.model.seed, header.split)
    ie.write_predictions(path, predictions)
    return path


def write_predictions(
    output_dir: str | Path,
    spec: PredictionFileSpec,
    segment_ids: T.Sequence[str],
    outputs: T.Sequence[np.ndarray],
    output_kind: OutputKind,
    attributes: T.Sequence[str] | None = None,
) -> Path:
    """Writes model outputs to a prediction file in `output_dir` named by
    `irap_evaluation.make_prediction_file_name`.

    Args:
        outputs: Per-attribute (N, K_i) logits or probabilities, for `attributes`.
        attributes: The predicted attributes, in the order of `outputs`. None for all
            attributes of the dataset in its order.
    """
    check_output_kind_storable(output_kind)
    vocabulary = (spec.vocabulary if attributes is None
                  else spec.vocabulary.restrict_to_attributes(attributes))
    codes = vocabulary.attribute_to_irap_codes
    make_predictions = _OUTPUT_KIND_TO_PREDICTIONS_FACTORY[output_kind]
    return _write_predictions_to_dir(
        output_dir, make_predictions(spec.header, codes, segment_ids,
                                 dict(zip(codes, outputs, strict=True))), spec.header)


def write_parsed_predictions(
    output_dir: str | Path,
    spec: PredictionFileSpec,
    segment_to_predictions: T.Mapping[str, T.Mapping[str, AttributePrediction]],
    attributes: T.Sequence[str],
) -> Path:
    """Writes parsed responses of `attributes` as hard predictions, an unusable one as invalid,
    to a prediction file in `output_dir` named by `irap_evaluation.make_prediction_file_name`.

    Args:
        segment_to_predictions: Segment ID -> attribute -> parsed prediction, empty for a
            segment without a response.
    """
    codes = spec.vocabulary.restrict_to_attributes(attributes).attribute_to_irap_codes
    class_indices = attribute_predictions_to_class_indices(
        list(segment_to_predictions.values()), {a: len(c) for a, c in codes.items()})
    return _write_predictions_to_dir(
        output_dir, ie.Predictions.from_class_indices(
            spec.header, codes, list(segment_to_predictions), class_indices), spec.header)
