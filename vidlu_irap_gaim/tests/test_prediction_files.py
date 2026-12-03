"""Tests of `prediction_files.make_model_info_from_experiment` with a stub experiment, and of
`make_prediction_file_spec` with a stub dataset `info`, so that they run without IRAP_HOME."""

import json
from types import SimpleNamespace

import irap_evaluation as ie
import pytest
from irap_data import ContextWindow

from vidlu.experiments import get_method_string
from vidlu_irap_gaim.prediction_files import (make_model_info_from_experiment,
                                              make_prediction_file_spec)


def _split(split):
    return SimpleNamespace(info={"dataset_name": "iRAP-BH", "split": split})


def _make_training_args(seed=None):
    return SimpleNamespace(data="make_data()", input_adapter="id", model="Model",
                           trainer="trainer", params=None, experiment_suffix="a", seed=seed)


def _make_experiment(checkpoint_resumption, checkpoint_val_data_key="val", training_seed=None,
                     **data):
    data = data or dict(train=_split("train"), val=_split("val"), test=_split("test"))
    return SimpleNamespace(data=data, checkpoint_resumption=checkpoint_resumption,
                           checkpoint_val_data_key=checkpoint_val_data_key,
                           training_args=_make_training_args(training_seed),
                           cpman=SimpleNamespace(experiment_dir="experiment"))


def test_the_ranking_split_of_the_best_checkpoint_is_an_early_stopping_split():
    model_info = make_model_info_from_experiment(_make_experiment("best"), "m")
    assert model_info.training_splits == ("train",)
    assert model_info.early_stopping_splits == ("val",)


def test_the_last_checkpoint_has_no_early_stopping_split():
    model_info = make_model_info_from_experiment(_make_experiment("last"), "m")
    assert model_info.training_splits == ("train",)
    assert model_info.early_stopping_splits == ()


def test_a_ranking_split_that_is_also_trained_on_is_only_a_training_split():
    experiment = _make_experiment("best", train=_split("val"), val=_split("val"))
    model_info = make_model_info_from_experiment(experiment, "m")
    assert model_info.training_splits == ("val",)
    assert model_info.early_stopping_splits == ()


def test_the_best_checkpoint_needs_a_ranking_entry():
    with pytest.raises(ValueError):
        make_model_info_from_experiment(_make_experiment("best", checkpoint_val_data_key=None),
                                        "m")


@pytest.mark.parametrize("checkpoint_resumption,suffix",
                         [("best", "_best"), ("last", ""), (None, "_init")])
def test_the_default_method_name_names_the_checkpoint(checkpoint_resumption, suffix):
    model_info = make_model_info_from_experiment(_make_experiment(checkpoint_resumption))
    assert model_info.method_name == get_method_string(_make_training_args()) + suffix


def test_the_details_hold_the_training_configuration():
    details = make_model_info_from_experiment(_make_experiment("last"), "m").details
    assert details["training_config"] == dict(data="make_data()", input_adapter="id",
                                              model="Model", trainer="trainer", params="",
                                              experiment_suffix="a")


def test_the_seed_defaults_to_the_training_seed():
    experiment = _make_experiment("last", training_seed=3)
    assert make_model_info_from_experiment(experiment, "m").seed == 3
    assert make_model_info_from_experiment(experiment, "m", seed=4).seed == 4


def test_the_initial_parameters_have_no_training_seed():
    experiment = _make_experiment(None, training_seed=3)
    assert make_model_info_from_experiment(experiment, "m").seed is None


def _make_dataset_info(metadata_dir, context_window):
    attribute_metadata = {"attribute_to_idx": {"A": 0},
                          "attribute_value_to_irap_number": {"A": {"a": 1, "b": 2}}}
    (metadata_dir / "attribute_metadata.json").write_text(json.dumps(attribute_metadata),
                                                          encoding="utf-8")
    return dict(dataset_name="iRAP-Vietnam-2026-11-26", split="val", context_window=context_window,
                metadata_dir=str(metadata_dir))


_MODEL_INFO = ie.ModelInfo("m", training_splits=("train",), early_stopping_splits=("val",))


def test_the_header_has_the_required_offsets_of_the_window_of_the_dataset(tmp_path):
    info = _make_dataset_info(tmp_path, ContextWindow.required((0, -1, -4)))
    header = make_prediction_file_spec(info, _MODEL_INFO).header
    assert header.context_offsets == (0, -1, -4)
    assert header.in_split_offsets == ()
    assert "optional_context_offsets" not in header.model.details


def test_a_model_that_accepts_missing_context_needs_only_the_frame_of_the_segment(tmp_path):
    info = _make_dataset_info(tmp_path, ContextWindow.optional_except_zero((0, -1, -4)))
    header = make_prediction_file_spec(info, _MODEL_INFO).header
    assert header.context_offsets == (0,)
    assert header.in_split_offsets == ()
    assert header.model.details["optional_context_offsets"] == [-1, -4]


def test_a_given_window_replaces_that_of_the_dataset(tmp_path):
    info = _make_dataset_info(tmp_path, ContextWindow.required((0,)))
    window = ContextWindow((1, 0, -1, -2), required_range=range(-1, 2),
                           in_split_range=range(0, 2))
    header = make_prediction_file_spec(info, _MODEL_INFO, context_window=window).header
    # The required offsets are in the order of the window, the in-split offsets ascending.
    assert header.context_offsets == (1, 0, -1)
    assert header.in_split_offsets == (0, 1)
    assert header.model.details["optional_context_offsets"] == [-2]
