"""Tests of `prediction_files.make_model_info_from_experiment` with a stub experiment, and of
`make_prediction_file_spec` with a stub dataset `info`, so that they run without IRAP_HOME."""

import json
from types import SimpleNamespace

import irap_evaluation as ie
import numpy as np
import pytest
from irap_data import ContextWindow

from vidlu.experiments.experiment import get_method_string
from vidlu_irap_gaim.prediction_files import (make_model_info_from_experiment,
                                              make_prediction_file_spec, make_seq_enh_model_info,
                                              write_predictions)


BH = "iRAP-BH"
OLD_VIETNAM, VIETNAM = "iRAP-Vietnam-2026-10-09", "iRAP-Vietnam-2026-11-26"


def _split(split, dataset_name=BH):
    return SimpleNamespace(info={"dataset_name": dataset_name, "split": split})


def _make_training_args(seed=0, params=None, pre=""):
    return SimpleNamespace(data="make_data()", input_adapter="id", model="Model",
                           trainer="trainer", params=params, experiment_suffix="a", seed=seed,
                           pre=pre)


def _make_experiment(checkpoint_resumption, checkpoint_val_data_key="val", training_seed=0,
                     params=None, pre="", checkpoint_pre=None, **data):
    data = data or dict(train=_split("train"), val=_split("val"), test=_split("test"))
    return SimpleNamespace(data=data, checkpoint_resumption=checkpoint_resumption,
                           checkpoint_val_data_key=checkpoint_val_data_key,
                           training_args=_make_training_args(training_seed, params, pre),
                           cpman=SimpleNamespace(
                               experiment_dir="experiment",
                               loaded_checkpoint_name=None if checkpoint_resumption is None
                               else "2_2_0.611"),
                           checkpoint_pre=checkpoint_pre)


def _make_model_info(experiment, predicted_dataset, *args, other_training_datasets=(),
                     **kwargs):
    return make_model_info_from_experiment(experiment, predicted_dataset, *args,
                                           other_training_datasets=other_training_datasets,
                                           **kwargs)


def test_the_ranking_split_of_the_best_checkpoint_is_an_early_stopping_split():
    model_info = _make_model_info(_make_experiment("best"), BH, "m")
    assert model_info.training_splits == ("train",)
    assert model_info.early_stopping_splits == ("val",)


def test_the_last_checkpoint_has_no_early_stopping_split():
    model_info = _make_model_info(_make_experiment("last"), BH, "m")
    assert model_info.training_splits == ("train",)
    assert model_info.early_stopping_splits == ()


def test_a_ranking_split_that_is_also_trained_on_is_only_a_training_split():
    experiment = _make_experiment("best", train=_split("val"), val=_split("val"))
    model_info = _make_model_info(experiment, BH, "m")
    assert model_info.training_splits == ("val",)
    assert model_info.early_stopping_splits == ()


def test_the_best_checkpoint_needs_a_ranking_entry():
    with pytest.raises(ValueError):
        _make_model_info(_make_experiment("best", checkpoint_val_data_key=None),
                                        BH, "m")


def test_the_splits_of_another_dataset_are_not_training_splits():
    experiment = _make_experiment("best", train=_split("train"), val=_split("val"),
                                  test=_split("test", VIETNAM))
    model_info = _make_model_info(experiment, VIETNAM, "m",
                                                 other_training_datasets=["LVD-1689M", BH])
    assert (model_info.training_splits, model_info.early_stopping_splits) == ((), ())
    assert model_info.other_training_datasets == ("LVD-1689M", BH)
    # The given datasets must include those that the checkpoint was trained on.
    with pytest.raises(ValueError, match=r"lack \['iRAP-BH'\]"):
        _make_model_info(experiment, VIETNAM, "m",
                                        other_training_datasets=["LVD-1689M"])


def test_the_splits_of_another_build_are_training_splits():
    experiment = _make_experiment("best", train=_split("train", OLD_VIETNAM),
                                  val=_split("val", OLD_VIETNAM), test=_split("test", VIETNAM))
    model_info = _make_model_info(experiment, VIETNAM, "m",
                                                 other_training_datasets=[OLD_VIETNAM])
    assert (model_info.training_splits, model_info.early_stopping_splits) == (("train",),
                                                                               ("val",))
    assert model_info.other_training_datasets == (OLD_VIETNAM,)


def test_loaded_parameters_without_a_checkpoint_have_unknown_training_splits():
    experiment = _make_experiment(None, params="id:p.pth")
    assert _make_model_info(experiment, BH, "m").training_splits is None
    assert _make_model_info(_make_experiment(None), BH, "m").training_splits == ()


@pytest.mark.parametrize("checkpoint_resumption,suffix",
                         [("best", "_best"), ("last", ""), (None, "_init")])
def test_the_default_method_name_names_the_checkpoint(checkpoint_resumption, suffix):
    model_info = _make_model_info(_make_experiment(checkpoint_resumption), BH)
    assert model_info.method_name == get_method_string(_make_training_args()) + suffix


def test_the_details_hold_the_training_configuration():
    details = _make_model_info(_make_experiment("last"), BH, "m").details
    assert details["training_config"] == dict(data="make_data()", input_adapter="id",
                                              model="Model", trainer="trainer", params="",
                                              experiment_suffix="a")


def test_the_details_hold_the_pre_of_the_model_and_of_the_checkpoint_training_run():
    experiment = _make_experiment("last", pre="f = g", checkpoint_pre="")
    details = _make_model_info(experiment, BH, "m").details
    assert (details["pre"], details["checkpoint_pre"]) == ("f = g", "")


def test_the_initial_parameters_have_no_checkpoint_pre():
    details = _make_model_info(_make_experiment(None, pre="f = g"), BH, "m").details
    assert details["pre"] == "f = g" and "checkpoint_pre" not in details


def test_the_details_hold_the_name_of_the_loaded_checkpoint():
    assert _make_model_info(_make_experiment("best"), BH, "m").details["checkpoint_name"] \
        == "2_2_0.611"
    assert "checkpoint_name" not in _make_model_info(_make_experiment(None), BH, "m").details


def test_the_other_training_datasets_must_be_given():
    with pytest.raises(TypeError, match="other_training_datasets"):
        make_model_info_from_experiment(_make_experiment("best"), BH, "m")


def test_the_seed_defaults_to_the_training_seed():
    experiment = _make_experiment("last", training_seed=3)
    assert _make_model_info(experiment, BH, "m").seed == 3
    assert _make_model_info(experiment, BH, "m", seed=4).seed == 4


def test_the_initial_parameters_have_no_training_seed():
    experiment = _make_experiment(None, training_seed=3)
    assert _make_model_info(experiment, BH, "m").seed is None


def test_sequential_enhancement_is_named_by_the_base_method_or_the_given_name():
    base_model_info = ie.ModelInfo("base", training_splits=("train",), early_stopping_splits=(),
                                   seed=2, other_training_datasets=("LVD-1689M",),
                                   details={"checkpoint": "c"})

    def make_model_info(**kwargs):
        return make_seq_enh_model_info(
            base_model_info, "kacan_paper_0123abcd_last", lstm_training_splits=("train",),
            lstm_early_stopping_splits=("val",), seq_enh_details={"output_data": None},
            **kwargs)

    default = make_model_info()
    assert default.method_name == "base+kacan_paper_0123abcd_last"
    named = make_model_info(method_name="ViT-L-DINOv3-supBH-c0,-1,-4-SE(paper)")
    assert named.method_name == "ViT-L-DINOv3-supBH-c0,-1,-4-SE(paper)"
    for model_info in (default, named):
        assert model_info.details == {"checkpoint": "c", "seq_enh": {
            "configuration_id": "kacan_paper_0123abcd_last", "output_data": None}}
        assert (model_info.training_splits, model_info.early_stopping_splits) == (
            ("train",), ("val",))
        assert (model_info.seed, model_info.other_training_datasets) == (2, ("LVD-1689M",))


def _make_dataset_info(metadata_dir, context_window):
    attribute_metadata = {"attribute_to_idx": {"A": 0},
                          "attribute_value_to_irap_number": {"A": {"a": 1, "b": 2}}}
    (metadata_dir / "attribute_metadata.json").write_text(json.dumps(attribute_metadata),
                                                          encoding="utf-8")
    return dict(dataset_name="iRAP-Vietnam-2026-11-26", split="val", context_window=context_window,
                metadata_dir=str(metadata_dir), attr_to_value_to_class_idx={"A": {"a": 0, "b": 1}})


_MODEL_INFO = ie.ModelInfo("m", training_splits=("train",), early_stopping_splits=("val",),
                           other_training_datasets=())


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


def test_the_predictions_are_of_the_attributes_of_the_dataset_not_of_the_metadata(tmp_path):
    # The original iRAP-BH build and iRAP-Vietnam list more attributes in their metadata than
    # their datasets and the heads of the models trained on them have.
    info = _make_dataset_info(tmp_path, ContextWindow.required((0,)))
    attribute_metadata = {"attribute_to_idx": {"Speed limit": 0, "A": 1},
                          "attribute_value_to_irap_number": {"Speed limit": {"x": 1, "y": 2},
                                                             "A": {"a": 1, "b": 2}}}
    (tmp_path / "attribute_metadata.json").write_text(json.dumps(attribute_metadata),
                                                      encoding="utf-8")
    spec = make_prediction_file_spec(info, _MODEL_INFO)
    assert spec.vocabulary.attribute_names == ("A",)
    path = write_predictions(tmp_path / "out", spec, ["s1", "s2"],
                             [np.array([[2.0, 0.0], [0.0, 2.0]])], "logits")
    assert ie.read_predictions(path).attributes == ("A",)


def test_the_versions_of_the_datasets_of_the_file_are_recorded(tmp_path):
    vietnam_info = _make_dataset_info(tmp_path, ContextWindow.required((0,)))
    bh_info = dict(vietnam_info, dataset_name=BH)
    pretrained_on_bh = ie.ModelInfo("m", training_splits=("train",), early_stopping_splits=(),
                                    other_training_datasets=("LVD-1689M", BH))

    def get_details(info, model_info):
        return make_prediction_file_spec(info, model_info).header.model.details

    # As the predicted dataset and as an other training dataset.
    assert get_details(bh_info, _MODEL_INFO)["dataset_versions"] == {BH: "FPZ"}
    assert get_details(vietnam_info, pretrained_on_bh)["dataset_versions"] == {BH: "FPZ"}
    # No dataset with versions is involved.
    assert "dataset_versions" not in get_details(vietnam_info, _MODEL_INFO)


def test_a_given_window_replaces_that_of_the_dataset(tmp_path):
    info = _make_dataset_info(tmp_path, ContextWindow.required((0,)))
    window = ContextWindow((1, 0, -1, -2), required_range=range(-1, 2),
                           in_split_range=range(0, 2))
    header = make_prediction_file_spec(info, _MODEL_INFO, context_window=window).header
    # The required offsets are in the order of the window, the in-split offsets ascending.
    assert header.context_offsets == (1, 0, -1)
    assert header.in_split_offsets == (0, 1)
    assert header.model.details["optional_context_offsets"] == [-2]
