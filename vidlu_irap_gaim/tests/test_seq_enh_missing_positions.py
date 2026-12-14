"""Tests of missing positions in the windows of sequential enhancement (`seq.missing_positions`):
in the datasets, in `GeneralLSTMModel`, in the configurations, and in the pipeline."""

import dataclasses as dc
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from irap_data import ContextWindow

from test_seq_enh_pipeline import (CANONICAL_TEST_ATTRS, TEST_CONTEXT_OFFSETS, _lstm_args_for,
                                   _make_seq_enh_data, _make_stub_base_experiment,
                                   _make_stub_dirs, _make_test_configuration,
                                   _write_synthetic_seq_enh_inputs)
from vidlu_irap_gaim.seq.configurations import KACAN_PAPER_SEQ_ENH, with_missing_positions
from vidlu_irap_gaim.seq.feats import get_segment_output_dirs
from vidlu_irap_gaim.seq.models import GeneralLSTMModel, IdentityEncoder, LabelEmbeddingEncoder
from vidlu_irap_gaim.seq.pipeline import (_train_lstm_experiment,
                                          check_output_datasets_cover_split_groups,
                                          get_seq_enh_configuration_id, train_seq_enh,
                                          write_seq_enh_predictions)


def _remove_outputs(inputs, segment_ids):
    for directory in get_segment_output_dirs(inputs.output_dir).directories:
        for sid in segment_ids:
            (directory / f"{sid}.npy").unlink()


def _split_val_into_labeled_and_unlabeled(inputs):
    """Makes the even val segments unlabeled frames, as in iRAP-Vietnam, in `unlabeled_val`."""
    ids = inputs.segment_ids
    split_to_segment_ids = dict(train=ids[:40], val=ids[41:50:2], unlabeled_val=ids[40:50:2],
                                test=ids[50:])
    (inputs.metadata_dir / "splits.json").write_text(json.dumps(split_to_segment_ids))


# Datasets #########################################################################################


def test_with_missing_positions_every_segment_with_outputs_is_an_example(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    assert not _make_seq_enh_data(inputs)["val"].info["allow_missing_positions"]
    datasets = _make_seq_enh_data(inputs, input_types=("feats", "labels"),
                                  allow_missing_positions=True)
    assert datasets["train"].segment_ids == inputs.segment_ids[:40]
    assert datasets["val"].segment_ids == inputs.segment_ids[40:50]
    assert datasets["val"].info["allow_missing_positions"]

    # s000 starts the road, and the neighbours of s040, the first val segment, are in train. Their
    # positions at -4 and -1 are missing in every input type.
    for dataset in (datasets["train"], datasets["val"]):
        for sequence in dataset[0]["data"].values():
            assert sequence[:2].isnan().all() and sequence[2].isfinite().all()
    # s041: -4 is s037, in train, and -1 is s040, in val.
    assert datasets["val"].example_context_ids[1] == (None, "s040", "s041")
    for sequence in datasets["val"][1]["data"].values():
        assert sequence[0].isnan().all() and sequence[1:].isfinite().all()


def test_a_segment_without_outputs_is_a_missing_position_of_its_neighbours(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    _remove_outputs(inputs, ["s020"])
    # Without missing positions, the whole span -4..0 of the window must have outputs.
    required = _make_seq_enh_data(inputs)["train"]
    assert not {f"s0{i}" for i in range(20, 25)} & set(required.segment_ids)

    dataset = _make_seq_enh_data(inputs, allow_missing_positions=True)["train"]
    assert "s020" not in dataset.segment_ids
    sid_to_context_ids = dict(zip(dataset.segment_ids, dataset.example_context_ids))
    assert sid_to_context_ids["s021"] == ("s017", None, "s021")
    assert sid_to_context_ids["s022"] == ("s018", "s021", "s022")
    assert dataset[dataset.segment_ids.index("s021")]["data"][1].isnan().all()


@pytest.mark.parametrize("allow_missing_positions", [False, True])
def test_the_unlabeled_split_of_the_split_group_is_in_split(tmp_path, allow_missing_positions):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    _split_val_into_labeled_and_unlabeled(inputs)
    dataset = _make_seq_enh_data(inputs, allow_missing_positions=allow_missing_positions)["val"]
    # The windows of s041 and s043 reach train.
    expected = ["s041", "s043", "s045", "s047", "s049"] if allow_missing_positions else [
        "s045", "s047", "s049"]
    assert dataset.segment_ids == expected
    assert dataset.example_context_ids[expected.index("s045")] == ("s041", "s044", "s045")


@pytest.mark.parametrize("allow_missing_positions", [False, True])
def test_an_unlabeled_split_of_the_group_without_outputs_is_an_error(tmp_path,
                                                                     allow_missing_positions):
    """Otherwise every unlabeled frame would silently be a missing position."""
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    _split_val_into_labeled_and_unlabeled(inputs)
    _remove_outputs(inputs, inputs.segment_ids[40:50:2])
    with pytest.raises(RuntimeError, match="'unlabeled_val' has base-model outputs, but the"
                                           " windows of the split 'val'"):
        _make_seq_enh_data(inputs, allow_missing_positions=allow_missing_positions)


def test_output_datasets_without_the_unlabeled_split_of_the_group_are_rejected(tmp_path):
    """Checked before outputs are extracted, so that a wrong `output_data` costs no extraction."""
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    _split_val_into_labeled_and_unlabeled(inputs)
    ids = inputs.segment_ids

    def make_dataset(segment_ids):
        return SimpleNamespace(info=dict(metadata_dir=str(inputs.metadata_dir),
                                         segment_ids=segment_ids))

    datasets = dict(val=make_dataset(ids[41:50:2]), test=make_dataset(ids[50:]))
    with pytest.raises(RuntimeError, match="'unlabeled_val'"):
        check_output_datasets_cover_split_groups(datasets)
    check_output_datasets_cover_split_groups(
        dict(datasets, unlabeled_val=make_dataset(ids[40:50:2])))


def test_a_base_output_with_nan_values_is_rejected_rather_than_read_as_missing(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    np.save(inputs.feat_dir / "s045.npy", np.full(6, np.nan, dtype=np.float16))
    dataset = _make_seq_enh_data(inputs, allow_missing_positions=True)["val"]
    with pytest.raises(ValueError, match="NaN values"):
        dataset[dataset.segment_ids.index("s045")]


# Model ############################################################################################


def _make_lstm(*, allow_missing_positions=True):
    torch.manual_seed(0)
    return GeneralLSTMModel(
        n_classes=3, hidden_dim=4, n_layers=2, classified_index=2,
        allow_missing_positions=allow_missing_positions,
        input_encoders=dict(logits=IdentityEncoder(input_dim=3),
                            labels=LabelEmbeddingEncoder(num_embeddings=3)))


def _make_inputs(*missing_positions: tuple[int, int]) -> dict[str, torch.Tensor]:
    """(2, 4, ...) inputs with missing positions at the (example, position) pairs."""
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(2, 4, 3, generator=generator)
    labels = logits.argmax(-1, keepdim=True).float()
    for example, position in missing_positions:
        logits[example, position] = labels[example, position] = torch.nan
    return dict(logits=logits, labels=labels)


def test_a_model_without_the_option_rejects_missing_positions():
    with pytest.raises(ValueError, match="allow_missing_positions=False"):
        _make_lstm(allow_missing_positions=False)(_make_inputs((0, 0)))


def test_invalid_missing_positions_are_rejected():
    model = _make_lstm()
    partly_nan = _make_inputs()
    partly_nan["logits"][0, 1, 0] = torch.nan
    with pytest.raises(ValueError, match="not only NaN values"):
        model(partly_nan)
    disagreeing = _make_inputs()
    disagreeing["logits"][0, 1] = torch.nan
    with pytest.raises(ValueError, match="do not have the same missing positions"):
        model(disagreeing)
    with pytest.raises(ValueError, match="classified position"):
        model(_make_inputs((1, 2)))


def test_complete_input_gives_the_same_output_with_and_without_the_option():
    with_option = _make_lstm().eval()
    without_option = _make_lstm(allow_missing_positions=False).eval()
    # The models differ only in the input weights of the missing-position input, the last one.
    state = {name: value[:, :-1] if name.startswith("lstm.weight_ih_l0") else value
             for name, value in with_option.state_dict().items()}
    without_option.load_state_dict(state)
    inputs = _make_inputs()
    # Not bitwise: the input matrix products have different shapes.
    assert torch.allclose(with_option(inputs), without_option(inputs), rtol=0, atol=1e-6)


def test_the_output_for_an_example_does_not_depend_on_what_other_examples_lack():
    model = _make_lstm().eval()
    output, other_output = model(_make_inputs()), model(_make_inputs((1, 0), (1, 3)))
    assert torch.allclose(output[0], other_output[0])
    assert not torch.allclose(output[1], other_output[1])


def test_the_missing_position_input_learns_only_from_examples_with_missing_positions():
    model = _make_lstm()
    model(_make_inputs()).sum().backward()
    for name in ("weight_ih_l0", "weight_ih_l0_reverse"):
        assert (getattr(model.lstm, name).grad[:, -1] == 0).all()

    model.zero_grad()
    output = model(_make_inputs((0, 0), (1, 3)))
    assert output.isfinite().all()
    output.sum().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    for name in ("weight_ih_l0", "weight_ih_l0_reverse"):
        assert getattr(model.lstm, name).grad[:, -1].ne(0).any()


def test_a_single_label_input_with_missing_positions():
    torch.manual_seed(0)
    model = GeneralLSTMModel(n_classes=3, input_encoders=dict(
        labels=LabelEmbeddingEncoder(num_embeddings=3)), allow_missing_positions=True)
    labels = torch.tensor([[[0.], [torch.nan], [2.], [1.], [torch.nan]]])
    assert model(labels).isfinite().all()


# Configurations and identifiers ###################################################################


def test_the_configuration_id_depends_on_missing_positions():
    configuration = _make_test_configuration()
    allowing = dc.replace(configuration, allow_missing_positions=True)
    assert get_seq_enh_configuration_id(allowing, None) != get_seq_enh_configuration_id(
        configuration, None)
    assert with_missing_positions(configuration).name == "test_missing_positions"
    assert with_missing_positions(KACAN_PAPER_SEQ_ENH).allow_missing_positions
    with pytest.raises(ValueError, match="already allows"):
        with_missing_positions(allowing)


def test_missing_positions_are_stated_in_the_data_and_the_model_follows_the_data(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    allowing = _lstm_args_for(inputs, allow_missing_positions=True)
    not_allowing = _lstm_args_for(inputs, allow_missing_positions=False)
    assert allowing.data.endswith(",allow_missing_positions=True)")
    assert not_allowing.data.endswith(",allow_missing_positions=False)")
    assert allowing.model == not_allowing.model
    assert "allow_missing_positions=data.train.info.allow_missing_positions" in allowing.model


# Pipeline #########################################################################################


def test_lstm_experiment_with_missing_positions_end_to_end(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    dirs = _make_stub_dirs(tmp_path)
    args = _lstm_args_for(inputs, input_types=("feats", "logits", "labels"),
                          allow_missing_positions=True)
    result = _train_lstm_experiment(args, dirs)
    # Every val segment, not only the 6 with a complete window.
    assert result.split_to_segment_ids["val"] == tuple(inputs.segment_ids[40:50])
    assert result.best.split_to_metrics["val"]["n"] == 10
    assert np.isfinite(result.best.split_to_metrics["val"]["MCC"])


def test_prediction_files_of_sequential_enhancement_with_missing_positions(tmp_path,
                                                                           monkeypatch):
    import irap_evaluation as ie

    from vidlu_irap_gaim import prediction_files
    from vidlu_irap_gaim.seq import pipeline

    inputs = _write_synthetic_seq_enh_inputs(tmp_path, attrs=CANONICAL_TEST_ATTRS)
    dirs = _make_stub_dirs(tmp_path)
    exp = _make_stub_base_experiment(inputs, tmp_path / "base_experiment",
                                     context_window=ContextWindow.optional_except_zero((0, -1)))
    configuration = with_missing_positions(_make_test_configuration())
    assert configuration.context_offsets == TEST_CONTEXT_OFFSETS
    summary = train_seq_enh(exp, configuration, dirs=dirs)
    for name in CANONICAL_TEST_ATTRS:
        split_metrics = summary["attributes"][name]["splits"]["val"]
        assert split_metrics["base"]["n"] == split_metrics["seq_enh"]["n"] == 10

    monkeypatch.setattr(prediction_files, "make_model_info_from_experiment",
                        lambda exp, predicted_dataset, other_training_datasets:
                        ie.ModelInfo(
                            "base_best", training_splits=("train",),
                            early_stopping_splits=("val",), seed=0, other_training_datasets=()))
    monkeypatch.setattr(pipeline, "make_output_datasets",
                        lambda exp, output_data, dirs: {s: exp.data[s] for s in ("val", "test")})
    split_to_path = write_seq_enh_predictions(exp, configuration,
                                              prediction_output_data="val_and_test",
                                              other_training_datasets=(), dirs=dirs)
    predictions = ie.read_predictions(split_to_path["val"])
    assert predictions.segment_ids == tuple(inputs.segment_ids[40:50])
    # Only the classified segment is required, so the model-compatible set is the full set.
    header = predictions.header
    assert header.context_offsets == (0,)
    assert header.in_split_offsets == ()
    assert header.model.details["optional_context_offsets"] == [-1, -2, -4, -5]
