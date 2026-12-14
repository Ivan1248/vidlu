import json
import dataclasses as dc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from irap_data import ContextWindow
from torch import nn

from vidlu.data import DataLoader, Record
from vidlu.data.dataset import Dataset as VidluDataset

from vidlu_irap_gaim.metrics import (
    IRAP_ATTRIBUTE_METRIC_NAMES,
    IRAP_IGNORE_MISSING_CLASSES,
    IRAP_MAIN_METRIC,
    MANUAL_REVIEW_METRIC_KIND,
    ManualReviewMetrics,
    compute_irap_attribute_metrics,
    get_irap_attribute_metric_names,
    get_irap_attribute_metrics,
)
from vidlu_irap_gaim.seq.configurations import (
    KACAN_CODE_41_SEQ_ENH,
    KACAN_CODE_SEQ_ENH,
    KACAN_PAPER_SEQ_ENH,
    LSTMOptions,
    SeqEnhConfiguration,
)
from vidlu_irap_gaim.seq.dataset import (
    FeatDataSource,
    LabelDataSource,
    LogitDataSource,
    PackedSegmentArray,
    SeqEnhDataset,
    make_seq_enh_data,
    make_seq_enh_prediction_data,
    make_smoothing_window,
)
from vidlu_irap_gaim.seq import feats as seq_feats
from vidlu_irap_gaim.seq.feats import (
    extract_features,
    get_segment_output_dirs,
    pack_features,
    read_attribute_slices,
    read_output_attributes,
    write_output_attributes,
)
from vidlu_irap_gaim.seq.models import (
    GeneralLSTMModel,
    IdentityEncoder,
    LabelEmbeddingEncoder,
)
from vidlu_irap_gaim.seq.pipeline import (
    LSTM_METRICS,
    PER_EPOCH_METRICS_FILE_NAME,
    check_output_datasets_cover_base_datasets,
    compute_base_metrics_on_segments,
    get_configured_attribute_indices,
    get_evaluated_attribute_indices,
    get_lstm_checkpoint_suffix,
    get_restored_checkpoint_name,
    get_seq_enh_summary_path,
    make_lstm_experiment_args,
    make_lstm_model_str,
    make_output_cache_dir,
    get_seq_enh_configuration_id,
    make_seq_enh_context_window,
    select_epoch_on_test,
    summarize_multi_attribute,
    train_seq_enh,
    write_seq_enh_predictions,
    _train_lstm_experiment,
)

# A window small enough to fit inside each synthetic split, which the same-split
# requirement needs. The production default is symmetric with radius 10.
TEST_CONTEXT_OFFSETS = (-4, -1, 0)


def _feat_source(feat_dir) -> FeatDataSource:
    return FeatDataSource(PackedSegmentArray(feat_dir))


# Feature extraction ###############################################################################


class _RecordListDataset(VidluDataset):
    def __init__(self, records, segment_ids):
        super().__init__(name="stub", data=records, info=dict(segment_ids=segment_ids))


class _FeatModel(nn.Module):
    def __init__(self, input_dim=3, feat_dim=4):
        super().__init__()
        self.lin = nn.Linear(input_dim, feat_dim)
        self.num_forward_calls = 0

    def forward(self, x, return_features=False):
        assert return_features
        self.num_forward_calls += 1
        feats = self.lin(x)
        return (feats,), feats


class _StubTrainer:
    eval_batch_size = 4

    def __init__(self, model):
        self.model = model

    def get_data_loader(self, dataset, *, batch_size, drop_last, shuffle):
        return DataLoader(dataset, batch_size=batch_size, num_workers=0, shuffle=shuffle,
                          drop_last=drop_last)

    def prepare_batch(self, batch):
        return batch


def _make_extraction_setup(num_examples=10):
    torch.manual_seed(0)
    segment_ids = [f"seg{i:03d}" for i in range(num_examples)]
    records = [Record(rgb=torch.randn(3), target=i % 2, segment_id=sid)
               for i, sid in enumerate(segment_ids)]
    dataset = _RecordListDataset(records, segment_ids)
    trainer = _StubTrainer(_FeatModel())
    return trainer, dataset, segment_ids


def test_extract_features_saves_features_logits_and_targets(tmp_path):
    trainer, dataset, segment_ids = _make_extraction_setup()
    output_dirs = get_segment_output_dirs(tmp_path)
    stats = extract_features(trainer, dataset, output_dirs)
    assert stats == dict(saved=len(segment_ids), skipped=0)
    assert trainer.model.num_forward_calls == 3  # ceil(10 / 4)
    assert read_attribute_slices(output_dirs.logits) == [(0, 4)]  # `_FeatModel`'s single head
    for i, sid in enumerate(segment_ids):
        feats = np.load(output_dirs.feats / f"{sid}.npy")
        assert (feats.shape, feats.dtype) == ((4,), np.float16)
        logits = np.load(output_dirs.logits / f"{sid}.npy")
        assert (logits.shape, logits.dtype) == ((4,), np.float32)
        labels = np.load(output_dirs.labels / f"{sid}.npy")
        assert (labels.tolist(), labels.dtype) == ([i % 2], np.int16)


def test_extract_features_skips_cached(tmp_path):
    trainer, dataset, segment_ids = _make_extraction_setup()
    output_dirs = get_segment_output_dirs(tmp_path)
    extract_features(trainer, dataset, output_dirs)
    trainer.model.num_forward_calls = 0

    stats = extract_features(trainer, dataset, output_dirs)
    assert stats == dict(saved=0, skipped=len(segment_ids))
    assert trainer.model.num_forward_calls == 0


def test_extract_features_recomputes_only_missing(tmp_path):
    trainer, dataset, segment_ids = _make_extraction_setup()
    output_dirs = get_segment_output_dirs(tmp_path)
    extract_features(trainer, dataset, output_dirs)
    trainer.model.num_forward_calls = 0

    for sid in segment_ids[:2]:
        (output_dirs.feats / f"{sid}.npy").unlink()
    stats = extract_features(trainer, dataset, output_dirs)
    assert stats == dict(saved=2, skipped=len(segment_ids) - 2)
    assert trainer.model.num_forward_calls == 1  # 2 missing examples -> one batch
    for sid in segment_ids:
        assert (output_dirs.feats / f"{sid}.npy").exists()


def test_extract_features_progress_counts_only_uncached_segments(tmp_path, capsys):
    trainer, dataset, segment_ids = _make_extraction_setup()
    output_dirs = get_segment_output_dirs(tmp_path)
    extract_features(trainer, dataset, output_dirs, desc="Extracting")
    assert "10/10" in capsys.readouterr().err  # tqdm writes to stderr

    for sid in segment_ids[:3]:
        (output_dirs.feats / f"{sid}.npy").unlink()
    extract_features(trainer, dataset, output_dirs, desc="Extracting")
    err = capsys.readouterr().err
    assert "Extracting" in err
    assert "3/3" in err  # the 7 cached segments are not counted as work


def test_extract_features_float32(tmp_path):
    trainer, dataset, segment_ids = _make_extraction_setup(num_examples=2)
    output_dirs = get_segment_output_dirs(tmp_path)
    extract_features(trainer, dataset, output_dirs, feat_dtype="float32")
    assert np.load(output_dirs.feats / f"{segment_ids[0]}.npy").dtype == np.float32


def test_extract_features_rejects_unknown_dtype(tmp_path):
    trainer, dataset, _ = _make_extraction_setup(num_examples=2)
    with pytest.raises(ValueError):
        extract_features(trainer, dataset, get_segment_output_dirs(tmp_path), feat_dtype="int8")


# Model input forms ################################################################################

# The vidlu model factory and the supervised training step move the model input to the
# device and call `untag` on it, so the input field must be a tensor, not a mapping.

def test_lstm_accepts_a_tensor_for_a_single_encoder():
    torch.manual_seed(0)
    model = GeneralLSTMModel(n_classes=3, input_encoders=dict(feats=IdentityEncoder(input_dim=6)))
    x = torch.randn(2, 3, 6)
    assert torch.equal(model(x), model(dict(feats=x)))


def test_lstm_rejects_an_ambiguous_tensor_for_several_encoders():
    model = GeneralLSTMModel(n_classes=3, input_encoders=dict(
        feats=IdentityEncoder(input_dim=6),
        labels=LabelEmbeddingEncoder(num_embeddings=3, embedding_dim=4)))
    with pytest.raises(ValueError, match="ambiguous"):
        model(torch.randn(2, 3, 6))


def _make_seq_enh_data(inputs, *, attribute=0, context_offsets=TEST_CONTEXT_OFFSETS, **kwargs):
    return make_seq_enh_data(output_dir=inputs.output_dir, attribute=attribute,
                             metadata_dir=inputs.metadata_dir, context_offsets=context_offsets,
                             **kwargs)


def test_seq_enh_dataset_input_is_a_tensor_for_a_single_source(tmp_path):
    datasets = _make_seq_enh_data(_write_synthetic_seq_enh_inputs(tmp_path))
    example = datasets["train"][0]
    assert isinstance(example["data"], torch.Tensor)
    assert example["data"].shape == (3, 6)  # (sequence length, feature dim)
    assert datasets["train"].info["class_count"] == 2
    assert datasets["train"].info["feat_dim"] == 6


def test_an_attribute_missing_from_every_coding_table_keeps_the_other_attributes(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path, with_unlabeled_attribute=True)
    assert len(_make_seq_enh_data(inputs)["train"]) > 0


def test_the_prediction_dataset_keeps_the_segments_without_a_label(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path, with_unlabeled_attribute=True)
    dataset = make_seq_enh_prediction_data(
        output_dir=inputs.output_dir, attribute=2, splits=("val",),
        context_offsets=TEST_CONTEXT_OFFSETS, metadata_dir=inputs.metadata_dir,
        input_types=("feats",), allow_missing_positions=False)["val"]
    # The same window rule as for training: the first 4 val segments lack a window in val.
    assert dataset.segment_ids == inputs.segment_ids[44:50]
    assert dataset.info["targets"] == [-1] * 6


def test_an_unlabeled_attribute_reports_why_its_subsets_are_empty(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path, with_unlabeled_attribute=True)
    with pytest.raises(RuntimeError, match="target_attribute_unlabeled=40"):
        _make_seq_enh_data(inputs, attribute=2)


def test_the_first_segments_of_a_road_have_no_window_rather_than_one_wrapping_around(tmp_path):
    """`seq[pos + off]` with a negative position is a valid Python index, so it would
    silently take a segment from the *end* of the road."""
    dataset = _make_seq_enh_data(_write_synthetic_seq_enh_inputs(tmp_path))["train"]
    assert dataset.segment_ids[0] == "s004"
    assert dataset.example_context_ids[0] == ("s000", "s003", "s004")


def test_a_window_without_its_segment_at_offset_0_is_rejected(tmp_path):
    dataset = _make_seq_enh_data(_write_synthetic_seq_enh_inputs(tmp_path))["train"]
    with pytest.raises(ValueError, match="does not have its segments at the offsets"):
        SeqEnhDataset(subset="train", data_sources=dataset.data_sources,
                      segment_id_list=["s004"], example_context_ids=[("s000", "s003", "s005")],
                      context_offsets=TEST_CONTEXT_OFFSETS, targets=[0], class_count=2,
                      allow_missing_positions=False)


def test_the_targets_are_the_cached_labels_of_the_classified_segments(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    for attribute in (0, 1):
        dataset = _make_seq_enh_data(inputs, attribute=attribute)["val"]
        expected = [inputs.segment_id_to_labels[sid][attribute] for sid in dataset.segment_ids]
        assert dataset.info["segment_ids"] == dataset.segment_ids
        assert dataset.info["targets"] == expected
        assert [int(dataset[i]["target"]) for i in range(len(dataset))] == expected
    # The class count is that of the head that produced the logits.
    assert _make_seq_enh_data(inputs, attribute=1)["val"].info["class_count"] == 3


def test_outputs_of_other_attributes_are_rejected(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    (inputs.logit_dir / "attribute_slices.json").write_text(json.dumps([[0, 5]]))
    with pytest.raises(RuntimeError, match="with other attributes"):
        _make_seq_enh_data(inputs)


def test_the_attributes_are_those_recorded_with_the_outputs(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    assert read_output_attributes(inputs.output_dir) == ["attr_a", "attr_b"]
    assert _make_seq_enh_data(inputs, attribute="attr_b")["val"].info["class_count"] == 3
    # Outputs without recorded attributes cannot be assigned to attributes.
    (inputs.output_dir / "attributes.json").unlink()
    with pytest.raises(RuntimeError, match="attributes.json is missing"):
        _make_seq_enh_data(inputs)


def test_other_attributes_than_the_recorded_ones_are_rejected(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    write_output_attributes(inputs.output_dir, ["attr_a", "attr_b"], [2, 3])  # the same
    with pytest.raises(RuntimeError, match="not \\['attr_b', 'attr_a'\\]"):
        write_output_attributes(inputs.output_dir, ["attr_b", "attr_a"], [2, 3])


def test_attributes_of_other_heads_than_those_of_the_outputs_are_rejected(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    (inputs.output_dir / "attributes.json").unlink()
    # The heads have 2 and 3 classes, so the attributes in the other order do not fit.
    with pytest.raises(RuntimeError, match="heads with \\[2, 3\\] classes"):
        write_output_attributes(inputs.output_dir, ["attr_b", "attr_a"], [3, 2])
    assert not (inputs.output_dir / "attributes.json").exists()


# The smoothing window ############################################################################


def test_a_window_without_the_classified_segment_is_rejected(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    with pytest.raises(ValueError, match="does not contain 0"):
        _make_seq_enh_data(inputs, context_offsets=(-4, -1))


def test_a_window_running_backwards_in_time_is_rejected_not_sorted(tmp_path):
    """The LSTM reads the sequence in the given order, so reordering it silently would
    change what an existing command does."""
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    with pytest.raises(ValueError, match="strictly increasing"):
        _make_seq_enh_data(inputs, context_offsets=(0, -1, -4))


def test_the_classified_index_is_where_the_classified_segment_sits(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    assert _make_seq_enh_data(inputs)["train"].info["classified_index"] == 2
    assert _make_seq_enh_data(
        inputs, context_offsets=(-1, 0, 1))["train"].info["classified_index"] == 1


def test_a_window_crossing_a_split_boundary_is_dropped(tmp_path):
    """A val segment refined using the base model's predictions on its *training*
    neighbours would be scored against optimistically accurate context."""
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    datasets = _make_seq_enh_data(inputs)

    val_ids = set(inputs.segment_ids[40:50])
    for window in datasets["val"].example_context_ids:
        assert set(window) <= val_ids
    # The first four segments of the split cannot have a full window inside it.
    assert set(datasets["val"].segment_ids) == set(inputs.segment_ids[44:50])


def test_a_segment_in_several_road_sequences_gets_its_window_from_the_longest(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    segment_ids = inputs.segment_ids
    # A short road listed after the long one. In it, s045 has no window.
    (inputs.metadata_dir / "road_id_to_segment_id_sequence.json").write_text(
        json.dumps(dict(road0=segment_ids, short=segment_ids[45:46])))
    dataset = _make_seq_enh_data(inputs)["val"]
    assert dataset.example_context_ids[1] == tuple(segment_ids[i] for i in (41, 44, 45))
    assert dataset.segment_ids == segment_ids[44:50]


# Sequence inputs are the base model's outputs ####################################################


def test_the_label_input_is_the_predicted_class_not_the_annotation(tmp_path):
    """The original implementation's `LabelDataAccess` reads `y_pred`. Reading the
    ground-truth label instead would feed the target's own answer in at offset 0."""
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    store = PackedSegmentArray(inputs.logit_dir)
    columns = slice(*read_attribute_slices(inputs.logit_dir)[0])

    logits = LogitDataSource(store, columns).get_sequence(["s005", "s006"])
    labels = LabelDataSource(store, columns).get_sequence(["s005", "s006"])

    assert logits.shape == (2, 2)  # (sequence length, attr_a's class count)
    assert labels.shape == (2, 1)
    # A float, so that a missing position can be NaN.
    assert labels.dtype == torch.float32
    assert torch.equal(labels, logits.argmax(dim=-1, keepdim=True).float())
    # Always a valid embedding row, which is why no "unknown" row is needed.
    assert bool(((labels >= 0) & (labels < 2)).all())


def test_the_label_input_does_not_come_from_the_target_label_map(tmp_path):
    """The predicted class and the annotation disagree in general; if they were the same
    array, offset 0 of the label input would be the target itself."""
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    datasets = _make_seq_enh_data(inputs, input_types=("labels",))
    dataset = datasets["train"]

    targets_matching_own_input = 0
    for i in range(len(dataset)):
        example = dataset[i]
        own_label = int(example["data"][dataset.info["classified_index"], 0])
        targets_matching_own_input += own_label == int(example["target"])
    # A leaked target would match on every single example.
    assert targets_matching_own_input < len(dataset)


def test_a_cache_without_one_kind_of_output_is_completed_rather_than_reused(tmp_path):
    """`skip_existing` keyed on the features alone would leave the other outputs missing."""
    trainer, dataset, segment_ids = _make_extraction_setup()
    output_dirs = get_segment_output_dirs(tmp_path)
    extract_features(trainer, dataset, output_dirs)
    for path in output_dirs.labels.glob("*.npy"):
        path.unlink()
    trainer.model.num_forward_calls = 0

    stats = extract_features(trainer, dataset, output_dirs)

    assert stats == dict(saved=len(segment_ids), skipped=0)
    for sid in segment_ids:
        assert (output_dirs.labels / f"{sid}.npy").exists()


def test_targets_of_another_number_of_attributes_than_heads_are_rejected(tmp_path):
    trainer, _, segment_ids = _make_extraction_setup(num_examples=2)
    records = [Record(rgb=torch.randn(3), target=torch.tensor([0, 1]), segment_id=sid)
               for sid in segment_ids]
    with pytest.raises(RuntimeError, match="2 attributes, but the model has 1 heads"):
        extract_features(trainer, _RecordListDataset(records, segment_ids),
                         get_segment_output_dirs(tmp_path))


# Packed feature store #############################################################################


def _start_a_new_process():
    """Forgets which packed stores this process has verified.

    `pack_features` trusts a store it verified earlier in the process, since only
    `extract_features` changes a feature directory within one. Editing the directory
    directly stands in for a later run, which starts with nothing verified.
    """
    seq_feats._verified_pack_dirs.clear()


def test_packing_reproduces_the_per_segment_features(tmp_path):
    feat_dir = _write_synthetic_seq_enh_inputs(tmp_path).feat_dir
    source = _feat_source(feat_dir)

    assert source.feat_dim == 6
    for sid in ["s000", "s007", "s019"]:
        assert source.has_outputs(sid)
        expected = np.load(feat_dir / f"{sid}.npy").reshape(-1).astype(np.float32)
        assert torch.equal(source.get_sequence([sid])[0], torch.from_numpy(expected))
    assert not source.has_outputs("s999")


def test_packing_is_redone_when_a_segment_is_added(tmp_path):
    feat_dir = _write_synthetic_seq_enh_inputs(tmp_path).feat_dir
    assert _feat_source(feat_dir).has_outputs("s019")

    np.save(feat_dir / "s099.npy", np.zeros(6, dtype=np.float16))
    _start_a_new_process()
    source = _feat_source(feat_dir)
    assert source.has_outputs("s099")
    assert torch.equal(source.get_sequence(["s099"])[0], torch.zeros(6))


def test_packing_is_redone_when_a_segment_is_replaced_by_another(tmp_path):
    """The count is unchanged, so only comparing segment IDs catches this."""
    feat_dir = _write_synthetic_seq_enh_inputs(tmp_path).feat_dir
    pack_features(feat_dir)

    (feat_dir / "s019.npy").unlink()
    np.save(feat_dir / "s099.npy", np.full(6, 3, dtype=np.float16))
    _start_a_new_process()
    source = _feat_source(feat_dir)

    assert not source.has_outputs("s019")
    assert source.has_outputs("s099")
    assert torch.equal(source.get_sequence(["s099"])[0], torch.full((6,), 3.))


def test_a_truncated_pack_index_is_rebuilt(tmp_path):
    """An interrupted index write must not make every later run fail to parse it."""
    feat_dir = _write_synthetic_seq_enh_inputs(tmp_path).feat_dir
    array_path, index_path = pack_features(feat_dir)
    index_path.write_text(index_path.read_text()[:20])  # interrupted mid-dump
    _start_a_new_process()

    assert pack_features(feat_dir) == (array_path, index_path)
    assert _feat_source(feat_dir).has_outputs("s019")


def test_packing_rejects_a_directory_mixing_dtypes(tmp_path):
    """Packing them would cast to whichever dtype the first file happened to have."""
    feat_dir = _write_synthetic_seq_enh_inputs(tmp_path).feat_dir
    np.save(feat_dir / "s099.npy", np.zeros(6, dtype=np.float32))

    with pytest.raises(RuntimeError, match="mixes dtypes"):
        pack_features(feat_dir)


def test_examples_are_read_from_the_pack_rather_than_per_segment_files(tmp_path, monkeypatch):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    pack_features(inputs.feat_dir)  # what the pipeline does after extraction
    datasets = _make_seq_enh_data(inputs)

    loaded_paths = []
    real_load = np.load
    monkeypatch.setattr(np, "load", lambda p, *a, **k: (loaded_paths.append(p), real_load(p, *a, **k))[1])
    for i in range(len(datasets["train"])):
        datasets["train"][i]
    assert loaded_paths == []


# Cache key / checkpoint resolution ################################################################


def test_the_output_cache_is_keyed_by_experiment_checkpoint_and_output_data(tmp_path):
    dir_a = make_output_cache_dir(tmp_path, "exp1", "0_10_0.5", None, "float16")
    dir_b = make_output_cache_dir(tmp_path, "exp1", "1_20_0.6", None, "float16")
    dir_c = make_output_cache_dir(tmp_path, "exp2", "0_10_0.5", None, "float16")
    # The targets of sequential enhancement are the segments with outputs, so outputs
    # extracted for other data must not share a directory.
    dir_d = make_output_cache_dir(tmp_path, "exp1", "0_10_0.5", "make_data(all=True)", "float16")
    assert len({dir_a, dir_b, dir_c, dir_d}) == 4
    assert dir_a == make_output_cache_dir(tmp_path, "exp1", "0_10_0.5", None, "float16")

    with (dir_d / "provenance.json").open() as f:
        assert json.load(f) == dict(experiment="exp1", checkpoint="0_10_0.5",
                                    output_data="make_data(all=True)", feat_dtype="float16",
                                    format_version=2)


def test_reusing_an_output_cache_with_another_dtype_is_rejected(tmp_path):
    """A second dtype in one directory would leave the pack silently downcast."""
    make_output_cache_dir(tmp_path, "exp1", "0_10_0.5", None, "float16")
    with pytest.raises(RuntimeError, match="feat_dtype='float16', not 'float32'"):
        make_output_cache_dir(tmp_path, "exp1", "0_10_0.5", None, "float32")


def test_get_restored_checkpoint_name():
    cpman = SimpleNamespace(loaded_checkpoint_name="1_2_0.700")
    assert get_restored_checkpoint_name(cpman) == "1_2_0.700"

    cpman.loaded_checkpoint_name = None
    with pytest.raises(RuntimeError):
        get_restored_checkpoint_name(cpman)


def test_make_lstm_experiment_args():
    args = make_lstm_experiment_args(
        output_dir=Path("C:/cache/seq_enh_outputs/abc"), attribute=2,
        metadata_dir=Path("C:/data/IRAP_Vietnam"), context_offsets=(-4, -1, 0),
        allow_missing_positions=False,
        lstm_options=LSTMOptions(input_types=("feats",), hidden_dim=16, num_layers=3),
        trainer_str="irap_gaim.seq_enh_lstm_trainer", main_metrics_str="mF1",
        resume="?", tracker=None, device="cuda:0", seed=1)
    assert args.data == ("irap_gaim.make_seq_enh_data(output_dir='C:/cache/seq_enh_outputs/abc',"
                         "attribute=2,metadata_dir='C:/data/IRAP_Vietnam',"
                         "context_offsets=(-4,-1,0),input_types=('feats',),"
                         "allow_missing_positions=False)")
    assert "n_classes=data.train.info.class_count" in args.model
    assert "input_dim=data.train.info.feat_dim" in args.model
    # Read at the classified segment, which is not the sequence midpoint for every window.
    assert "classified_index=data.train.info.classified_index" in args.model
    # The size is in the model string, and with it in the experiment path.
    assert "hidden_dim=16,n_layers=3" in args.model
    assert (args.input_adapter, args.trainer, args.metrics) == (
        "id", "irap_gaim.seq_enh_lstm_trainer", LSTM_METRICS)
    assert (args.resume, args.device, args.distributed) == ("?", "cuda:0", False)
    assert (args.main_metrics, args.seed) == ("mF1", 1)


# Configurations ###################################################################################


def test_the_code_configuration_of_kacan_et_al():
    """Checks the tables of `seq_enh.py` of the original code."""
    from irap_data.attrs import get_attrs_to_include

    configuration = KACAN_CODE_41_SEQ_ENH
    assert len(configuration.attributes) == 41
    assert set(get_attrs_to_include()) - set(configuration.attributes) == {
        "Carriageway label", "Motorcycle observed flow"}
    options = [configuration.get_lstm_options(a) for a in configuration.attributes]
    sizes = [(o.hidden_dim, o.num_layers) for o in options]
    assert {size: sizes.count(size) for size in set(sizes)} == {
        (128, 4): 26, (64, 3): 10, (16, 2): 5}
    assert sum(o.input_types == ("logits", "labels") for o in options) == 5
    assert sum(o.input_types == ("feats", "logits", "labels") for o in options) == 36
    assert configuration.get_lstm_options("Road condition") == LSTMOptions(
        input_types=("feats", "logits", "labels"), hidden_dim=16, num_layers=2)
    assert configuration.get_lstm_options("Median Type") == LSTMOptions(
        input_types=("logits", "labels"), hidden_dim=64, num_layers=3)


def test_the_default_code_configuration_adds_the_two_missing_attributes_to_the_code():
    from irap_data.attrs import get_attrs_to_include

    configuration = KACAN_CODE_SEQ_ENH
    assert sorted(configuration.attributes) == sorted(get_attrs_to_include())
    assert configuration.lstm_trainer == KACAN_CODE_41_SEQ_ENH.lstm_trainer
    for attribute in KACAN_CODE_41_SEQ_ENH.attributes:
        assert configuration.get_lstm_options(attribute) == KACAN_CODE_41_SEQ_ENH.get_lstm_options(
            attribute)
    for attribute in ("Carriageway label", "Motorcycle observed flow"):
        assert configuration.get_lstm_options(attribute) == LSTMOptions(
            input_types=("feats", "logits", "labels"), hidden_dim=128, num_layers=4)


def test_the_paper_configuration_of_kacan_et_al_has_a_readout_of_1280():
    """Checks "A vector of size 1280": the last hidden states of 4 bidirectional layers of 128 and
    the middle output of the last layer."""
    options = KACAN_PAPER_SEQ_ENH.get_lstm_options("Lane width")
    assert options == LSTMOptions(input_types=("logits", "labels"), hidden_dim=128, num_layers=4)
    assert KACAN_PAPER_SEQ_ENH.attributes is None
    model = GeneralLSTMModel(
        n_classes=3, hidden_dim=options.hidden_dim, n_layers=options.num_layers,
        input_encoders=dict(logits=IdentityEncoder(input_dim=3),
                            labels=LabelEmbeddingEncoder(num_embeddings=3)))
    assert model.fc.in_features == 1280
    assert "hidden_dim=128,n_layers=4" in make_lstm_model_str(options)


def test_a_configuration_needs_options_for_every_attribute():
    options = LSTMOptions(input_types=("logits",), hidden_dim=4, num_layers=1)
    with pytest.raises(ValueError, match="no LSTM options"):
        SeqEnhConfiguration(name="c", lstm_trainer="t", attributes=("a", "b"),
                            attribute_to_lstm_options=dict(a=options))
    with pytest.raises(ValueError, match="not among the attributes"):
        SeqEnhConfiguration(name="c", lstm_trainer="t", lstm_options=options, attributes=("a",),
                            attribute_to_lstm_options=dict(b=options))
    with pytest.raises(ValueError, match="Unknown input types"):
        LSTMOptions(input_types=("images",), hidden_dim=4, num_layers=1)


def test_the_configured_attributes_are_those_evaluated_for_the_base_model():
    ordered_attrs = ["a", "b", "c", "d"]
    options = LSTMOptions(input_types=("logits",), hidden_dim=4, num_layers=1)
    unrestricted = SeqEnhConfiguration(name="c", lstm_trainer="t", lstm_options=options)
    assert get_configured_attribute_indices(unrestricted, [0, 2, 3], ordered_attrs) == [0, 2, 3]
    # `b` has no labels in this dataset, so the base model is not evaluated on it.
    named = dc.replace(unrestricted, attributes=("d", "b", "a"))
    assert get_configured_attribute_indices(named, [0, 2, 3], ordered_attrs) == [3, 0]
    with pytest.raises(ValueError, match="does not have"):
        get_configured_attribute_indices(dc.replace(unrestricted, attributes=("e",)), [0],
                                         ordered_attrs)


# Metric definition shared by the base run and sequential enhancement ##############################


def test_single_attribute_metrics_match_the_multi_attribute_ones():
    from vidlu_irap_gaim.metrics import MultiAttributeClassificationMetrics

    multi = MultiAttributeClassificationMetrics(
        {"a": (0, 3)}, metrics=tuple("a" + n for n in IRAP_ATTRIBUTE_METRIC_NAMES),
        ignore_missing_classes=IRAP_IGNORE_MISSING_CLASSES)
    single, manual_review = get_irap_attribute_metrics(class_count=3)

    inner = multi.attr_to_cm_metrics["a"]
    assert set(inner.metrics) == set(IRAP_ATTRIBUTE_METRIC_NAMES)
    assert set(single.metrics) == set(IRAP_ATTRIBUTE_METRIC_NAMES) | {"A", "n"}
    assert inner.ignore_missing_classes == single.ignore_missing_classes
    assert isinstance(manual_review, ManualReviewMetrics)
    assert set(get_irap_attribute_metric_names()) == (
        set(single.metrics) | set(manual_review.metrics)) - {"n"}
    # One-hot outputs have no distribution to review by confidence.
    assert len(get_irap_attribute_metrics(class_count=3, output_kind="hard")) == 1


def test_averaging_per_attribute_metrics_reproduces_the_multi_attribute_ones():
    """`amF1` is the mean of the per-attribute `mF1`, and likewise for the accuracy and the
    manual review proportion, so the summary can average them."""
    from vidlu.utils.collections import NameDict
    from vidlu_irap_gaim.metrics import MultiAttributeClassificationMetrics

    torch.manual_seed(0)
    class_counts = {0: 3, 1: 2}
    metric_names = get_irap_attribute_metric_names()
    multi = MultiAttributeClassificationMetrics(
        {a: (a, c) for a, c in class_counts.items()},
        metrics=tuple("a" + n for n in metric_names), output_kind="logits",
        ignore_missing_classes=IRAP_IGNORE_MISSING_CLASSES,
        extra_distribution_metric_kinds=(MANUAL_REVIEW_METRIC_KIND,))

    target = torch.stack([torch.randint(c, (32,)) for c in class_counts.values()], dim=1)
    outs = [torch.randn(32, c) for c in class_counts.values()]
    multi.update(NameDict(out=outs, target=target))

    per_attribute = {a: dict(split=compute_irap_attribute_metrics(target[:, a], outs[a], c))
                     for a, c in class_counts.items()}
    assert per_attribute[0]["split"]["n"] == 32
    averaged, missing = summarize_multi_attribute(per_attribute, list(class_counts))
    assert missing == []
    assert averaged["split"]["num_attributes"] == 2
    expected = multi.compute()
    assert {"amF1", "aA", "aMRP90"} <= set(averaged["split"])
    for name in metric_names:
        assert averaged["split"][f"a{name}"] == pytest.approx(expected[f"a{name}"], rel=1e-6)


def test_summary_leaves_out_and_reports_attributes_without_results():
    per_attribute = {0: dict(val=dict(mF1=0.5, mP=0.4, mR=0.6)),
                     1: dict(val=dict(mF1=0.7, mP=0.8, mR=0.6))}
    averaged, missing = summarize_multi_attribute(per_attribute, [0, 1, 4])
    assert missing == [4]
    assert averaged["val"]["amF1"] == pytest.approx(0.6)
    assert averaged["val"]["num_attributes"] == 2


def test_the_evaluated_attributes_are_the_canonical_subset_labeled_in_this_dataset():
    """What `train_seq_enh(attributes=None)` now trains: exactly what the summary averages.

    iRAP-Vietnam annotates 35 of the canonical 43 and adds 3 attributes of its own. The 3 are
    outside `get_attrs_to_include`, so neither the base run's `amF1` nor this covers them.
    """
    from irap_data.attrs import (IRAP_BH_ATTRS_TO_INCLUDE, IRAP_VIETNAM_ATTRS_ALL,
                                 IRAP_VIETNAM_ATTRS_SHARED)

    schema_order = list(dict.fromkeys([*IRAP_BH_ATTRS_TO_INCLUDE, *IRAP_VIETNAM_ATTRS_ALL]))
    vietnam_info = dict(
        attr_to_value_to_class_idx={a: {} for a in schema_order},
        attr_to_num_labeled={a: (7 if a in IRAP_VIETNAM_ATTRS_ALL else 0) for a in schema_order})

    indices = get_evaluated_attribute_indices(vietnam_info)
    assert [schema_order[i] for i in indices] == list(IRAP_VIETNAM_ATTRS_SHARED)
    assert len(indices) == 35


def test_summary_drops_attributes_whose_metric_is_undefined():
    """`MCC` is NaN where a split's ground truth is one class. Counting that attribute would
    make the whole `aMCC` NaN; counting it as 0 would understate the rest."""
    per_attribute = {0: dict(val=dict(mF1=0.5, MCC=0.2)),
                     1: dict(val=dict(mF1=0.7, MCC=float("nan")))}
    averaged, _ = summarize_multi_attribute(per_attribute, [0, 1])
    assert averaged["val"]["aMCC"] == pytest.approx(0.2)
    assert averaged["val"]["amF1"] == pytest.approx(0.6)
    assert averaged["val"]["num_attributes"] == 2


def test_summary_reports_an_all_undefined_metric_as_undefined_rather_than_zero():
    per_attribute = {0: dict(val=dict(MCC=float("nan"))), 1: dict(val=dict(MCC=float("nan")))}
    averaged, _ = summarize_multi_attribute(per_attribute, [0, 1])
    assert np.isnan(averaged["val"]["aMCC"])


def test_summary_rejects_attributes_evaluated_with_different_metrics():
    """Averaging them would give mP a denominator of 1 and mF1 one of 2, silently."""
    per_attribute = {0: dict(val=dict(mF1=0.5, mP=0.4, mR=0.6)),
                     1: dict(val=dict(mF1=0.7, mR=0.6))}
    with pytest.raises(RuntimeError, match="different denominator"):
        summarize_multi_attribute(per_attribute, [0, 1])


# End-to-end LSTM experiment on synthetic metadata + features ######################################


def _write_synthetic_seq_enh_inputs(root: Path, *, num_segments=60, feat_dim=6,
                                    with_unlabeled_attribute=False,
                                    attrs=("attr_a", "attr_b")):
    """Creates IRAP-style metadata JSONs and per-segment base-model outputs and targets.

    Writes what `extract_seq_enh_outputs` writes to `root`: features, the per-attribute logits
    with the `attribute_slices.json` describing their columns, the targets, and the attributes
    of the heads.

    `with_unlabeled_attribute` adds an attribute without a label in any segment, as
    iRAP-Vietnam's flow attributes are. `attrs` names the two labeled attributes, with 2
    and 3 classes.
    """
    rng = np.random.RandomState(0)
    metadata_dir = root / "metadata"
    output_dirs = get_segment_output_dirs(root)
    for directory in (metadata_dir, output_dirs.feats, output_dirs.logits, output_dirs.labels):
        directory.mkdir(parents=True)

    segment_ids = [f"s{i:03d}" for i in range(num_segments)]
    attrs = list(attrs)
    attr_values = {attrs[0]: ["v0", "v1"], attrs[1]: ["w0", "w1", "w2"]}
    labeled_attrs = list(attrs)
    if with_unlabeled_attribute:
        attrs.append("attr_empty")
        attr_values["attr_empty"] = ["e0", "e1"]

    with (metadata_dir / "attribute_metadata.json").open("w") as f:
        json.dump(dict(
            attribute_to_idx={a: i for i, a in enumerate(attrs)},
            attribute_value_to_irap_number={
                a: {v: i + 1 for i, v in enumerate(vals)} for a, vals in attr_values.items()},
        ), f)
    with (metadata_dir / "road_id_to_segment_id_sequence.json").open("w") as f:
        json.dump(dict(road0=segment_ids), f)
    # Contiguous runs long enough that a window fits inside each split.
    with (metadata_dir / "splits.json").open("w") as f:
        json.dump(dict(train=segment_ids[:40], val=segment_ids[40:50],
                       test=segment_ids[50:]), f)

    # One head per attribute, as the base classifier has, concatenated per segment.
    slices, start = [], 0
    for a in attrs:
        slices.append([start, start + len(attr_values[a])])
        start += len(attr_values[a])
    (output_dirs.logits / "attribute_slices.json").write_text(json.dumps(slices))
    write_output_attributes(root, attrs, [len(attr_values[a]) for a in attrs])

    segment_id_to_labels = {
        sid: [int(rng.randint(len(attr_values[a]))) if a in labeled_attrs else -1 for a in attrs]
        for sid in segment_ids}
    for sid in segment_ids:
        np.save(output_dirs.feats / f"{sid}.npy", rng.randn(feat_dim).astype(np.float16))
        np.save(output_dirs.logits / f"{sid}.npy", rng.randn(start).astype(np.float32))
        np.save(output_dirs.labels / f"{sid}.npy",
                np.array(segment_id_to_labels[sid], dtype=np.int16))
    return SimpleNamespace(metadata_dir=metadata_dir, output_dir=root,
                           feat_dir=output_dirs.feats, logit_dir=output_dirs.logits,
                           segment_ids=segment_ids, attribute_slices=slices, attrs=attrs,
                           attr_values=attr_values, segment_id_to_labels=segment_id_to_labels)


def _make_stub_dirs(root: Path):
    dirs = SimpleNamespace(datasets=root / "datasets", cache=root / "cache",
                           saved_states=root / "saved_states", pretrained=root / "pretrained")
    for d in vars(dirs).values():
        d.mkdir()
    return dirs


class _RecordingTracker:
    """Stands in for the wandb tracker, recording only what `finish` was told."""

    def __init__(self):
        self.exit_code = None

    def log_scalars(self, metrics, step, split=None):
        pass

    def log_images(self, images, step, split=None):
        pass

    def log_table(self, name, rows, step, split=None):
        pass

    def finish(self, exit_code):
        self.exit_code = exit_code


# Two epochs on batches of 4, appended to a trainer name.
TEST_TRAINER_OVERRIDES = ",epoch_count=2,batch_size=4,eval_batch_size=4,eval_count=2"


def _lstm_args_for(inputs, *, attribute=0, context_offsets=TEST_CONTEXT_OFFSETS,
                   input_types=("feats",), trainer="irap_gaim.seq_enh_lstm_trainer", seed=0,
                   trainer_overrides=TEST_TRAINER_OVERRIDES, resume=None,
                   allow_missing_positions=False):
    return make_lstm_experiment_args(
        output_dir=inputs.output_dir, attribute=attribute,
        metadata_dir=inputs.metadata_dir, context_offsets=context_offsets,
        allow_missing_positions=allow_missing_positions,
        lstm_options=LSTMOptions(input_types=input_types, hidden_dim=8, num_layers=2),
        trainer_str=trainer + trainer_overrides,
        main_metrics_str=IRAP_MAIN_METRIC, resume=resume,
        tracker=None, device="cpu", seed=seed)


def _raise_boom(*args, **kwargs):
    raise RuntimeError("boom")


def test_a_failed_lstm_training_is_not_reported_to_the_tracker_as_successful(tmp_path,
                                                                            monkeypatch):
    """`finish(exit_code=0)` in a `finally` would mark a crashed run clean in wandb."""
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    dirs = _make_stub_dirs(tmp_path)
    args = _lstm_args_for(inputs)

    tracker = _RecordingTracker()
    stub_experiment = SimpleNamespace(
        tracker=tracker, data={"train": []}, cpman=SimpleNamespace(),
        trainer=SimpleNamespace(train=_raise_boom))

    import vidlu.experiments.experiment as ve
    # The args' tracker string cannot name a test double.
    monkeypatch.setattr(ve, "make_tracker", lambda training_args, experiment_dir: tracker)
    monkeypatch.setattr(ve.TrainingExperiment, "from_args",
                        staticmethod(lambda *a, **kw: stub_experiment))
    with pytest.raises(RuntimeError, match="boom"):
        _train_lstm_experiment(args, dirs)
    assert tracker.exit_code not in (0, None)


def test_lstm_experiment_end_to_end(tmp_path, monkeypatch):
    import vidlu.experiments.experiment as ve

    tracker = _RecordingTracker()
    # The args' tracker string cannot name a test double.
    monkeypatch.setattr(ve, "make_tracker", lambda training_args, experiment_dir: tracker)
    seeds = []
    seed_rngs = ve.seed_rngs

    def record_and_seed_rngs(seed):
        seeds.append(seed)
        seed_rngs(seed)

    monkeypatch.setattr(ve, "seed_rngs", record_and_seed_rngs)
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    dirs = _make_stub_dirs(tmp_path)

    # All three sources, so the run covers the mapping form of `data` (and thus the
    # per-input encoders) rather than only the bare-tensor one.
    args = _lstm_args_for(inputs, input_types=("feats", "logits", "labels"), seed=3)
    result = _train_lstm_experiment(args, dirs)

    assert tracker.exit_code == 0
    # Without a seed, the RNGs are seeded with 0, so equal results of two runs with the same
    # seed would not show that the seed is used.
    assert seeds == [3]
    # The seed is part of the run ID, as for an experiment of `run.py train -s 3`.
    assert any(p.parent.parent.name == "0@3" for p in dirs.saved_states.rglob("perf.json"))
    assert set(result.best.split_to_metrics) == {"val", "test"}
    assert set(result.best.split_to_metrics["val"]) == {*get_irap_attribute_metric_names(), "n"}
    # A checkpoint was saved under the stub saved_states root.
    assert any(dirs.saved_states.rglob("model_state.pth"))
    # Checkpoints are ranked by the main metric, so the best one has the highest `perf`, which
    # is its main metric value.
    perfs = {p.parent.name: json.loads(p.read_text())
             for p in dirs.saved_states.rglob("perf.json")}
    assert perfs[result.best.checkpoint_name] == max(perfs.values())
    assert max(perfs.values()) == pytest.approx(
        result.best.split_to_metrics["val"][IRAP_MAIN_METRIC])
    assert result.last.checkpoint_name == result.per_epoch[-1]["checkpoint"]
    # The result names the segments that the metrics are over, for scoring the base model.
    dataset = _make_seq_enh_data(inputs)["val"]
    assert result.split_to_segment_ids["val"] == tuple(dataset.segment_ids)
    assert result.best.split_to_metrics["val"]["n"] == len(dataset) == 6


@pytest.mark.parametrize("trainer_name, weighting", [
    ("seq_enh_lstm_kacan_code_trainer", "inverse_frequency"),
    ("seq_enh_lstm_kacan_paper_trainer", "balanced_recall")])
def test_the_trainers_of_kacan_et_al_weight_the_classes(trainer_name, weighting):
    """Checks the weighting of the code (fixed) and of the paper (dynamic).
    `test_dynamic_weights.py` tests the weights of each weighting."""
    import vidlu_irap_gaim as irap_gaim
    from vidlu_irap_gaim.losses import ClassWeightedCrossEntropyLoss
    from vidlu_irap_gaim.training.dynamic_weights import SingleAttributeClassWeights

    config = getattr(irap_gaim, trainer_name)
    assert isinstance(config.loss, ClassWeightedCrossEntropyLoss)
    [class_weights_f] = [f for f in config.extension_fs
                         if getattr(f, "func", f) is SingleAttributeClassWeights]
    assert class_weights_f.keywords == dict(weighting=weighting)


THREE_EPOCH_TRAINER_OVERRIDES = ",epoch_count=3,batch_size=4,eval_batch_size=4,eval_count=3"


def _get_checkpoint_names(dirs) -> set[str]:
    return {p.parent.name for p in dirs.saved_states.rglob("perf.json")}


def test_every_epoch_is_evaluated_before_old_checkpoints_are_removed(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    dirs = _make_stub_dirs(tmp_path)
    result = _train_lstm_experiment(
        _lstm_args_for(inputs, trainer_overrides=THREE_EPOCH_TRAINER_OVERRIDES), dirs)

    assert [entry["num_epochs"] for entry in result.per_epoch] == [1, 2, 3]
    assert all(set(entry["splits"]) == {"val", "test"} for entry in result.per_epoch)
    # Afterwards only the best and the last checkpoint are kept.
    kept = _get_checkpoint_names(dirs)
    assert kept == {result.best.checkpoint_name, result.per_epoch[-1]["checkpoint"]}

    # A finished experiment reads the written evaluations instead of the deleted checkpoints.
    again = _train_lstm_experiment(
        _lstm_args_for(inputs, trainer_overrides=THREE_EPOCH_TRAINER_OVERRIDES, resume="?"),
        dirs)
    assert json.dumps(again.per_epoch) == json.dumps(result.per_epoch)  # NaN != NaN
    for evaluation, first_evaluation in ((again.best, result.best), (again.last, result.last)):
        assert json.dumps(dc.asdict(evaluation)) == json.dumps(dc.asdict(first_evaluation))


def test_an_experiment_without_a_checkpoint_of_every_epoch_has_no_per_epoch_metrics(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    dirs = _make_stub_dirs(tmp_path)
    args = _lstm_args_for(inputs, trainer_overrides=THREE_EPOCH_TRAINER_OVERRIDES)
    first = _train_lstm_experiment(args, dirs)
    # An experiment with only the best and the last checkpoint, without per-epoch evaluations.
    per_epoch_path, = dirs.saved_states.rglob(PER_EPOCH_METRICS_FILE_NAME)
    per_epoch_path.unlink()

    result = _train_lstm_experiment(dc.replace(args, resume="?"), dirs)

    assert result.per_epoch is None
    # The checkpoints are evaluated from their files, with the metrics of their per-epoch
    # evaluations.
    for evaluation, first_evaluation in ((result.best, first.best), (result.last, first.last)):
        assert evaluation.checkpoint_name == first_evaluation.checkpoint_name
        for split in ("val", "test"):
            metrics, first_metrics = (evaluation.split_to_metrics[split],
                                      first_evaluation.split_to_metrics[split])
            assert metrics["n"] == first_metrics["n"]
            assert metrics["mF1"] == pytest.approx(first_metrics["mF1"], nan_ok=True)
    assert result.best.split_to_metrics["val"]["n"] == 6


def test_written_per_epoch_metrics_of_other_checkpoints_are_rejected(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    dirs = _make_stub_dirs(tmp_path)
    args = _lstm_args_for(inputs, trainer_overrides=THREE_EPOCH_TRAINER_OVERRIDES)
    _train_lstm_experiment(args, dirs)
    per_epoch_path, = dirs.saved_states.rglob(PER_EPOCH_METRICS_FILE_NAME)
    per_epoch_path.write_text(json.dumps([dict(checkpoint="0_x", num_epochs=1, splits={})]))

    with pytest.raises(RuntimeError, match="earlier training"):
        _train_lstm_experiment(dc.replace(args, resume="?"), dirs)


def test_written_per_epoch_metrics_without_a_metric_are_rejected(tmp_path):
    """The reported metrics of the best and the last checkpoint are taken from them."""
    inputs = _write_synthetic_seq_enh_inputs(tmp_path)
    dirs = _make_stub_dirs(tmp_path)
    args = _lstm_args_for(inputs, trainer_overrides=THREE_EPOCH_TRAINER_OVERRIDES)
    _train_lstm_experiment(args, dirs)
    per_epoch_path, = dirs.saved_states.rglob(PER_EPOCH_METRICS_FILE_NAME)
    per_epoch = json.loads(per_epoch_path.read_text())
    for entry in per_epoch:
        del entry["splits"]["test"]["MRP90"]
    per_epoch_path.write_text(json.dumps(per_epoch))

    with pytest.raises(RuntimeError, match="test/MRP90"):
        _train_lstm_experiment(dc.replace(args, resume="?"), dirs)


def test_the_epoch_selected_on_test_is_the_first_with_the_best_test_mf1():
    def entry(name, val_mf1, test_mf1):
        return dict(checkpoint=name, splits=dict(val=dict(mF1=val_mf1), test=dict(mF1=test_mf1)))

    per_epoch = [entry("0", 0.9, 0.5), entry("1", 0.1, 0.7), entry("2", 0.2, 0.7)]
    assert select_epoch_on_test(per_epoch)["checkpoint"] == "1"


# Scoring the base model on the segments of sequential enhancement ################################


def test_the_base_model_is_scored_from_the_cached_logits_and_targets(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path, with_unlabeled_attribute=True)
    segment_ids = inputs.segment_ids[40:50]
    metrics = compute_base_metrics_on_segments(
        get_segment_output_dirs(inputs.output_dir), [0, 1], segment_ids)
    for attribute in (0, 1):
        start, end = inputs.attribute_slices[attribute]
        predictions = [int(np.load(inputs.logit_dir / f"{sid}.npy")[start:end].argmax())
                       for sid in segment_ids]
        targets = [inputs.segment_id_to_labels[sid][attribute] for sid in segment_ids]
        assert metrics[attribute]["n"] == 10
        assert metrics[attribute]["A"] == pytest.approx(
            np.mean(np.array(predictions) == np.array(targets)))
        assert set(metrics[attribute]) == {*get_irap_attribute_metric_names(), "n"}
    # Segments without a label for an attribute are not scored for it.
    assert compute_base_metrics_on_segments(
        get_segment_output_dirs(inputs.output_dir), [2], segment_ids)[2]["n"] == 0


def test_output_data_must_cover_the_base_data():
    def dataset(segment_ids, class_counts=(2, 3),
                context_window=ContextWindow.required((0, -1)), attrs=("a", "b")):
        attr_to_value_to_class_idx = {
            attr: {f"v{i}": i for i in range(class_count)}
            for attr, class_count in zip(attrs, class_counts)}
        return SimpleNamespace(info=dict(segment_ids=segment_ids, class_counts=class_counts,
                                         attr_to_value_to_class_idx=attr_to_value_to_class_idx,
                                         context_window=context_window,
                                         metadata_dir="metadata"))

    base = dict(train=dataset(["a", "b"]), val=dataset(["c"]), val_quick=dataset(["c"]))
    check_output_datasets_cover_base_datasets(
        dict(train=dataset(["a", "b", "x"]), val=dataset(["y", "c"]), test=dataset(["z"])), base)
    with pytest.raises(ValueError, match="1 of the 2 segments of the split 'train'"):
        check_output_datasets_cover_base_datasets(dict(train=dataset(["a"])), base)
    with pytest.raises(ValueError, match="class_counts"):
        check_output_datasets_cover_base_datasets(
            dict(train=dataset(["a", "b"], class_counts=(2,))), base)
    # Its targets would be of other attributes than the heads with the same numbers of classes.
    with pytest.raises(ValueError, match="attr_to_value_to_class_idx"):
        check_output_datasets_cover_base_datasets(
            dict(train=dataset(["a", "b"], attrs=("b", "a"))), base)
    with pytest.raises(ValueError, match="context_window"):
        check_output_datasets_cover_base_datasets(
            dict(train=dataset(["a", "b"],
                               context_window=ContextWindow.optional_except_zero((0, -1)))),
            base)
    with pytest.raises(ValueError, match="none of which"):
        check_output_datasets_cover_base_datasets(dict(other=dataset(["a"])), base)


def test_the_summary_path_depends_on_the_configuration_and_the_output_data(tmp_path):
    options = LSTMOptions(input_types=("logits",), hidden_dim=4, num_layers=1)
    configuration = SeqEnhConfiguration(name="small", lstm_trainer="t", lstm_options=options)
    path = get_seq_enh_summary_path(tmp_path, "2_2_0.619", configuration, None)
    assert path.parent == tmp_path / "seq_enh_2_2_0.619"
    assert path.name.startswith("small_") and path.suffix == ".json"
    assert path == get_seq_enh_summary_path(tmp_path, "2_2_0.619", configuration, None)
    other_paths = {
        get_seq_enh_summary_path(tmp_path, "2_2_0.619", configuration, "make_data()"),
        get_seq_enh_summary_path(tmp_path, "2_2_0.619",
                                 dc.replace(configuration, lstm_trainer="u"), None)}
    assert len({path, *other_paths}) == 3


# The whole pipeline on a stub base experiment ####################################################


class _MultiHeadModel(nn.Module):
    """A stand-in for the base classifier: features, and one head per attribute."""

    def __init__(self, class_counts, input_dim=3, feat_dim=4):
        super().__init__()
        self.features = nn.Linear(input_dim, feat_dim)
        self.heads = nn.ModuleList(nn.Linear(feat_dim, c) for c in class_counts)
        self.num_forward_calls = 0

    def forward(self, x, return_features=False):
        self.num_forward_calls += 1
        feats = self.features(x)
        logits = tuple(head(feats) for head in self.heads)
        return (logits, feats) if return_features else logits


CANONICAL_TEST_ATTRS = ("Number of lanes", "Lane width")


def _make_stub_base_experiment(inputs, experiment_dir: Path, *,
                               context_window=ContextWindow.required((0,))):
    """Makes a restored base experiment on the synthetic metadata, with random inputs and the
    targets of `inputs`. `context_window` describes the frames of its datasets, but each input
    is one random vector."""
    torch.manual_seed(0)
    class_counts = tuple(len(inputs.attr_values[a]) for a in inputs.attrs)
    splits = json.loads((inputs.metadata_dir / "splits.json").read_text())
    split_of = {sid: name for name, segment_ids in splits.items() for sid in segment_ids}
    segment_id_to_rgb = {sid: torch.randn(3) for sid in inputs.segment_ids}

    def make_dataset(segment_ids):
        records = [Record(rgb=segment_id_to_rgb[sid],
                          target=torch.tensor(inputs.segment_id_to_labels[sid]), segment_id=sid)
                   for sid in segment_ids]
        return VidluDataset(name="stub", data=records, info=dict(
            dataset_name="iRAP-BH", split=split_of[segment_ids[0]],
            segment_ids=segment_ids, metadata_dir=str(inputs.metadata_dir),
            class_counts=class_counts, context_window=context_window,
            attr_to_num_labeled={a: len(segment_ids) for a in inputs.attrs},
            attr_to_value_to_class_idx={a: {v: i for i, v in enumerate(inputs.attr_values[a])}
                                        for a in inputs.attrs}))

    return SimpleNamespace(
        data={name: make_dataset(segment_ids) for name, segment_ids in splits.items()},
        trainer=_StubTrainer(_MultiHeadModel(class_counts)),
        cpman=SimpleNamespace(saved=["0_1_0.500"], loaded_checkpoint_name="0_1_0.500",
                              experiment_dir=experiment_dir, experiment_name="base"),
        training_args=SimpleNamespace(seed=0, imports="", pre="", factory_version=2),
        segment_id_to_rgb=segment_id_to_rgb)


def _make_test_configuration():
    return SeqEnhConfiguration(
        name="test",
        lstm_trainer="irap_gaim.seq_enh_lstm_kacan_code_trainer" + TEST_TRAINER_OVERRIDES,
        lstm_options=LSTMOptions(input_types=("logits", "labels"), hidden_dim=4, num_layers=1),
        attribute_to_lstm_options={"Lane width": LSTMOptions(
            input_types=("feats", "logits", "labels"), hidden_dim=8, num_layers=2)},
        context_offsets=TEST_CONTEXT_OFFSETS)


def _compute_base_accuracy(exp, inputs, attribute, segment_ids):
    with torch.no_grad():
        logits = exp.trainer.model(
            torch.stack([exp.segment_id_to_rgb[sid] for sid in segment_ids]))[attribute]
    targets = torch.tensor([inputs.segment_id_to_labels[sid][attribute] for sid in segment_ids])
    return (logits.argmax(1) == targets).float().mean().item()


def test_the_pipeline_compares_the_base_model_and_sequential_enhancement(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path, attrs=CANONICAL_TEST_ATTRS)
    dirs = _make_stub_dirs(tmp_path)
    exp = _make_stub_base_experiment(inputs, tmp_path / "base_experiment")
    configuration = _make_test_configuration()

    summary = train_seq_enh(exp, configuration, dirs=dirs)

    # Both attributes, each with its own model, scored on the 6 val segments with a window.
    assert list(summary["attributes"]) == list(CANONICAL_TEST_ATTRS)
    assert summary["attributes"]["Lane width"]["lstm_options"]["hidden_dim"] == 8
    assert summary["attributes"]["Number of lanes"]["lstm_options"]["input_types"] == [
        "logits", "labels"]
    lstm_segment_ids = inputs.segment_ids[44:50]
    for attribute, name in enumerate(CANONICAL_TEST_ATTRS):
        val = summary["attributes"][name]["splits"]["val"]
        assert val["base"]["n"] == val["seq_enh"]["n"] == 6
        assert val["base"]["A"] == pytest.approx(
            _compute_base_accuracy(exp, inputs, attribute, lstm_segment_ids))
    averages = summary["averages"]["val"]
    for kind in ("base", "seq_enh", "seq_enh_last"):
        assert averages[kind]["num_attributes"] == 2
        assert {"amF1", "aA", "aMRP90"} <= set(averages[kind])
    assert averages["base"]["aA"] == pytest.approx(np.mean(
        [summary["attributes"][name]["splits"]["val"]["base"]["A"]
         for name in CANONICAL_TEST_ATTRS]))

    # The diagnostic: the best test mF1 over the epochs of each attribute, averaged.
    test_selected = summary["seq_enh_epoch_selected_on_test"]
    assert test_selected["attributes_without_per_epoch_metrics"] == []
    assert test_selected["test"]["num_attributes"] == 2
    assert test_selected["test"]["amF1"] == pytest.approx(np.mean(
        [max(e["splits"]["test"]["mF1"] for e in summary["attributes"][name]["per_epoch"])
         for name in CANONICAL_TEST_ATTRS]))
    assert test_selected["test"]["amF1"] >= summary["averages"]["test"]["seq_enh"]["amF1"]

    # The base model on its whole val split, as its own evaluation scores it.
    base_val = summary["base_on_base_splits"]["val"]
    assert (base_val["num_segments"], base_val["num_attributes"]) == (10, 2)
    assert base_val["aA"] == pytest.approx(np.mean(
        [_compute_base_accuracy(exp, inputs, a, inputs.segment_ids[40:50]) for a in (0, 1)]))

    summary_path = get_seq_enh_summary_path(tmp_path / "base_experiment", "0_1_0.500",
                                            configuration, None)
    written = json.loads(summary_path.read_text())
    assert written["averages"]["val"]["seq_enh"]["amF1"] == averages["seq_enh"]["amF1"]
    assert written["configuration"]["name"] == "test" and written["not_trained"] == []

    # A second run extracts nothing and trains nothing, and reports the same.
    exp.trainer.model.num_forward_calls = 0
    again = train_seq_enh(exp, configuration, dirs=dirs)
    assert exp.trainer.model.num_forward_calls == 0
    assert again["averages"]["val"]["seq_enh"]["amF1"] == averages["seq_enh"]["amF1"]


def test_a_run_of_some_attributes_writes_no_summary_file(tmp_path):
    inputs = _write_synthetic_seq_enh_inputs(tmp_path, attrs=CANONICAL_TEST_ATTRS)
    dirs = _make_stub_dirs(tmp_path)
    exp = _make_stub_base_experiment(inputs, tmp_path / "base_experiment")
    configuration = _make_test_configuration()

    summary = train_seq_enh(exp, configuration, attributes=["Lane width"], dirs=dirs)

    assert list(summary["attributes"]) == ["Lane width"]
    assert summary["not_trained"] == ["Number of lanes"]
    assert summary["averages"]["val"]["seq_enh"]["num_attributes"] == 1
    assert not get_seq_enh_summary_path(tmp_path / "base_experiment", "0_1_0.500",
                                        configuration, None).exists()
    with pytest.raises(ValueError, match="not among those of the configuration"):
        train_seq_enh(exp, dc.replace(configuration, attributes=("Lane width",)),
                      attributes=["Number of lanes"], dirs=dirs)


def _add_attribute_to_metadata_only(inputs, attribute: str):
    """Puts `attribute` first in `attribute_metadata.json`, but not in the outputs or the data,
    as the original iRAP-BH build and iRAP-Vietnam list attributes that their datasets leave
    out."""
    path = inputs.metadata_dir / "attribute_metadata.json"
    metadata = json.loads(path.read_text())
    attrs = [attribute, *metadata["attribute_to_idx"]]
    metadata["attribute_to_idx"] = {a: i for i, a in enumerate(attrs)}
    metadata["attribute_value_to_irap_number"][attribute] = {"x": 1, "y": 2}
    path.write_text(json.dumps(metadata))


def test_the_attributes_are_those_of_the_data_and_the_last_checkpoints_are_used_too(
        tmp_path, monkeypatch):
    import irap_evaluation as ie

    from vidlu_irap_gaim import prediction_files
    from vidlu_irap_gaim.seq import pipeline

    inputs = _write_synthetic_seq_enh_inputs(tmp_path, attrs=CANONICAL_TEST_ATTRS)
    _add_attribute_to_metadata_only(inputs, "Speed limit")
    dirs = _make_stub_dirs(tmp_path)
    exp = _make_stub_base_experiment(inputs, tmp_path / "base_experiment")
    configuration = _make_test_configuration()

    summary = train_seq_enh(exp, configuration, dirs=dirs)

    # The output cache has the attributes of the data, not those of the metadata.
    assert list(summary["attributes"]) == list(CANONICAL_TEST_ATTRS)
    assert read_output_attributes(summary["output_dir"]) == list(CANONICAL_TEST_ATTRS)
    # The last checkpoints are reported next to the best ones.
    for name in CANONICAL_TEST_ATTRS:
        attribute_summary = summary["attributes"][name]
        last_epoch = attribute_summary["per_epoch"][-1]
        assert attribute_summary["lstm_last_checkpoint"] == last_epoch["checkpoint"]
        for split in ("val", "test"):
            assert (attribute_summary["splits"][split]["seq_enh_last"]["mF1"]
                    == pytest.approx(last_epoch["splits"][split]["mF1"], nan_ok=True))
    for split in ("val", "test"):
        assert summary["averages"][split]["seq_enh_last"]["amF1"] == pytest.approx(np.nanmean(
            [summary["attributes"][name]["splits"][split]["seq_enh_last"]["mF1"]
             for name in CANONICAL_TEST_ATTRS]))

    base_model_info = ie.ModelInfo("base_last", training_splits=("train",),
                                   early_stopping_splits=(), seed=0, other_training_datasets=())
    monkeypatch.setattr(prediction_files, "make_model_info_from_experiment",
                        lambda exp, predicted_dataset, other_training_datasets: base_model_info)
    monkeypatch.setattr(pipeline, "make_output_datasets",
                        lambda exp, output_data, dirs: {s: exp.data[s] for s in ("val", "test")})
    split_to_path = write_seq_enh_predictions(
        exp, configuration, prediction_output_data="val_and_test", lstm_checkpoint="last",
        other_training_datasets=(), dirs=dirs)
    predictions = ie.read_predictions(split_to_path["val"])
    assert predictions.attributes == CANONICAL_TEST_ATTRS
    model = predictions.header.model
    configuration_id = (get_seq_enh_configuration_id(configuration, None)
                        + get_lstm_checkpoint_suffix("last"))
    assert model.method_name == f"base_last+{configuration_id}"
    assert model.details["seq_enh"]["configuration_id"] == configuration_id
    assert configuration_id.endswith("_last")
    assert model.early_stopping_splits == ()
    assert model.details["seq_enh"]["attribute_to_lstm_checkpoint"] == {
        name: summary["attributes"][name]["lstm_last_checkpoint"]
        for name in CANONICAL_TEST_ATTRS}


def _make_seq_enh_context_window(base_context_window, smoothing_window_offsets,
                                 allow_missing_positions=False):
    return make_seq_enh_context_window(
        base_context_window,
        make_smoothing_window(smoothing_window_offsets,
                              allow_missing_positions=allow_missing_positions))


def test_the_context_window_of_sequential_enhancement_reaches_the_base_frames():
    window = _make_seq_enh_context_window(ContextWindow.required((0, -1, -4)), range(-10, 11))
    assert window.offsets == window.required_offsets == tuple(range(10, -15, -1))
    assert window.in_split_offsets == tuple(range(10, -11, -1))
    assert _make_seq_enh_context_window(ContextWindow.required((0,)), (-4, -1, 0)) == (
        ContextWindow.required((0, -1, -4), in_split_offsets=(0, -1, -4)))


def test_the_optional_frames_of_the_base_model_stay_optional_outside_the_window():
    # The frame before a window segment is optional, unless it is inside the window.
    window = _make_seq_enh_context_window(ContextWindow.optional_except_zero((0, -1)), (-2, -1, 0))
    assert window.offsets == (0, -1, -2, -3)
    assert window.required_range == window.in_split_range == range(-2, 1)
    assert window.optional_offsets == (-3,)
    # The base model's required range holds around each window segment.
    window = _make_seq_enh_context_window(ContextWindow.required((0, -1)), (-2, -1, 0))
    assert window.required_range == range(-3, 1)
    assert window.in_split_range == range(-2, 1)


def test_a_smoothing_window_with_gaps_makes_its_whole_span_in_split():
    window = _make_seq_enh_context_window(ContextWindow.optional_except_zero((0, -1)), (-4, -1, 0))
    assert window.offsets == (0, -1, -2, -4, -5)
    assert window.in_split_offsets == (0, -1, -2, -4)
    assert window.optional_offsets == (-5,)


def test_with_missing_positions_only_the_base_frames_of_the_classified_segment_are_required():
    window = _make_seq_enh_context_window(ContextWindow.required((0, -1, -4)), range(-10, 11),
                                          allow_missing_positions=True)
    assert window.offsets == tuple(range(10, -15, -1))
    assert window.required_range == range(-4, 1)
    assert window.in_split_range == range(0)
    # An optional base model needs only the classified segment, so the prediction files are
    # scored on the full set.
    window = _make_seq_enh_context_window(ContextWindow.optional_except_zero((0, -1, -4)),
                                          range(-10, 11), allow_missing_positions=True)
    assert window.required_offsets == (0,)
    assert window.in_split_offsets == ()


def test_prediction_files_of_sequential_enhancement(tmp_path, monkeypatch):
    import irap_evaluation as ie

    from vidlu_irap_gaim import prediction_files
    from vidlu_irap_gaim.seq import pipeline

    inputs = _write_synthetic_seq_enh_inputs(tmp_path, attrs=CANONICAL_TEST_ATTRS)
    dirs = _make_stub_dirs(tmp_path)
    exp = _make_stub_base_experiment(inputs, tmp_path / "base_experiment")
    configuration = _make_test_configuration()
    with pytest.raises(RuntimeError, match="Run train_seq_enh"):
        write_seq_enh_predictions(exp, configuration, prediction_output_data="val_and_test",
                                  other_training_datasets=(), dirs=dirs)
    summary = train_seq_enh(exp, configuration, dirs=dirs)

    # The stub experiment has no training configuration to describe, and the prediction data
    # are its val and test datasets, as the outputs of a data factory string would be.
    base_model_info = ie.ModelInfo("base_best", training_splits=("train",),
                                   early_stopping_splits=("val",), seed=0,
                                   other_training_datasets=("LVD-1689M",))
    monkeypatch.setattr(prediction_files, "make_model_info_from_experiment",
                        lambda exp, predicted_dataset, other_training_datasets: base_model_info)
    monkeypatch.setattr(pipeline, "make_output_datasets",
                        lambda exp, output_data, dirs: {s: exp.data[s] for s in ("val", "test")})
    split_to_path = write_seq_enh_predictions(exp, configuration,
                                              prediction_output_data="val_and_test",
                                              other_training_datasets=("LVD-1689M",), dirs=dirs)
    # `method_name` names the files in the grammar of the paper, and the details keep the
    # configuration ID.
    method_name = "ViT-L-DINOv3-supBH-supVN-c0,-1,-4-SE(paper)"
    named_split_to_path = write_seq_enh_predictions(
        exp, configuration, prediction_output_data="val_and_test", method_name=method_name,
        other_training_datasets=("LVD-1689M",), output_dir=tmp_path / "named", dirs=dirs)
    assert named_split_to_path["val"].name == ie.make_prediction_file_name(method_name, 0, "val")
    named_model = ie.read_prediction_header(named_split_to_path["val"]).model
    assert named_model.method_name == method_name
    assert named_model.details["seq_enh"]["configuration_id"] == (
        get_seq_enh_configuration_id(configuration, None))
    # Only the name differs from the default.
    default_model = ie.read_prediction_header(split_to_path["val"]).model
    assert dc.replace(named_model, method_name=default_model.method_name,
                      details=None) == dc.replace(default_model, details=None)

    assert split_to_path["val"].parent == tmp_path / "base_experiment" / "seq_enh_0_1_0.500"
    predictions = ie.read_predictions(split_to_path["val"])
    header = predictions.header
    assert (header.dataset, header.split) == ("iRAP-BH", "val")
    # The base model reads only its own frame, so the frames read are those of the window.
    assert header.context_offsets == (0, -1, -4)
    assert header.in_split_offsets == (-4, -1, 0)
    assert "optional_context_offsets" not in header.model.details
    assert header.model.method_name == (
        f"base_best+{get_seq_enh_configuration_id(configuration, None)}")
    assert (header.model.training_splits, header.model.early_stopping_splits) == (
        ("train",), ("val",))
    assert header.model.other_training_datasets == ("LVD-1689M",)
    assert header.model.details["seq_enh"]["configuration"]["name"] == "test"
    assert predictions.attributes == CANONICAL_TEST_ATTRS
    assert predictions.segment_ids == tuple(inputs.segment_ids[44:50])
    # The predictions are those of the LSTMs that the summary scored.
    for attribute, name in enumerate(CANONICAL_TEST_ATTRS):
        targets = np.array([inputs.segment_id_to_labels[s][attribute]
                            for s in predictions.segment_ids])
        accuracy = (predictions.probs[name].argmax(1) == targets).mean()
        assert accuracy == pytest.approx(summary["attributes"][name]["splits"]["val"]["seq_enh"]["A"])

    # A base model that accepts missing context frames needs only the span of the window, and
    # reads the frame before each window segment if it exists. The window (-4, -1, 0) has gaps,
    # so its span -4..0 is in-split, with the frame at -2.
    padding_exp = _make_stub_base_experiment(
        inputs, tmp_path / "base_experiment",
        context_window=ContextWindow.optional_except_zero((0, -1)))
    split_to_path = write_seq_enh_predictions(padding_exp, configuration,
                                              prediction_output_data="val_and_test",
                                              other_training_datasets=(), dirs=dirs)
    header = ie.read_prediction_header(split_to_path["val"])
    assert header.context_offsets == (0, -1, -2, -4)
    assert header.model.details["optional_context_offsets"] == [-5]
    assert header.in_split_offsets == (-4, -2, -1, 0)
