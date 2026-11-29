import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from irap_data import ContextWindow, make_irap_data
from irap_data.metadata import MetaFiles, compute_class_occurrence_counts
from vidlu_irap_gaim.training.dynamic_weights import DynamicBalancedRecallWeights
from vidlu_irap_gaim.training.semisup import (
    multi_attribute_kl_div_ll,
    make_semisup_data,
    make_labeled_subset_data,
    make_pseudo_labeled_data,
    PseudoLabeledDataset,
)

ATTRS = ("A", "B")
IRAP_CODES = {"A": [10, 20], "B": [30, 40, 50]}
NUM_TRAIN = 10


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def make_tiny_irap_data(root: Path, *, context_window=ContextWindow.required((0,))):
    """iRAP splits of tiny images on one road: `NUM_TRAIN` train segments with varied labels,
    one val and one test segment, and three `unlabeled_train` segments, in this order."""
    splits = {"train": [f"T{i}" for i in range(NUM_TRAIN)], "val": ["V0"], "test": ["S0"],
              "unlabeled_train": ["U0", "U1", "U2"]}
    road = [sid for ids in splits.values() for sid in ids]
    labeled = splits["train"] + splits["val"] + splits["test"]
    data_dir, meta_dir = root / "DATA", root / "DATA_METADATA"
    for sid in road:
        path = data_dir / "images" / f"{sid}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.zeros((12, 16, 3), dtype=np.uint8))
    _write_json(meta_dir / MetaFiles.ATTRIBUTE_METADATA, {
        "attribute_to_idx": {a: i for i, a in enumerate(ATTRS)},
        "attribute_value_to_irap_number": {a: {f"val_{c}": c for c in IRAP_CODES[a]}
                                           for a in ATTRS}})
    _write_json(meta_dir / MetaFiles.SEGMENT_ID_TO_DATA_PATHS,
                {sid: {"rgb": f"images/{sid}.png"} for sid in road})
    _write_json(meta_dir / MetaFiles.SEGMENT_ID_TO_ROAD_DATA, {
        sid: {"required_attributes": {a: codes[i % len(codes)] for a, codes in IRAP_CODES.items()}}
        for i, sid in enumerate(labeled)})
    _write_json(meta_dir / MetaFiles.ROAD_ID_TO_SEGMENT_ID_SEQUENCE, {"road0": road})
    _write_json(meta_dir / MetaFiles.SPLITS, splits)
    return make_irap_data(dataset_dir=data_dir, metadata_dir=meta_dir,
                          context_window=context_window, input_dim_rgb=(16, 12, 3))


@pytest.fixture
def base_data(tmp_path):
    return make_tiny_irap_data(tmp_path)


def _segment_ids(dataset) -> list[str]:
    return [example["segment_id"] for example in dataset]


def test_multi_attribute_kl_div_ll():
    # Create fake logits for 2 attributes, batch size 3
    # Perfect match should yield 0 loss
    p1 = torch.randn(3, 5)
    p2 = torch.randn(3, 4)

    # Target logits same as predictions
    loss = multi_attribute_kl_div_ll((p1, p2), (p1, p2))
    assert torch.isclose(loss, torch.tensor(0.0))

    # Mismatch should yield positive loss
    t1 = torch.randn(3, 5)
    t2 = torch.randn(3, 4)
    loss_mismatch = multi_attribute_kl_div_ll((p1, p2), (t1, t2))
    assert loss_mismatch > 0

    # Test reduction='none'
    loss_none = multi_attribute_kl_div_ll((p1, p2), (t1, t2), reduction="none")
    assert loss_none.shape == (3,)


@pytest.mark.parametrize("shuffle", [True, False])
def test_synthetic_split_is_the_earlier_permute_and_split(base_data, shuffle):
    """The split before `restrict_to_segments`, so earlier splits and the pseudo-label files
    aligned to them by index stay valid."""
    data = make_semisup_data(base_data, labeled_ratio=0.25, seed=42, shuffle=shuffle,
                             prefer_real_unlabeled=False)

    train = base_data["train"]
    earlier_l, earlier_u = (train.permute(seed=42) if shuffle else train).split(ratio=0.25)
    assert _segment_ids(data["train"]) == _segment_ids(earlier_l)
    assert _segment_ids(data["train_u"]) == _segment_ids(earlier_u)
    assert len(data["train"]) == round(0.25 * NUM_TRAIN)


def test_synthetic_split_infos_describe_their_examples(base_data):
    data = make_semisup_data(base_data, labeled_ratio=0.3, prefer_real_unlabeled=False)

    for name in ("train", "train_u"):
        assert list(data[name].info.segment_ids) == _segment_ids(data[name])
    assert (sorted(data["train"].info.segment_ids + data["train_u"].info.segment_ids)
            == sorted(base_data["train"].info.segment_ids))
    assert data["val"] is base_data["val"]


def test_labeled_size_is_an_alternative_to_labeled_ratio(base_data):
    by_size = make_semisup_data(base_data, labeled_size=3, prefer_real_unlabeled=False)
    by_ratio = make_semisup_data(base_data, labeled_ratio=0.3, prefer_real_unlabeled=False)
    assert _segment_ids(by_size["train"]) == _segment_ids(by_ratio["train"])


@pytest.mark.parametrize("kwargs", [{}, dict(labeled_ratio=0.3, labeled_size=3)])
def test_synthetic_split_needs_exactly_one_size(base_data, kwargs):
    with pytest.raises(ValueError, match="Exactly one"):
        make_semisup_data(base_data, prefer_real_unlabeled=False, **kwargs)


def test_use_all_as_unlabeled_keeps_the_whole_train_split(base_data):
    data = make_semisup_data(base_data, labeled_ratio=0.3, use_all_as_unlabeled=True,
                             prefer_real_unlabeled=False)
    assert len(data["train"]) == 3
    assert data["train_u"] is base_data["train"]


def test_real_unlabeled_split_is_preferred(base_data):
    # When splits.json carries an `unlabeled_train` key (e.g. IRAP-Vietnam), it is `train_u`
    # and the labeled `train` split stays whole, ignoring labeled_ratio.
    data = make_semisup_data(base_data, labeled_ratio=0.1, seed=42)
    assert data["train"] is base_data["train"]
    assert data["train_u"] is base_data["unlabeled_train"]


@pytest.mark.parametrize("train_split_names", [["train"], None])
def test_dynamic_weights_take_priors_from_the_synthetic_split(base_data, train_split_names):
    """The subsets used to keep the info of the whole split, which the extension rejects."""
    data = make_semisup_data(base_data, labeled_ratio=0.3, prefer_real_unlabeled=False)
    extension = DynamicBalancedRecallWeights(attrs_to_include=ATTRS,
                                             train_split_names=train_split_names)

    datasets = extension._get_train_datasets(SimpleNamespace(data=data))

    assert list(datasets) == (["train"] if train_split_names else ["train", "train_u"])
    expected = compute_class_occurrence_counts(base_data["train"].info,
                                               data["train"].info.segment_ids)
    labeled_counts = compute_class_occurrence_counts(datasets["train"].info)
    assert all((labeled_counts[a] == expected[a]).all() for a in ATTRS)
    assert sum(labeled_counts["A"]) == 3


def _write_pseudo_labels(path, segment_ids, num_attrs=len(ATTRS)):
    """Pseudo-labels `[i, -1, ...]` for the i-th segment, in the format of
    `tools/generate_pseudo_labels.py`."""
    labels = np.full((len(segment_ids), num_attrs), -1, dtype=np.int16)
    labels[:, 0] = np.arange(len(segment_ids))
    np.savez_compressed(path, labels=labels, segment_ids=np.array(segment_ids, dtype=str))
    return path


def _labeled_only(base_data):
    """Without the real unlabeled split, so that `make_semisup_data` splits `train`."""
    return {k: v for k, v in base_data.items() if k != "unlabeled_train"}


def _make_offline_data(base_data, tmp_path):
    """`make_pseudo_labeled_data` with pseudo-labels for its `train_u`, and the segment IDs of
    `train_u`."""
    split_data = make_semisup_data(_labeled_only(base_data), labeled_ratio=0.3, seed=42)
    unlabeled_ids = list(split_data["train_u"].info.segment_ids)
    npz_path = _write_pseudo_labels(tmp_path / "pseudo_labels.npz", unlabeled_ids)
    data = make_pseudo_labeled_data(_labeled_only(base_data), labeled_ratio=0.3,
                                    pseudo_labels_path=npz_path, seed=42)
    return data, unlabeled_ids


def test_make_pseudo_labeled_data(base_data, tmp_path):
    data, unlabeled_ids = _make_offline_data(base_data, tmp_path)

    assert set(data) == {"train", "train_u", "val", "test"}
    assert len(data["train"]) == len(data["train"].info.segment_ids) == 3
    train_u = data["train_u"]
    assert isinstance(train_u, PseudoLabeledDataset)
    # The info of the unlabeled split, which the pseudo-labels are matched against.
    assert list(train_u.info.segment_ids) == unlabeled_ids == _segment_ids(train_u)
    # The pseudo-target replaces the target of the record.
    assert [ex["target"].tolist() for ex in train_u] == [[i, -1] for i in range(7)]


def test_pseudo_labels_of_other_segments_are_rejected(base_data, tmp_path):
    other_split = make_semisup_data(_labeled_only(base_data), labeled_ratio=0.3, seed=1)
    npz_path = _write_pseudo_labels(tmp_path / "pseudo_labels.npz",
                                    list(other_split["train_u"].info.segment_ids))
    with pytest.raises(ValueError, match="other segments"):
        make_pseudo_labeled_data(_labeled_only(base_data), labeled_ratio=0.3,
                                 pseudo_labels_path=npz_path, seed=42)


def test_pseudo_labels_without_segment_ids_are_rejected(base_data, tmp_path):
    npz_path = tmp_path / "pseudo_labels.npz"
    np.savez_compressed(npz_path, labels=np.zeros((7, 2), dtype=np.int16))
    with pytest.raises(ValueError, match="no segment_ids"):
        make_pseudo_labeled_data(_labeled_only(base_data), labeled_ratio=0.3,
                                 pseudo_labels_path=npz_path)


def test_offline_data_goes_through_the_training_data_preparation(base_data, tmp_path):
    """What `run.py train` does with the data of the offline pseudo-label trainer: preparation,
    jitter mapping and a zipped training batch, which `SupervisedStep` concatenates."""
    from vidlu.data.utils.data_loaders import auto_data_loader
    from vidlu.factories.factories import get_default_data_prep, prepare_dataset
    from vidlu.training.steps import _unify_sup_batch

    data, _ = _make_offline_data(base_data, tmp_path)

    prepared = {name: prepare_dataset(ds.map(lambda r: r))
                for name, ds in get_default_data_prep(dict(data), cache_dir=None).items()}
    loader = auto_data_loader(prepared["train"], prepared["train_u"], batch_size=2,
                              drop_last=True, shuffle=False, num_workers=0)
    batch = _unify_sup_batch(next(iter(loader)))

    assert batch["target"].shape == (4, len(ATTRS))
    assert batch["target"][2:].tolist() == [[0, -1], [1, -1]]


@pytest.mark.parametrize("config_name", [
    "irap_semisup_trainer", "irap_semisup_trainer_ph20", "irap_semisup_trainer_ph3",
    "irap_pseudo_label_trainer", "irap_pseudo_label_offline_trainer"])
def test_semisup_trainers_take_priors_from_train_only(config_name):
    from vidlu_irap_gaim.training import configs

    dynamic_weights_fs = [f for f in getattr(configs, config_name)["extension_fs"]
                          if getattr(f, "func", f) is DynamicBalancedRecallWeights]
    assert [f.keywords for f in dynamic_weights_fs] == [{"train_split_names": ["train"]}]


@pytest.mark.parametrize("has_real_unlabeled, data_kwargs", [
    (False, dict(labeled_size=2, seed=7)), (False, dict(labeled_ratio=0.3, shuffle=False)),
    (True, dict(labeled_ratio=0.3))])
def test_labeled_subset_data_is_the_labeled_part_of_semisup_data(base_data, has_real_unlabeled,
                                                                 data_kwargs):
    data = base_data if has_real_unlabeled else _labeled_only(base_data)
    semisup = make_semisup_data(data, **data_kwargs)
    labeled = make_labeled_subset_data(data, **data_kwargs)

    assert list(labeled) == ["train", "unlabeled", "val", "test"]
    assert _segment_ids(labeled["train"]) == _segment_ids(semisup["train"])
    assert _segment_ids(labeled["unlabeled"]) == _segment_ids(semisup["train_u"])


class _ConstantLogitsModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias_a = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
        self.bias_b = torch.nn.Parameter(torch.tensor([0.0, 2.0, 0.0]))

    def forward(self, x):
        batch_size = x.shape[0]
        return self.bias_a.expand(batch_size, -1), self.bias_b.expand(batch_size, -1)


def test_pseudo_labels_of_the_teacher_data_fit_the_pseudo_labeled_data(base_data, tmp_path):
    """The offline pipeline: the generate phase labels the `unlabeled` split of the teacher's
    data, and the student's data takes the pseudo-labels for its `train_u`."""
    from vidlu_irap_gaim.tools.generate_pseudo_labels import run_pipeline

    teacher_data = make_labeled_subset_data(_labeled_only(base_data), labeled_ratio=0.3)
    experiment = SimpleNamespace(trainer=SimpleNamespace(model=_ConstantLogitsModel()),
                                 data=teacher_data)
    npz_path = tmp_path / "pseudo_labels.npz"
    run_pipeline(experiment, output=npz_path, kept_fraction=0.2)

    student_data = make_pseudo_labeled_data(_labeled_only(base_data), labeled_ratio=0.3,
                                            pseudo_labels_path=npz_path)

    targets = [ex["target"].tolist() for ex in student_data["train_u"]]
    # ceil(0.2 * 7) = 2 of the 7 unlabeled examples, all predicted as the same classes.
    assert targets == [[0, 1]] * 2 + [[-1, -1]] * 5
