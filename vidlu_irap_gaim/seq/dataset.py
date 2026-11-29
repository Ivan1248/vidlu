import dataclasses as dc
from pathlib import Path
from typing import Protocol, Sequence

import json
import numpy as np
import torch

from irap_data import Dataset, IGNORE_LABEL_INDEX, load_attribute_metadata
from irap_data.metadata import index_road_sequences

from .feats import get_segment_output_dirs, pack_features, read_attribute_slices

# The base-model outputs that a sequence can carry.
INPUT_TYPES = ("feats", "logits", "labels")


def _load_json(p: str | Path):
    with open(p, "r") as f:
        return json.load(f)


def resolve_attribute_index(attribute: int | str, ordered_attrs: list[str]) -> int:
    """The index of an attribute given by index or by name."""
    if isinstance(attribute, int):
        return attribute
    if attribute not in ordered_attrs:
        raise ValueError(f"Unknown attribute {attribute!r}. Available: {', '.join(ordered_attrs)}.")
    return ordered_attrs.index(attribute)


class DataSource(Protocol):
    """
    Abstract protocol for data sources.
    Retrieves data for a sequence of context IDs.
    """

    def get_sequence(self, context_ids: list[str]) -> torch.Tensor: ...


class PackedSegmentArray:
    """One row per segment, memory-mapped from a directory's packed store.

    The store is memory-mapped, so several dataloader workers (and the datasets of all
    attributes) share one copy through the page cache instead of reopening per-segment files
    for every example.
    """

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        array_path, index_path = pack_features(self.directory)
        self.array = np.load(array_path, mmap_mode="r")
        with open(index_path) as f:
            self.segment_id_to_row = json.load(f)

    @property
    def dim(self) -> int:
        return int(self.array.shape[1])

    def has(self, segment_id: str) -> bool:
        return segment_id in self.segment_id_to_row

    def rows(self, segment_ids: list[str], columns: slice | None = None) -> np.ndarray:
        """The rows of `segment_ids`, in order; `columns` selects part of each row."""
        # An explicit integer dtype, since `np.array([])` is a float array, which cannot index.
        indices = np.array([self.segment_id_to_row[sid] for sid in segment_ids], dtype=np.intp)
        return self.array[indices] if columns is None else self.array[indices, columns]


class FeatDataSource:
    """Feature vectors of the base model, from a feature directory's packed store."""

    def __init__(self, store: PackedSegmentArray):
        self.store = store

    @property
    def feat_dim(self) -> int:
        return self.store.dim

    def has_features(self, segment_id: str) -> bool:
        return self.store.has(segment_id)

    def get_sequence(self, context_ids: list[str]) -> torch.Tensor:
        # Expected shape: (S, D)
        return torch.from_numpy(self.store.rows(context_ids).astype(np.float32))


class LogitDataSource:
    """The base model's logits for one attribute, from a logit directory's packed store.

    The counterpart of the original implementation's `LogitDataAccess`: what the
    sequence carries at each position is the per-segment classifier's *output*, which
    is what sequential enhancement refines. Ground truth enters only as the target.
    """

    def __init__(self, store: PackedSegmentArray, columns: slice):
        self.store = store
        self.columns = columns

    def has_features(self, segment_id: str) -> bool:
        return self.store.has(segment_id)

    def get_sequence(self, context_ids: list[str]) -> torch.Tensor:
        # Expected shape: (S, n_classes)
        return torch.from_numpy(self.store.rows(context_ids, self.columns).astype(np.float32))


class LabelDataSource:
    """The base model's predicted class for one attribute, per segment of the sequence.

    The original implementation's `LabelDataAccess`, which reads `y_pred`. Derived from
    the stored logits rather than stored separately, so the two cannot disagree; and
    being a prediction it is always in `[0, num_classes)`, so the embedding needs no row
    for a missing value.
    """

    def __init__(self, store: PackedSegmentArray, columns: slice):
        self.logits = LogitDataSource(store, columns)

    def has_features(self, segment_id: str) -> bool:
        return self.logits.has_features(segment_id)

    def get_sequence(self, context_ids: list[str]) -> torch.Tensor:
        # (S, 1), matching the (B, S, D) shape the encoders concatenate along.
        return self.logits.get_sequence(context_ids).argmax(dim=-1, keepdim=True)


def validate_context_offsets(context_offsets: Sequence[int]) -> list[int]:
    """Checks a smoothing window and returns it as a list.

    The window must contain the target (offset 0) and run forwards in time. The order
    is not cosmetic -- an LSTM reads the sequence in the order given -- so a
    non-increasing tuple is rejected rather than sorted: silently reinterpreting a
    configured `(0, -1, -4)` as `(-4, -1, 0)` would change what an existing command does
    without saying so.
    """
    offsets = list(context_offsets)
    if 0 not in offsets:
        raise ValueError(
            f"context_offsets={tuple(offsets)} does not contain 0, so the segment being"
            f" classified is not in its own context window.")
    if any(b <= a for a, b in zip(offsets, offsets[1:])):
        raise ValueError(
            f"context_offsets={tuple(offsets)} is not strictly increasing. The sequence is"
            f" fed to the model in this order, so it has to run forwards in time; write it"
            f" as {tuple(sorted(offsets))}.")
    return offsets


class SeqEnhDataset(Dataset):
    """Sequential enhancement dataset for temporal smoothing over segment feature sequences.

    Returns samples containing:
      - `data`: Input sequence tensor of shape `(sequence_length, feature_dim)` or dict of sources.
      - `target`: Ground-truth scalar class label of the classified segment.
      - `segment_id`: Identifier of the classified segment.
    """

    subsets = ("train", "val", "test")

    def __init__(
        self,
        subset: str,
        *,
        data_sources: dict[str, DataSource],
        segment_id_list: list[str],
        seq_index: dict[str, tuple[str, int]],
        road_to_seq: dict[str, list[str]],
        context_offsets: Sequence[int],
        targets: Sequence[int],
        class_count: int,
        feat_dim: int | None = None,
    ) -> None:
        context_offsets = validate_context_offsets(context_offsets)
        if len(targets) != len(segment_id_list):
            raise ValueError(f"There are {len(targets)} targets for {len(segment_id_list)}"
                             f" segments.")
        # One copy each, shared with `info`.
        self.segment_ids = list(segment_id_list)
        self.targets = list(targets)
        super().__init__(subset=subset,
                         info=dict(problem="classification", class_count=class_count,
                                   feat_dim=feat_dim,
                                   # Where the classified segment sits in the sequence. The
                                   # model reads its local context there, so it is published
                                   # rather than left to be guessed from the sequence length.
                                   classified_index=context_offsets.index(0),
                                   # The classified segments and their class indices, in
                                   # example order.
                                   segment_ids=self.segment_ids, targets=self.targets))
        self.data_sources = data_sources
        self.seq_index = seq_index
        self.road_to_seq = road_to_seq
        self.context_offsets = list(context_offsets)

    def __len__(self) -> int:
        return len(self.segment_ids)

    def get_example(self, idx: int) -> dict:
        sid = self.segment_ids[idx]
        road_id, pos = self.seq_index[sid]
        seq = self.road_to_seq[road_id]

        # Checked here, not only in `make_seq_enh_data`: a negative `pos + off` is a valid
        # Python index, so directly constructed datasets would silently wrap to the end of the
        # road instead of erroring.
        positions = [pos + off for off in self.context_offsets]
        if min(positions) < 0 or max(positions) >= len(seq):
            raise IndexError(
                f"Context {positions} of segment {sid!r} (position {pos} of road {road_id!r},"
                f" length {len(seq)}) falls outside the road sequence.")
        ids = [seq[p] for p in positions]

        input_data = {name: source.get_sequence(ids) for name, source in self.data_sources.items()}
        if len(input_data) == 1:
            (input_data,) = input_data.values()

        return dict(data=input_data, target=torch.tensor(self.targets[idx], dtype=torch.int64),
                    segment_id=sid)


DEFAULT_CONTEXT_OFFSETS = tuple(range(-10, 11))


@dc.dataclass(frozen=True)
class _SeqEnhInputs:
    """The base model's outputs for one attribute and the metadata that windows are built from
    (`_load_seq_enh_inputs`)."""

    output_dir: Path
    metadata_dir: Path
    attribute_index: int
    attribute_name: str
    class_count: int
    feat_dim: int | None
    data_sources: dict[str, DataSource]
    label_store: PackedSegmentArray
    road_to_seq: dict[str, list[str]]
    seq_index: dict[str, tuple[str, int]]
    splits: dict[str, list[str]]


def _resolve_metadata_dir(metadata_dir: str | Path | None,
                          irap_home: str | Path | None) -> Path:
    if metadata_dir is None:
        import os

        home = Path(irap_home) if irap_home is not None else Path(os.environ.get("IRAP_HOME", ""))
        if home == Path(""):
            raise RuntimeError(
                "make_seq_enh_data: metadata_dir is not set and neither is irap_home or the"
                " IRAP_HOME environment variable. Pass metadata_dir explicitly (for releases"
                " other than IRAP-BH it differs from the default"
                " $IRAP_HOME/IRAP_BIH_METADATA; IRAP-Vietnam colocates metadata with the"
                " dataset directory).")
        metadata_dir = home / "IRAP_BIH_METADATA"
    return Path(metadata_dir)


def _load_seq_enh_inputs(output_dir: str | Path, attribute: int | str,
                         metadata_dir: Path, input_types: Sequence[str]) -> _SeqEnhInputs:
    """Opens the base model's outputs of `input_types` for an attribute, and loads the road
    sequences and the splits."""
    if unknown := [t for t in input_types if t not in INPUT_TYPES]:
        raise ValueError(f"Unknown input_types {unknown}; known: {list(INPUT_TYPES)}.")
    output_dirs = get_segment_output_dirs(output_dir)
    road_to_seq = _load_json(metadata_dir / "road_id_to_segment_id_sequence.json")
    ordered_attrs, _ = load_attribute_metadata(metadata_dir)
    attribute_index = resolve_attribute_index(attribute, ordered_attrs)
    # The same indexing as for the evaluation sets of irap-eval.
    seq_index = index_road_sequences(road_to_seq)

    # One memory-mapped store of each kind, shared by all splits, which differ only in their
    # segments.
    label_store = PackedSegmentArray(output_dirs.labels)
    attribute_slices = read_attribute_slices(output_dirs.logits)
    # The heads, the saved targets and the attribute names are matched by position, so they
    # have to describe the same attributes.
    if not len(attribute_slices) == label_store.dim == len(ordered_attrs):
        raise RuntimeError(
            f"The outputs in {Path(output_dir)} have logits of {len(attribute_slices)}"
            f" attributes and targets of {label_store.dim}, but the metadata in {metadata_dir}"
            f" has {len(ordered_attrs)} attributes. The outputs were extracted from a model or"
            f" a dataset built for different attribute metadata.")
    columns = slice(*attribute_slices[attribute_index])
    class_count = columns.stop - columns.start

    data_sources: dict[str, DataSource] = {}
    if "feats" in input_types:
        data_sources["feats"] = FeatDataSource(PackedSegmentArray(output_dirs.feats))
    if "logits" in input_types or "labels" in input_types:
        logit_store = PackedSegmentArray(output_dirs.logits)
    if "logits" in input_types:
        data_sources["logits"] = LogitDataSource(logit_store, columns)
    if "labels" in input_types:
        data_sources["labels"] = LabelDataSource(logit_store, columns)
    feat_dim = None if "feats" not in data_sources else data_sources["feats"].feat_dim

    return _SeqEnhInputs(
        output_dir=Path(output_dir), metadata_dir=metadata_dir, attribute_index=attribute_index,
        attribute_name=ordered_attrs[attribute_index], class_count=class_count,
        feat_dim=feat_dim, data_sources=data_sources, label_store=label_store,
        road_to_seq=road_to_seq, seq_index=seq_index,
        splits=_load_json(metadata_dir / "splits.json"))


def _make_split_dataset(inputs: _SeqEnhInputs, split: str, context_offsets: list[int], *,
                        require_labeled_target: bool) -> SeqEnhDataset:
    """Makes the sequential enhancement dataset of a split (see `make_seq_enh_data`). With
    `require_labeled_target=False`, it also has the segments whose target is unlabeled.

    Raises:
        RuntimeError: If a target is not a class of the attribute, or no segment of a non-empty
            split is left.
    """
    split_segment_ids = inputs.splits[split]
    valid_ids, targets = [], []
    # A window whose segments span splits would let a val/test segment be refined using
    # the base model's predictions on its *training* neighbours, which are optimistically
    # accurate. The original implementation requires one split per window, and so does this.
    split_ids = set(split_segment_ids)
    ids_with_outputs = [sid for sid in split_segment_ids if inputs.label_store.has(sid)]
    targets_with_outputs = inputs.label_store.rows(
        ids_with_outputs,
        slice(inputs.attribute_index, inputs.attribute_index + 1))[:, 0].tolist()
    # Segments are dropped silently one by one, so the reasons are counted and
    # reported when a subset ends up empty.
    reason_to_num_dropped = dict(no_outputs=len(split_segment_ids) - len(ids_with_outputs),
                                 target_attribute_unlabeled=0,
                                 not_in_road_sequence=0, context_out_of_range=0,
                                 context_outside_split=0, missing_features=0)
    for sid, target in zip(ids_with_outputs, targets_with_outputs):
        if target == IGNORE_LABEL_INDEX:
            if require_labeled_target:
                reason_to_num_dropped["target_attribute_unlabeled"] += 1
                continue
        elif not 0 <= target < inputs.class_count:
            raise RuntimeError(
                f"Segment {sid!r} has the target {target} for {inputs.attribute_name!r}, but the"
                f" base model's head has {inputs.class_count} classes. The outputs in"
                f" {inputs.output_dir} were extracted from a model and a dataset with"
                f" different classes.")
        if sid not in inputs.seq_index:
            reason_to_num_dropped["not_in_road_sequence"] += 1
            continue
        road_id, idx = inputs.seq_index[sid]
        seq = inputs.road_to_seq[road_id]
        indices = [idx + off for off in context_offsets]
        if min(indices) < 0 or max(indices) >= len(seq):
            reason_to_num_dropped["context_out_of_range"] += 1
            continue

        context_ids = [seq[i] for i in indices]
        if not all(cid in split_ids for cid in context_ids):
            reason_to_num_dropped["context_outside_split"] += 1
            continue

        if not all(source.has_features(cid)
                   for source in inputs.data_sources.values() for cid in context_ids):
            reason_to_num_dropped["missing_features"] += 1
            continue

        valid_ids.append(sid)
        targets.append(target)

    if len(valid_ids) == 0 and len(split_segment_ids) > 0:
        raise RuntimeError(
            f"All {len(split_segment_ids)} segments of the split {split!r} were dropped for the"
            f" attribute {inputs.attribute_name!r} (index {inputs.attribute_index}). Dropped per"
            f" reason: " + ", ".join(f"{k}={v}" for k, v in reason_to_num_dropped.items())
            + f". metadata_dir={inputs.metadata_dir}, output_dir={inputs.output_dir},"
            f" context_offsets={tuple(context_offsets)}.")

    return SeqEnhDataset(
        subset=split,
        data_sources=inputs.data_sources,
        segment_id_list=valid_ids,
        seq_index=inputs.seq_index,
        road_to_seq=inputs.road_to_seq,
        context_offsets=context_offsets,
        targets=targets,
        class_count=inputs.class_count,
        feat_dim=inputs.feat_dim,
    )


def make_seq_enh_data(
    *,
    output_dir: str | Path,
    attribute: int | str,
    context_offsets: Sequence[int] = DEFAULT_CONTEXT_OFFSETS,
    metadata_dir: str | Path | None = None,
    irap_home: str | Path | None = None,
    input_types: Sequence[str] = ("feats",),
):
    """Constructs sequential enhancement train, val, and test datasets for an attribute.

    Every input the sequence carries is an *output* of the base per-segment classifier –
    its features, its logits, or the class it predicted – which is what this stage
    refines. Ground truth enters only as the target, for the classified segment, which is
    saved with the outputs (`extract_features`).

    A segment of a split is an example if its target is labeled and every segment of its
    window is in the same split and has outputs.

    Args:
        output_dir: Directory of the base model's per-segment outputs and targets, as
            `extract_features` writes them to `get_segment_output_dirs(output_dir)`.
        attribute: Attribute index (int) or attribute name (str).
        context_offsets: Offsets, in segments along the road, of the smoothing window
            around the classified segment. Must contain 0 and be strictly increasing.
            Defaults to a symmetric window of radius 10. Unrelated to the frame context
            the base model itself sees: features are per segment.
        metadata_dir: Explicit path to metadata directory, for the splits, the road
            sequences and the attribute names.
        irap_home: Optional IRAP home directory for locating metadata.
        input_types: Input modalities to load, any of `INPUT_TYPES`.
            More than one makes each example's `data` a mapping keyed by input type, and a
            single one yields a bare tensor.

    Returns:
        Dictionary mapping split names ('train', 'val', 'test') to `SeqEnhDataset` instances.
    """
    context_offsets = validate_context_offsets(context_offsets)
    inputs = _load_seq_enh_inputs(output_dir, attribute,
                                  _resolve_metadata_dir(metadata_dir, irap_home), input_types)
    return {split: _make_split_dataset(inputs, split, context_offsets,
                                       require_labeled_target=True)
            for split in ("train", "val", "test")}


def make_seq_enh_prediction_data(
    *,
    output_dir: str | Path,
    attribute: int | str,
    splits: Sequence[str],
    context_offsets: Sequence[int],
    metadata_dir: str | Path,
    input_types: Sequence[str],
) -> dict[str, SeqEnhDataset]:
    """Makes the datasets of the segments of `splits` that a sequential enhancement model of an
    attribute can predict: those of `make_seq_enh_data`, and also those with an unlabeled
    target (`IGNORE_LABEL_INDEX`).

    Args:
        output_dir, attribute, context_offsets, metadata_dir, input_types: See
            `make_seq_enh_data`. The outputs may be of other datasets than those that the model
            was trained on, e.g. with the segments that lack a label of an attribute.
        splits: Splits of `splits.json`.

    Returns:
        Split -> its `SeqEnhDataset`.
    """
    context_offsets = validate_context_offsets(context_offsets)
    inputs = _load_seq_enh_inputs(output_dir, attribute, Path(metadata_dir), input_types)
    return {split: _make_split_dataset(inputs, split, context_offsets,
                                       require_labeled_target=False)
            for split in splits}
