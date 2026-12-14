import dataclasses as dc
from pathlib import Path
from typing import Callable, Iterable, Mapping, Protocol, Sequence

import json
import numpy as np
import torch

from irap_data import (BH_DATASET_NAME, ContextWindow, Dataset, IGNORE_LABEL_INDEX,
                       get_default_dataset_dir, get_segment_ids_around, get_split_group,
                       get_split_group_segment_ids)
from irap_data.metadata import compute_segment_context_ids, index_road_sequences

from .feats import (get_segment_output_dirs, pack_features, read_attribute_slices,
                    read_output_attributes)
from .missing_positions import gather_rows_with_missing_positions

# The base-model outputs that a sequence can carry.
INPUT_TYPES = ("feats", "logits", "labels")


def _load_json(p: str | Path):
    with open(p, "r") as f:
        return json.load(f)


def load_splits(metadata_dir: str | Path) -> dict[str, list[str]]:
    """Loads `splits.json` of `metadata_dir`: split name -> segment IDs."""
    return _load_json(Path(metadata_dir) / "splits.json")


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

    def has_outputs(self, segment_id: str) -> bool: ...

    def get_sequence(self, context_ids: Sequence[str | None]) -> torch.Tensor:
        """Returns the `(S, D)` float32 inputs of the segments `context_ids`, with a missing
        position (see `missing_positions`) for each None."""
        ...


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

    def has_outputs(self, segment_id: str) -> bool:
        return self.store.has(segment_id)

    def get_sequence(self, context_ids: Sequence[str | None]) -> torch.Tensor:
        return gather_rows_with_missing_positions(self.store.rows, context_ids)  # (S, D)


class LogitDataSource:
    """The base model's logits for one attribute, from a logit directory's packed store.

    The counterpart of the original implementation's `LogitDataAccess`: what the
    sequence carries at each position is the per-segment classifier's *output*, which
    is what sequential enhancement refines. Ground truth enters only as the target.
    """

    def __init__(self, store: PackedSegmentArray, columns: slice):
        self.store = store
        self.columns = columns

    def has_outputs(self, segment_id: str) -> bool:
        return self.store.has(segment_id)

    def get_sequence(self, context_ids: Sequence[str | None]) -> torch.Tensor:
        return gather_rows_with_missing_positions(  # (S, n_classes)
            lambda segment_ids: self.store.rows(segment_ids, self.columns), context_ids)


class LabelDataSource:
    """The base model's predicted class for one attribute, per segment of the sequence.

    The original implementation's `LabelDataAccess`, which reads `y_pred`. Derived from
    the stored logits rather than stored separately, so the two cannot disagree; and
    being a prediction it is always in `[0, num_classes)`, so the embedding needs no row
    for a missing value. The class index is a float32 value, so that a missing position can be
    NaN, as in the other input types.
    """

    def __init__(self, store: PackedSegmentArray, columns: slice):
        self.logits = LogitDataSource(store, columns)

    def has_outputs(self, segment_id: str) -> bool:
        return self.logits.has_outputs(segment_id)

    def get_sequence(self, context_ids: Sequence[str | None]) -> torch.Tensor:
        logits = self.logits.get_sequence(context_ids)
        # (S, 1), matching the (B, S, D) shape the encoders concatenate along.
        return torch.where(logits.isnan().all(dim=-1, keepdim=True), torch.nan,
                           logits.argmax(dim=-1, keepdim=True).float())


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
        A missing position of the window has only NaN values (see `missing_positions`).
      - `target`: Ground-truth scalar class label of the classified segment.
      - `segment_id`: Identifier of the classified segment.

    Args:
        example_context_ids: The segments of the window of each classified segment, at the
            offsets `context_offsets`, with None at missing positions.
        allow_missing_positions: Whether `example_context_ids` may have missing positions.
            Published in `info`, for the model.
    """

    subsets = ("train", "val", "test")

    def __init__(
        self,
        subset: str,
        *,
        data_sources: dict[str, DataSource],
        segment_id_list: list[str],
        example_context_ids: Sequence[tuple[str | None, ...]],
        context_offsets: Sequence[int],
        targets: Sequence[int],
        class_count: int,
        allow_missing_positions: bool,
        feat_dim: int | None = None,
    ) -> None:
        context_offsets = validate_context_offsets(context_offsets)
        classified_index = context_offsets.index(0)
        if not len(targets) == len(example_context_ids) == len(segment_id_list):
            raise ValueError(f"There are {len(targets)} targets and {len(example_context_ids)}"
                             f" windows for {len(segment_id_list)} segments.")
        for sid, ids in zip(segment_id_list, example_context_ids):
            if len(ids) != len(context_offsets) or ids[classified_index] != sid:
                raise ValueError(f"The window {ids} of the segment {sid!r} does not have its"
                                 f" segments at the offsets {tuple(context_offsets)}.")
            if not allow_missing_positions and None in ids:
                raise ValueError(f"The window {ids} of the segment {sid!r} has missing positions,"
                                 f" but allow_missing_positions=False.")
        # One copy each, shared with `info`.
        self.segment_ids = list(segment_id_list)
        self.targets = list(targets)
        super().__init__(subset=subset,
                         info=dict(problem="classification", class_count=class_count,
                                   feat_dim=feat_dim,
                                   # Where the classified segment sits in the sequence. The
                                   # model reads its local context there, so it is published
                                   # rather than left to be guessed from the sequence length.
                                   classified_index=classified_index,
                                   allow_missing_positions=allow_missing_positions,
                                   # The classified segments and their class indices, in
                                   # example order.
                                   segment_ids=self.segment_ids, targets=self.targets))
        self.data_sources = data_sources
        self.example_context_ids = list(example_context_ids)

    def __len__(self) -> int:
        return len(self.segment_ids)

    def get_example(self, idx: int) -> dict:
        sid, ids = self.segment_ids[idx], self.example_context_ids[idx]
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
    split_to_segment_ids: dict[str, list[str]]


def _load_seq_enh_inputs(output_dir: str | Path, attribute: int | str,
                         metadata_dir: Path, input_types: Sequence[str]) -> _SeqEnhInputs:
    """Opens the base model's outputs of `input_types` for an attribute, and loads the road
    sequences and the splits."""
    if unknown := [t for t in input_types if t not in INPUT_TYPES]:
        raise ValueError(f"Unknown input_types {unknown}; known: {list(INPUT_TYPES)}.")
    output_dirs = get_segment_output_dirs(output_dir)
    road_to_seq = _load_json(metadata_dir / "road_id_to_segment_id_sequence.json")
    ordered_attrs = read_output_attributes(output_dir)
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
            f" attributes and targets of {label_store.dim}, but {len(ordered_attrs)} attributes"
            f" are recorded with them. The outputs were extracted from a model or a dataset"
            f" with other attributes.")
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
        split_to_segment_ids=load_splits(metadata_dir))


def check_split_groups_have_outputs(split_to_segment_ids: Mapping[str, Sequence[str]],
                                    checked_splits: Iterable[str],
                                    has_outputs: Callable[[str], bool]) -> None:
    """Checks that every split with segments in the split group (`irap_data.get_split_group`)
    of each of `checked_splits` has a segment with outputs.

    The windows of a split read the outputs of its split group, e.g. on iRAP-Vietnam those of
    the unlabeled frames between the labeled segments of 'val', which are in 'unlabeled_val'.
    Without the outputs of a split of the group, its segments would silently be missing
    positions or make their windows incomplete. A segment may lack outputs for other reasons,
    e.g. the context window of the base model, so only a split without any is an error.

    Args:
        split_to_segment_ids: The segments of each split, as in `splits.json`.
        has_outputs: Whether a segment has outputs.

    Raises:
        RuntimeError: If a split of a group has segments but none of them has outputs.
    """
    for split in checked_splits:
        for group_split in get_split_group(split):
            segment_ids = split_to_segment_ids.get(group_split, ())
            if len(segment_ids) > 0 and not any(has_outputs(sid) for sid in segment_ids):
                raise RuntimeError(
                    f"None of the {len(segment_ids)} segments of the split {group_split!r} has"
                    f" base-model outputs, but the windows of the split {split!r} read them."
                    f" Extract outputs for it too, e.g. with an `output_data` that has the split"
                    f" {group_split!r}.")


def make_smoothing_window(context_offsets: Sequence[int], *,
                          allow_missing_positions: bool) -> ContextWindow:
    """Returns the context window of a sequential enhancement model with the offsets
    `context_offsets`, for `irap_data.metadata.compute_segment_context_ids` and, combined with
    the window of the base model, for prediction files (see `make_seq_enh_context_window`).

    A position of the window is available if its segment is in the split group of the classified
    segment and has outputs. Without missing positions, every position in the span of the offsets
    is required and in-split, and with them, only the classified segment, at offset 0, is
    required, and nothing is in-split.
    """
    return (ContextWindow.optional_except_zero(context_offsets) if allow_missing_positions
            else ContextWindow.required(context_offsets, in_split_offsets=context_offsets))


def _count_missing_positions(road_to_seq: Mapping[str, Sequence[str]],
                             seq_index: Mapping[str, tuple[str, int]],
                             segment_ids: Iterable[str], window: ContextWindow,
                             split_group_segment_ids: set[str],
                             available_segment_ids: set[str]) -> dict[str, int]:
    """Counts the positions of the windows of `segment_ids`, which are in road sequences, that
    are missing, per reason, among those that `window` reads or requires."""
    offsets = sorted(set(window.offsets) | set(window.required_range))
    reason_to_num_missing = dict(outside_road=0, outside_split_group=0, no_outputs=0)
    for segment_id in segment_ids:
        for context_id in get_segment_ids_around(road_to_seq, seq_index, segment_id, offsets):
            if context_id is None:
                reason_to_num_missing["outside_road"] += 1
            elif context_id not in split_group_segment_ids:
                reason_to_num_missing["outside_split_group"] += 1
            elif context_id not in available_segment_ids:
                reason_to_num_missing["no_outputs"] += 1
    return reason_to_num_missing


def _format_counts(name_to_count: Mapping[str, int]) -> str:
    return ", ".join(f"{name}={count}" for name, count in name_to_count.items())


def _make_split_dataset(inputs: _SeqEnhInputs, split: str, context_offsets: list[int], *,
                        allow_missing_positions: bool,
                        require_labeled_target: bool) -> SeqEnhDataset:
    """Makes the sequential enhancement dataset of a split (see `make_seq_enh_data`). With
    `require_labeled_target=False`, it also has the segments whose target is unlabeled.

    Prints the number of examples, and of dropped segments and missing positions per reason.

    Raises:
        RuntimeError: If a split of the split group has no outputs (see
            `check_split_groups_have_outputs`), a target is not a class of the attribute, or no
            segment of a non-empty split is left.
    """
    check_split_groups_have_outputs(inputs.split_to_segment_ids, [split], inputs.label_store.has)
    split_segment_ids = inputs.split_to_segment_ids[split]
    ids_with_outputs = [sid for sid in split_segment_ids if inputs.label_store.has(sid)]
    targets_with_outputs = inputs.label_store.rows(
        ids_with_outputs,
        slice(inputs.attribute_index, inputs.attribute_index + 1))[:, 0].tolist()
    # Segments are dropped silently one by one, so the reasons are counted and reported.
    reason_to_num_dropped = dict(no_outputs=len(split_segment_ids) - len(ids_with_outputs),
                                 target_attribute_unlabeled=0, not_in_road_sequence=0)
    candidate_id_to_target = {}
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
        candidate_id_to_target[sid] = target

    # A window that reads segments of other splits would let a val/test segment be refined using
    # the base model's predictions on its *training* neighbours, which are optimistically
    # accurate. The original implementation requires one split per window. Here a window reads
    # only the split group, whose unlabeled split has the frames between the labeled segments.
    split_group_segment_ids = get_split_group_segment_ids(inputs.split_to_segment_ids, split)
    available_segment_ids = {
        sid for sid in split_group_segment_ids
        if all(source.has_outputs(sid) for source in inputs.data_sources.values())}
    window = make_smoothing_window(context_offsets,
                                   allow_missing_positions=allow_missing_positions)
    # In the order of `candidate_id_to_target`.
    segment_id_to_context_ids = compute_segment_context_ids(
        inputs.road_to_seq, candidate_id_to_target, window, available_segment_ids,
        sequence_index=inputs.seq_index)
    reason_to_num_dropped["incomplete_window"] = (len(candidate_id_to_target)
                                                  - len(segment_id_to_context_ids))

    def count_missing_positions(segment_ids):
        return _format_counts(_count_missing_positions(
            inputs.road_to_seq, inputs.seq_index, segment_ids, window, split_group_segment_ids,
            available_segment_ids))

    if len(segment_id_to_context_ids) == 0 and len(split_segment_ids) > 0:
        raise RuntimeError(
            f"All {len(split_segment_ids)} segments of the split {split!r} were dropped for the"
            f" attribute {inputs.attribute_name!r} (index {inputs.attribute_index}). Dropped per"
            f" reason: {_format_counts(reason_to_num_dropped)}. Missing positions of the"
            f" incomplete windows per reason: {count_missing_positions(candidate_id_to_target)}."
            f" metadata_dir={inputs.metadata_dir}, output_dir={inputs.output_dir},"
            f" context_offsets={tuple(context_offsets)}.")
    print(f"Sequential enhancement data of {inputs.attribute_name!r} on {split!r}:"
          f" {len(segment_id_to_context_ids)} of the {len(split_segment_ids)} segments; dropped"
          f" per reason: {_format_counts(reason_to_num_dropped)}.")
    if allow_missing_positions:
        print(f"  Missing positions of the examples per reason:"
              f" {count_missing_positions(segment_id_to_context_ids)}.")

    return SeqEnhDataset(
        subset=split,
        data_sources=inputs.data_sources,
        segment_id_list=list(segment_id_to_context_ids),
        example_context_ids=list(segment_id_to_context_ids.values()),
        context_offsets=context_offsets,
        targets=[candidate_id_to_target[sid] for sid in segment_id_to_context_ids],
        class_count=inputs.class_count,
        allow_missing_positions=allow_missing_positions,
        feat_dim=inputs.feat_dim,
    )


def make_seq_enh_data(
    *,
    output_dir: str | Path,
    attribute: int | str,
    context_offsets: Sequence[int] = DEFAULT_CONTEXT_OFFSETS,
    metadata_dir: str | Path | None = None,
    input_types: Sequence[str] = ("feats",),
    allow_missing_positions: bool = False,
):
    """Constructs sequential enhancement train, val, and test datasets for an attribute.

    Every input the sequence carries is an *output* of the base per-segment classifier –
    its features, its logits, or the class it predicted – which is what this stage
    refines. Ground truth enters only as the target, for the classified segment, which is
    saved with the outputs (`extract_features`).

    A segment of a split is an example if its target is labeled, it has outputs, and its window
    is complete. A position of a window is available if its segment is in the split group of
    the classified segment (`irap_data.get_split_group`: the split and its unlabeled split) and
    has outputs (see `make_smoothing_window`). Without `allow_missing_positions`, a window is
    complete if every position in the span of `context_offsets` is available. With it, the
    window needs only the classified segment, and its other unavailable positions are missing
    positions (see `missing_positions`), which the model has to accept.

    Args:
        output_dir: Directory of the base model's per-segment outputs and targets, as
            `extract_features` writes them to `get_segment_output_dirs(output_dir)`, and of the
            attributes of its heads (`write_output_attributes`).
        attribute: Attribute index (int) in the recorded attributes, or attribute name (str).
        context_offsets: Offsets, in segments along the road, of the smoothing window
            around the classified segment. Must contain 0 and be strictly increasing.
            Defaults to a symmetric window of radius 10. Unrelated to the frame context
            the base model itself sees: features are per segment.
        metadata_dir: Explicit path to metadata directory, for the splits and the road
            sequences. Defaults to the directory of iRAP-BH, so it must be given for other
            datasets.
        input_types: Input modalities to load, any of `INPUT_TYPES`.
            More than one makes each example's `data` a mapping keyed by input type, and a
            single one yields a bare tensor.
        allow_missing_positions: Whether windows may have missing positions.

    Returns:
        Dictionary mapping split names ('train', 'val', 'test') to `SeqEnhDataset` instances.
    """
    context_offsets = validate_context_offsets(context_offsets)
    if metadata_dir is None:
        metadata_dir = get_default_dataset_dir(BH_DATASET_NAME)
    inputs = _load_seq_enh_inputs(output_dir, attribute, Path(metadata_dir), input_types)
    return {split: _make_split_dataset(inputs, split, context_offsets,
                                       allow_missing_positions=allow_missing_positions,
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
    allow_missing_positions: bool,
) -> dict[str, SeqEnhDataset]:
    """Makes the datasets of the segments of `splits` that a sequential enhancement model of an
    attribute can predict: those of `make_seq_enh_data`, and also those with an unlabeled
    target (`IGNORE_LABEL_INDEX`).

    Args:
        output_dir, attribute, context_offsets, metadata_dir, input_types,
        allow_missing_positions: See `make_seq_enh_data`. The outputs may be of other datasets
            than those that the model was trained on, e.g. with the segments that lack a label
            of an attribute.
        splits: Splits of `splits.json`.

    Returns:
        Split -> its `SeqEnhDataset`.
    """
    context_offsets = validate_context_offsets(context_offsets)
    inputs = _load_seq_enh_inputs(output_dir, attribute, Path(metadata_dir), input_types)
    return {split: _make_split_dataset(inputs, split, context_offsets,
                                       allow_missing_positions=allow_missing_positions,
                                       require_labeled_target=False)
            for split in splits}
