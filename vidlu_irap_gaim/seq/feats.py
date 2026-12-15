import dataclasses as dc
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from vidlu.utils.path import create_file_atomic

# Names of the packed feature store inside a feature directory. The leading underscore keeps
# them out of the `<segment_id>.npy` namespace.
PACKED_FEATS_NAME = "_packed_feats.npy"
PACKED_INDEX_NAME = "_packed_feats_index.json"
# Where a logit directory records which columns belong to which attribute, so that the
# directory describes itself rather than relying on the reader to rebuild the layout.
ATTRIBUTE_SLICES_NAME = "attribute_slices.json"
# Where an output directory records the attributes of the base model's heads, in order (see
# `write_output_attributes`).
OUTPUT_ATTRIBUTES_NAME = "attributes.json"

# Logits are kept in full precision, so that metrics computed from them equal those of the
# model's own evaluation.
LOGIT_DTYPE = np.float32
LABEL_DTYPE = np.int16


@dc.dataclass(frozen=True)
class SegmentOutputDirs:
    """Where the per-segment outputs of a base model are stored, as one `<segment_id>.npy`
    per segment in each directory.

    Attributes:
        feats: The features.
        logits: The logits of all attributes, concatenated, with `ATTRIBUTE_SLICES_NAME`.
        labels: The targets of all attributes, with -1 for no label.
    """

    feats: Path
    logits: Path
    labels: Path

    @property
    def directories(self) -> tuple[Path, ...]:
        """The directories of all kinds of outputs."""
        return dc.astuple(self)


def get_segment_output_dirs(output_dir) -> SegmentOutputDirs:
    """Returns the directories of the outputs under `output_dir`."""
    output_dir = Path(output_dir)
    return SegmentOutputDirs(feats=output_dir / "feats", logits=output_dir / "logits",
                             labels=output_dir / "labels")

# Directories whose packed store this process has verified against the per-segment files.
# Verifying means globbing tens of thousands of files, and the sequential-enhancement pipeline
# opens each store once per attribute, so it is done once per directory. A function that writes
# per-segment files, e.g. `extract_features`, drops the directory (`mark_packed_store_stale`),
# which is the only way a store can go stale within a process.
_verified_pack_dirs: set[Path] = set()


def mark_packed_store_stale(feat_dir) -> None:
    """Make the next `pack_features` of `feat_dir` verify its packed store against the
    per-segment files. Call it before writing new per-segment files to `feat_dir`."""
    _verified_pack_dirs.discard(Path(feat_dir).resolve())


def pack_features(feat_dir) -> tuple[Path, Path]:
    """Pack per-segment `.npy` feature files into a single array and index file.

    Saves packed array to `_packed_feats.npy` and mapping to `_packed_feats_index.json`.
    If the packed array already exists and matches current segment IDs in `feat_dir`,
    returns existing paths without re-packing.

    Args:
        feat_dir: Directory containing individual `<segment_id>.npy` files.

    Returns:
        Tuple of `(packed_array_path, index_json_path)`.

    Raises:
        RuntimeError: If `feat_dir` contains no feature files or contains mixed dtypes.
    """
    feat_dir = Path(feat_dir)
    array_path, index_path = feat_dir / PACKED_FEATS_NAME, feat_dir / PACKED_INDEX_NAME
    if feat_dir.resolve() in _verified_pack_dirs and array_path.exists() and index_path.exists():
        return array_path, index_path
    # Unsorted; sorting is only needed if (re)packing. The packed store is excluded by its
    # leading underscore.
    paths = [p for p in feat_dir.glob("*.npy") if not p.name.startswith("_")]
    segment_ids = {p.stem for p in paths}  # already in hand from the glob, so nearly free
    if array_path.exists() and index_path.exists():
        try:
            with index_path.open() as f:
                index = json.load(f)
        except json.JSONDecodeError:
            index = None  # truncated by an interrupted write; rebuilt below
        if index is not None and set(index) == segment_ids:
            _verified_pack_dirs.add(feat_dir.resolve())
            return array_path, index_path

    paths = sorted(paths)
    if len(paths) == 0:
        raise RuntimeError(f"No per-segment feature files (`<segment_id>.npy`) in {feat_dir}.")

    first = np.load(paths[0]).reshape(-1)
    array = np.empty((len(paths), first.size), dtype=first.dtype)
    array[0] = first
    for i, path in enumerate(tqdm(paths[1:], desc="Packing features", unit="seg"), start=1):
        feats = np.load(path).reshape(-1)
        # Assigning into `array` would silently cast; a directory holding several dtypes means
        # features were extracted by runs that disagreed, so the pack cannot represent them.
        if feats.dtype != array.dtype:
            raise RuntimeError(
                f"{path.name} has dtype {feats.dtype}, but {paths[0].name} has {array.dtype}."
                f" The feature directory {feat_dir} mixes dtypes, so it was written by runs with"
                f" different `feat_dtype`. Delete it and extract again with one dtype.")
        array[i] = feats
    # Atomic writes: an interrupted save would otherwise leave a truncated file that later
    # runs read as valid.
    create_file_atomic(array_path, lambda f: np.save(f, array))
    index = {path.stem: i for i, path in enumerate(paths)}
    create_file_atomic(index_path, lambda f: json.dump(index, f), mode="w")
    _verified_pack_dirs.add(feat_dir.resolve())
    return array_path, index_path


def _dataset_segment_ids(dataset) -> list[str] | None:
    """Per-index segment IDs of `dataset` without loading any examples, or None.

    Uses `dataset.info["segment_ids"]`, which `IRAPDataset` exposes in index
    order and which survives example-mapping wrappers. Returns None when the
    info entry is absent or its length does not match (e.g. after subsetting),
    in which case segment IDs must be read from the examples themselves.
    """
    info = getattr(dataset, "info", None)
    # Look up only this key: converting the whole info mapping would force
    # evaluation of unrelated lazy entries.
    segment_ids = None if info is None else info.get("segment_ids")
    if segment_ids is None or len(segment_ids) != len(dataset):
        return None
    return list(segment_ids)


def iter_prepared_model_inputs(trainer, dataset, *, batch_size: int):
    """Yields `(batch, x)` for the batches of `dataset`, in order: the collated batch, and the
    model input as the supervised steps of vidlu pass it to the model, on the trainer's device.

    The model's mode and gradient tracking are left to the caller: a `torch.no_grad()` here
    would stay in effect in the caller while the generator is suspended.
    """
    from vidlu.training.steps import _unify_sup_batch, untag

    data_loader = trainer.get_data_loader(dataset, batch_size=batch_size, shuffle=False,
                                          drop_last=False)
    for batch in data_loader:
        yield batch, untag(_unify_sup_batch(trainer.prepare_batch(batch))[0])


def extract_features(trainer, dataset, output_dirs: SegmentOutputDirs, *,
                     feat_dtype: str = "float16", skip_existing: bool = True,
                     desc: str | None = None) -> dict:
    """Runs the model over `dataset` and saves the per-segment outputs and targets to
    `output_dirs`.

    The targets are saved with the outputs, so that what is trained on them has the labels of
    `dataset`.

    Args:
        trainer: Vidlu trainer instance containing model and data loader configuration.
        dataset: Dataset yielding examples with model inputs, 'target' (the class indices of
            all attributes, -1 for no label) and 'segment_id'.
        output_dirs: Where the features, logits and targets are saved.
        feat_dtype: Data type of the saved features ('float16' or 'float32'). The logits are
            `LOGIT_DTYPE` and the targets `LABEL_DTYPE`.
        skip_existing: If True, skips segments that already have every output.
        desc: Optional progress bar description.

    Returns:
        Dictionary with count of saved and skipped segments.
    """
    if feat_dtype not in ("float16", "float32"):
        raise ValueError(f"feat_dtype must be 'float16' or 'float32', got {feat_dtype!r}.")
    directories = output_dirs.directories
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    # One listing per directory rather than a file query per segment and directory.
    directory_segment_ids = ([{p.stem for p in directory.glob("*.npy")}
                              for directory in directories] if skip_existing else [])

    def is_complete(sid: str) -> bool:
        """Returns whether every output already existed for `sid`.

        All are required, so a directory that lacks one kind of output is completed rather
        than left half-populated.
        """
        return all(sid in existing_ids for existing_ids in directory_segment_ids)

    num_skipped = 0
    check_per_example = skip_existing  # False once the dataset is prefiltered below
    if skip_existing and (segment_ids := _dataset_segment_ids(dataset)) is not None:
        missing_indices = [i for i, sid in enumerate(segment_ids) if not is_complete(sid)]
        num_skipped = len(dataset) - len(missing_indices)
        if len(missing_indices) == 0:
            return dict(saved=0, skipped=num_skipped)
        if num_skipped > 0:
            dataset = dataset[missing_indices]
        check_per_example = False

    # New per-segment files are about to be written, so an existing packed store is stale.
    for directory in directories:
        mark_packed_store_stale(directory)

    trainer.model.eval()
    progress = tqdm(total=len(dataset), desc=desc, unit="seg", disable=desc is None,
                    smoothing=0.05)
    num_saved = 0
    attribute_slices_are_written = False
    with torch.no_grad(), progress:
        for batch, x in iter_prepared_model_inputs(trainer, dataset,
                                                   batch_size=trainer.eval_batch_size or 32):
            try:
                per_attribute_logits, feats = trainer.model(x, return_features=True)
            except TypeError as e:
                raise RuntimeError(
                    "The model must support return_features=True for feature export.") from e
            feats = feats.detach().cpu().numpy().astype(np.dtype(feat_dtype))
            logits = torch.cat([a.detach().float() for a in per_attribute_logits], dim=1)
            logits = logits.cpu().numpy().astype(LOGIT_DTYPE)
            # Written from the shapes actually saved, so the index cannot describe a
            # layout other than the one in the files.
            if not attribute_slices_are_written:
                _write_attribute_slices(output_dirs.logits, per_attribute_logits)
                attribute_slices_are_written = True
            labels = torch.as_tensor(batch["target"]).reshape(len(feats), -1).cpu().numpy()
            if labels.shape[1] != len(per_attribute_logits):
                raise RuntimeError(
                    f"The targets have {labels.shape[1]} attributes, but the model has"
                    f" {len(per_attribute_logits)} heads.")
            labels = labels.astype(LABEL_DTYPE)
            segment_ids_in_batch = batch["segment_id"]
            for i, sid in enumerate(segment_ids_in_batch):
                if check_per_example and is_complete(sid):
                    num_skipped += 1
                    continue
                for directory, array in ((output_dirs.feats, feats),
                                         (output_dirs.logits, logits),
                                         (output_dirs.labels, labels)):
                    np.save(directory / f"{sid}.npy", array[i])
                num_saved += 1
            progress.update(len(segment_ids_in_batch))
    return dict(saved=num_saved, skipped=num_skipped)


def _write_attribute_slices(logit_dir: Path, per_attribute_logits) -> None:
    """Records the `[start, end)` column range of each attribute in the packed logits."""
    slices, start = [], 0
    for logits in per_attribute_logits:
        end = start + int(logits.shape[1])
        slices.append([start, end])
        start = end
    path = logit_dir / ATTRIBUTE_SLICES_NAME
    content = json.dumps(slices)
    if path.exists() and path.read_text() == content:
        return
    create_file_atomic(path, lambda f: f.write(content), mode="w")


def read_attribute_slices(logit_dir) -> list[tuple[int, int]]:
    """The `[start, end)` column range of each attribute in a logit directory."""
    path = Path(logit_dir) / ATTRIBUTE_SLICES_NAME
    if not path.exists():
        raise RuntimeError(
            f"{path} is missing, so the columns of the packed logits cannot be assigned to"
            f" attributes. It is written by `extract_features(..., logit_dir=...)`; extract"
            f" again with a `logit_dir`.")
    with path.open() as f:
        return [(int(start), int(end)) for start, end in json.load(f)]


def write_output_attributes(output_dir, attributes: Sequence[str],
                            class_counts: Sequence[int]) -> None:
    """Records the attributes of the base model's heads in `output_dir`, or checks the recorded
    ones, so that the outputs describe which attribute each column is.

    The file is written only if it is absent, so that processes that share an output directory
    do not write it concurrently.

    Args:
        output_dir: The directory of the outputs (`get_segment_output_dirs`).
        attributes: The attributes of the heads of the base model, in order: those of the data
            that it was trained on (`info["attr_to_value_to_class_idx"]`).
        class_counts: The number of classes of each attribute.

    Raises:
        RuntimeError: If other attributes are recorded, or if the logits have heads with other
            numbers of classes (`ATTRIBUTE_SLICES_NAME`), e.g. of attributes in another order.
    """
    attributes = list(attributes)
    logit_dir = get_segment_output_dirs(output_dir).logits
    if (logit_dir / ATTRIBUTE_SLICES_NAME).exists():
        head_class_counts = [end - start for start, end in read_attribute_slices(logit_dir)]
        if head_class_counts != list(class_counts):
            raise RuntimeError(
                f"The logits in {logit_dir} have heads with {head_class_counts} classes, but the"
                f" attributes {attributes} have {list(class_counts)}. The outputs were extracted"
                f" from a model with other attributes.")
    path = Path(output_dir) / OUTPUT_ATTRIBUTES_NAME
    if path.exists():
        if (recorded := json.loads(path.read_text())) != attributes:
            raise RuntimeError(f"{path} has the attributes {recorded}, not {attributes}.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    create_file_atomic(path, lambda f: json.dump(attributes, f), mode="w")


def write_data_output_attributes(output_dir, dataset_info) -> None:
    """Records the attributes of the data of the base model (`dataset_info`), which are those of
    its heads, in `output_dir`, or checks the recorded ones (`write_output_attributes`)."""
    write_output_attributes(output_dir, dataset_info["attr_to_value_to_class_idx"],
                            dataset_info["class_counts"])


def read_output_attributes(output_dir) -> list[str]:
    """Returns the attributes of the base model's heads that `write_output_attributes` recorded
    in `output_dir`, in order."""
    path = Path(output_dir) / OUTPUT_ATTRIBUTES_NAME
    if not path.exists():
        raise RuntimeError(
            f"{path} is missing, so the columns of the outputs cannot be assigned to attributes."
            f" `write_output_attributes` writes it with the attributes of the base model's"
            f" heads.")
    return json.loads(path.read_text())


def export_feats(exp, split: str = "train", output_dir: str = "OUTPUTS",
                 feat_dtype: str = "float16"):
    """Exports per-segment base-model outputs and targets for a dataset split.

    Args:
        exp: Vidlu experiment instance (`e` in test run mode).
        split: Split name or prefix in `exp.data` to export.
        output_dir: Directory whose subdirectories `get_segment_output_dirs` names. The
            attributes of the split's data are recorded in it (`write_data_output_attributes`).
        feat_dtype: Data type of the saved features ('float16' or 'float32').

    Returns:
        Dictionary containing output directory and export statistics.
    """
    dataset = next((ds for name, ds in exp.data.items() if name.startswith(split)), None)
    if dataset is None:
        raise RuntimeError(f"No dataset starting with '{split}' found in experiment data.")
    result = extract_features(exp.trainer, dataset, get_segment_output_dirs(output_dir),
                              feat_dtype=feat_dtype, desc=f"Extracting outputs ({split})")
    write_data_output_attributes(output_dir, dataset.info)
    return dict(saved_to=str(output_dir), **result)
