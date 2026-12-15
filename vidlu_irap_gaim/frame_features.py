"""Frame features computed once, without augmentation, for training only the heads of a model on
a fixed backbone, as DINOv3's linear evaluation does.

`extract_frame_features` caches the pooled features of each frame that the windows of an
experiment's data read, one per segment, computed by the frame encoder of the experiment's model
in evaluation mode. `make_frame_feature_data` makes datasets whose input is the stack of the
cached features of the frames of each window, with a missing frame (`irap_data.missing_frames`)
where the window has one, so that a model with an encoder of precomputed features treats missing
frames as the model with the backbone does.
"""

import json
import typing as T
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from irap_data import Dataset
from vidlu.data import Record

from .models.encoders import FrameEncoder
from .seq.dataset import PackedSegmentArray
from .seq.feats import iter_prepared_model_inputs, mark_packed_store_stale, pack_features
from .seq.missing_positions import gather_rows_with_missing_positions
from .seq.pipeline import OUTPUT_CACHE_PROVENANCE_FILE_NAME, make_output_cache_dir

# Part of the cache key and of the provenance of a frame feature cache directory.
FRAME_FEATURE_CACHE_FORMAT_VERSION = 1
# The directory of a frame feature cache directory with one `<segment_id>.npy` per frame and
# their packed store (`seq.feats.pack_features`).
FRAME_FEATURE_DIR_NAME = "frame_feats"


def get_irap_dataset(dataset):
    """Return the `irap_data.IRAPDataset` that `dataset` is derived from by transformations that
    keep its examples, e.g. a preparation or a `restrict_to_segments`.

    Raises:
        TypeError: If `dataset` is not derived from one `IRAPDataset`, e.g. if it is a join.
    """
    from irap_data import IRAPDataset

    source = dataset
    while not isinstance(source, IRAPDataset):
        source = getattr(source, "data", None)
        if not hasattr(source, "info"):
            raise TypeError(f"{getattr(dataset, 'identifier', dataset)!r} is not derived from"
                            f" one IRAPDataset.")
    return source


def _get_window_segment_ids(dataset_info) -> tuple[list[str], dict[str, tuple[str | None, ...]]]:
    """Return the segments of the examples of a dataset with the `info` of an
    `irap_data.IRAPDataset`, and the segments of their frames, None for a missing frame."""
    segment_ids = list(dataset_info["segment_ids"])
    segment_id_to_context_ids = dataset_info["segment_id_to_context_ids"]
    return segment_ids, {sid: tuple(segment_id_to_context_ids[sid]) for sid in segment_ids}


def get_frame_segment_ids(datasets: T.Mapping[str, T.Any]) -> dict[str, T.Any]:
    """Return the segment of each frame that the windows of the examples of `datasets` read,
    mapped to the `irap_data.IRAPDataset` that loads it (`get_irap_dataset`).

    Raises:
        TypeError: See `get_irap_dataset`.
        ValueError: If the `info` of a dataset does not describe its examples, or if the
            datasets load frames with different transforms, so that a frame would have
            features that depend on the dataset.
    """
    segment_id_to_source = {}
    sources = []
    for name, dataset in datasets.items():
        source = get_irap_dataset(dataset)
        sources.append(source)
        segment_ids, segment_id_to_context_ids = _get_window_segment_ids(dataset.info)
        if len(segment_ids) != len(dataset):
            raise ValueError(f"The dataset {name!r} has {len(dataset)} examples, but its info"
                             f" describes {len(segment_ids)}.")
        for context_ids in segment_id_to_context_ids.values():
            for frame_sid in context_ids:
                if frame_sid is not None:
                    segment_id_to_source.setdefault(frame_sid, source)
    if len({id(source.transforms.get("rgb")) for source in sources}) > 1:
        raise ValueError("The datasets load frames with different transforms.")
    return segment_id_to_source


class _FrameDataset(Dataset):
    """The frames of segments, each loaded by its `irap_data.IRAPDataset`, as records with the
    `(C, H, W)` frame 'rgb' and the 'segment_id'."""

    def __init__(self, segment_id_to_source: T.Mapping[str, T.Any]):
        super().__init__(name="frames")
        self.segment_ids = list(segment_id_to_source)
        self.sources = list(segment_id_to_source.values())

    def __len__(self) -> int:
        return len(self.segment_ids)

    def get_example(self, idx: int) -> Record:
        sid = self.segment_ids[idx]
        return Record(rgb=self.sources[idx].load_frame(sid), segment_id=sid)


def extract_frame_features(exp, *, feat_dtype: str = "float32", output_cache_root=None,
                           batch_size: int | None = None, dirs=None) -> Path:
    """Extract and cache the pooled features of each frame that the windows of the examples of
    the experiment's data read.

    The features are computed by the frame encoder of the experiment's model (its
    `frame_encoder`), in evaluation mode and without augmentation. Frames that have their
    features are skipped, so the function can be called again. Two processes must not extract
    into one cache directory at the same time.

    Called from run.py test, e.g. on the pretrained backbone, without `-r`::

        python scripts/run.py test <data> id <model> <trainer> -m "irap_gaim:extract_frame_features(e)"

    Args:
        exp: The experiment. Its name, and the name of the loaded checkpoint if one was loaded,
            are the key of the cache directory.
        feat_dtype: Data type of the cached features ('float16' or 'float32').
        output_cache_root: The root directory of the caches. None for
            `<dirs.cache>/frame_features`.
        batch_size: Frames per forward pass. None for the evaluation batch size of the trainer.
        dirs: Directory paths configuration namespace, for the default `output_cache_root`.

    Returns:
        The cache directory, the `feature_dir` of `make_frame_feature_data`.

    Raises:
        TypeError: If the model has no `FrameEncoder` as its `frame_encoder`, or see
            `get_frame_segment_ids`.
        ValueError: See `get_frame_segment_ids`.
        RuntimeError: See `seq.pipeline.make_output_cache_dir`.
    """
    if feat_dtype not in ("float16", "float32"):
        raise ValueError(f"feat_dtype must be 'float16' or 'float32', got {feat_dtype!r}.")
    encoder = getattr(exp.trainer.model, "frame_encoder", None)
    if not isinstance(encoder, FrameEncoder):
        raise TypeError(f"The model of the experiment has no FrameEncoder as its frame_encoder,"
                        f" but {type(encoder).__name__}.")
    if output_cache_root is None:
        if dirs is None:
            import dirs  # scripts/dirs.py, importable when running through scripts/run.py
        output_cache_root = Path(dirs.cache) / "frame_features"
    cache_dir = make_output_cache_dir(
        output_cache_root, exp.cpman.experiment_name, exp.cpman.loaded_checkpoint_name, None,
        feat_dtype, format_version=FRAME_FEATURE_CACHE_FORMAT_VERSION)
    feature_dir = cache_dir / FRAME_FEATURE_DIR_NAME
    feature_dir.mkdir(exist_ok=True)

    segment_id_to_source = get_frame_segment_ids(exp.data)
    cached = {p.stem for p in feature_dir.glob("*.npy") if not p.name.startswith("_")}
    frame_dataset = _FrameDataset({sid: source for sid, source in segment_id_to_source.items()
                                   if sid not in cached})
    print(f"Frame features: cache at {cache_dir}, {len(frame_dataset)} of the"
          f" {len(segment_id_to_source)} frames to extract.")
    if len(frame_dataset) > 0:
        mark_packed_store_stale(feature_dir)
        encoder.eval()
        with torch.no_grad(), tqdm(total=len(frame_dataset), desc="Extracting frame features",
                                   unit="frame") as progress:
            for batch, frames in iter_prepared_model_inputs(
                    exp.trainer, frame_dataset, batch_size=batch_size or exp.trainer.eval_batch_size):
                pooled = encoder(frames)[1].float().cpu().numpy().astype(np.dtype(feat_dtype))
                for sid, features in zip(batch["segment_id"], pooled, strict=True):
                    np.save(feature_dir / f"{sid}.npy", features)
                progress.update(len(pooled))
    pack_features(feature_dir)
    return cache_dir


class FrameFeatureDataset(Dataset):
    """The examples of an iRAP dataset with the features of their frames as input.

    An example has:
    - 'frame_features': the `(S, D)` float32 features of the S frames of the window of its
      segment, all NaN for a missing frame (`irap_data.missing_frames`),
    - 'target' and 'segment_id', as in the iRAP dataset.

    The `info` is that of the iRAP dataset, so that metrics, class weights and prediction files
    treat the datasets alike.

    Args:
        dataset: A dataset with the `info` of an `irap_data.IRAPDataset` that describes its
            examples.
        frame_features: The features of every frame of its windows.

    Raises:
        ValueError: If the `info` of `dataset` does not describe its examples.
        RuntimeError: If a frame of a window has no features.
    """

    def __init__(self, dataset, frame_features: PackedSegmentArray):
        info = dataset.info
        segment_ids, segment_id_to_context_ids = _get_window_segment_ids(info)
        if len(segment_ids) != len(dataset):
            raise ValueError(f"The dataset {dataset.identifier} has {len(dataset)} examples, but"
                             f" its info describes {len(segment_ids)}.")
        if missing := sorted({frame_sid for context_ids in segment_id_to_context_ids.values()
                              for frame_sid in context_ids
                              if frame_sid is not None and not frame_features.has(frame_sid)}):
            raise RuntimeError(
                f"{len(missing)} frames of the windows of {dataset.identifier}, e.g."
                f" {missing[:3]}, have no features in {frame_features.directory}. Extract them"
                f" (`extract_frame_features`) from an experiment whose data has these windows.")
        super().__init__(name="frame_features", data=dataset, info=info, data_change=True)
        self.segment_ids = segment_ids
        self.segment_id_to_context_ids = segment_id_to_context_ids
        self.segment_id_to_labels = info["segment_id_to_labels"]
        self.frame_features = frame_features

    def __len__(self) -> int:
        return len(self.segment_ids)

    def get_example(self, idx: int) -> dict:
        sid = self.segment_ids[idx]
        return dict(frame_features=gather_rows_with_missing_positions(
                        self.frame_features.rows, self.segment_id_to_context_ids[sid]),
                    target=torch.LongTensor(self.segment_id_to_labels[sid]),
                    segment_id=sid)


def make_frame_feature_data(data: T.Mapping[str, T.Any], *,
                            feature_dir) -> dict[str, FrameFeatureDataset]:
    """Make a `FrameFeatureDataset` of each iRAP dataset of `data`, with the features of
    `extract_frame_features`.

    E.g. in a data factory string, with the directory that `extract_frame_features` returned::

        d=irap_gaim.make_vietnam_data(...); f=irap_gaim.make_frame_feature_data(d, feature_dir='<directory>'); data=dict(f, val_quick=f['val'])

    Args:
        data: Split name -> a dataset with the `info` of an `irap_data.IRAPDataset`, e.g. the
            result of `irap_data.make_vietnam_data`. Its images are not loaded.
        feature_dir: The cache directory of `extract_frame_features`.

    Raises:
        RuntimeError: If `feature_dir` is not a cache directory of the format of
            `extract_frame_features`, or see `FrameFeatureDataset`.
        ValueError: See `FrameFeatureDataset`.
    """
    feature_dir = Path(feature_dir)
    provenance_path = feature_dir / OUTPUT_CACHE_PROVENANCE_FILE_NAME
    if not provenance_path.exists():
        raise RuntimeError(f"{feature_dir} has no {OUTPUT_CACHE_PROVENANCE_FILE_NAME}, so it is"
                           f" not a cache directory of extract_frame_features.")
    if (version := json.loads(provenance_path.read_text()).get("format_version")) != (
            FRAME_FEATURE_CACHE_FORMAT_VERSION):
        raise RuntimeError(f"{feature_dir} has frame features of the format version {version},"
                           f" not {FRAME_FEATURE_CACHE_FORMAT_VERSION}.")
    # One memory-mapped store, shared by all splits.
    frame_features = PackedSegmentArray(feature_dir / FRAME_FEATURE_DIR_NAME)
    return {name: FrameFeatureDataset(dataset, frame_features) for name, dataset in data.items()}
