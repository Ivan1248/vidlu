"""
VLM dataset wrapper for IRAPDataset.

The dataset returns plain dicts with standard types. Tokenization
happens in the training step where the processor is available.
"""
import dataclasses as dc
from pathlib import Path

import torch.nn.functional as F

from irap_data import Dataset, LazyDict

from irap_data.attrs import get_attrs_to_include, filter_labeled_attrs
from irap_data import make_bh_data, make_vietnam_data
from vidlu_irap_gaim.class_frequencies import compute_attr_to_most_common_class_idx
from vidlu_irap_gaim.vlm.prompts import DEFAULT_DETAIL_LEVEL
from vidlu_irap_gaim.vlm.response_scheme import (
    ResponseScheme,
    registry,
    SPARSE_SCHEME_NAMES,
    SparseDefaultInstruction,
    get_response_scheme_name,
    make_response_scheme,
)

DEFAULT_RESPONSE_SCHEME_NAME = "standard"

# Keys VLMIrapDataset publishes on `info`, and the only channel by which the
# prompt convention reaches the eval step, the metrics and the standalone
# evaluation tool.  Named here, next to the code that writes them.
INFO_RESPONSE_SCHEME = "vlm_response_scheme"
INFO_ATTRS_TO_INCLUDE = "vlm_attrs_to_include"
INFO_DETAIL_LEVEL = "vlm_detail_level"


@dc.dataclass(frozen=True)
class VLMDatasetConfig:
    """How a VLM dataset prompts and how its responses are to be read.

    Prompt building, ground-truth formatting, parsing and metrics all have to
    agree, so they read one of these rather than each deriving its own answer.
    Re-deriving `attrs_to_include` independently is how the zero-shot path once
    ended up scoring the unfiltered attribute list while fine-tuning scored the
    labeled subset, making the two incomparable.
    """

    response_scheme: ResponseScheme
    attrs_to_include: list[str]
    detail_level: str
    attr_to_value_to_class_idx: dict[str, dict[str, int]]


def vlm_config_from_dataset(dataset) -> VLMDatasetConfig:
    """Reads the prompt/response configuration off one dataset's ``info``.

    Raises:
        RuntimeError: If the dataset was not built by the VLM data factories.
    """
    if not has_vlm_config(dataset):
        raise RuntimeError(
            f"Dataset {getattr(dataset, 'identifier', dataset)!r} carries no"
            f" {INFO_RESPONSE_SCHEME}/{INFO_ATTRS_TO_INCLUDE} on `info`. Ensure it was"
            f" created with make_vlm_bh_data() / make_vlm_vietnam_data().")
    info = dataset.info
    return VLMDatasetConfig(
        response_scheme=getattr(info, INFO_RESPONSE_SCHEME),
        attrs_to_include=list(getattr(info, INFO_ATTRS_TO_INCLUDE)),
        detail_level=getattr(info, INFO_DETAIL_LEVEL, DEFAULT_DETAIL_LEVEL),
        attr_to_value_to_class_idx=info.attr_to_value_to_class_idx,
    )


def has_vlm_config(dataset) -> bool:
    """Whether ``dataset.info`` carries the prompt/response configuration."""
    info = getattr(dataset, "info", None)
    return (getattr(info, INFO_RESPONSE_SCHEME, None) is not None
            and bool(getattr(info, INFO_ATTRS_TO_INCLUDE, None)))


def vlm_config_from_data(data: dict) -> VLMDatasetConfig:
    """Reads the configuration from the first split that carries it."""
    dataset = next((ds for ds in data.values() if has_vlm_config(ds)), None)
    if dataset is None:
        raise RuntimeError(
            f"No split in {list(data.keys())} carries the VLM prompt configuration on"
            f" `info`. Ensure the datasets were created with make_vlm_bh_data().")
    return vlm_config_from_dataset(dataset)


class VLMIrapDataset(Dataset):
    """Wraps IRAPDataset to produce VLM-ready samples for Vidlu.

    Returns plain dicts with standard types:
    - image: (C, H, W) tensor
    - target: (A,) tensor of attribute indices
    - prompt: str (pre-built prompt, same for all samples)
    - response: str (formatted ground-truth response for training)
    - segment_id: str

    Standard collation will:
    - Stack image tensors to (B, C, H, W)
    - Stack target tensors to (B, A)
    - Keep strings as list[str]

    Tokenization happens in VLMTrainStep/VLMEvalStep where the processor
    is available.

    The selected response scheme is stored in ``self.info.vlm_response_scheme``
    so that eval steps can derive the correct parser without configuration.

    Args:
        base_dataset: IRAPDataset dataset to wrap.
        response_scheme: ResponseScheme instance that owns prompt building,
            ground-truth formatting, and response parsing.
        attrs_to_include: List of attribute names to include.
        detail_level: Prompt detail level ("attr_desc_vals", "attr_vals", "attr", "none").
    """

    def __init__(
        self,
        base_dataset,
        response_scheme: ResponseScheme,
        attrs_to_include: list[str],
        detail_level: str = DEFAULT_DETAIL_LEVEL,
        upsampling_factor: int = 1,
    ):
        base_info = getattr(base_dataset, "info", None)
        info = LazyDict(base_info if base_info is not None else {},
                        **{INFO_RESPONSE_SCHEME: response_scheme,
                           INFO_ATTRS_TO_INCLUDE: list(attrs_to_include),
                           # Published too, so evaluation cannot prompt at a
                           # different verbosity than training did without saying so.
                           INFO_DETAIL_LEVEL: detail_level})

        super().__init__(name="vlm_irap", data=base_dataset, info=info)
        self.base_dataset = base_dataset
        self.response_scheme = response_scheme
        self.response_scheme_name = get_response_scheme_name(response_scheme)
        self.attrs_to_include = attrs_to_include
        self.detail_level = detail_level
        self.upsampling_factor = upsampling_factor

        # Pre-build prompt (same for all samples - saves computation)
        self._prompt = response_scheme.build_prompt(attrs_to_include, detail_level=detail_level)

    def get_example(self, idx: int) -> dict:
        sample = self.base_dataset[idx]

        # Extract center frame from sequence
        # rgb shape is (S, C, H, W) where S is sequence length
        rgb = sample["rgb"]
        if rgb.ndim == 4:
            image = rgb[0]  # Center frame (index 0), shape (C, H, W)
        else:
            image = rgb  # Already single frame

        if self.upsampling_factor != 1:
            orig_dtype = image.dtype
            image = F.interpolate(
                image.unsqueeze(0).float(),
                scale_factor=self.upsampling_factor,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).to(orig_dtype)

        target = sample["target"]
        response = self.response_scheme.format_ground_truth(target, self.attrs_to_include)
        segment_id = sample["segment_id"]

        return {
            "image": image,  # (C, H, W) tensor
            "target": target,  # (A,) tensor
            "prompt": self._prompt,  # str
            "response": response,  # str
            "segment_id": segment_id,  # str
        }

    @property
    def identifier(self) -> str:
        """Dataset identifier for logging."""
        base_id = getattr(self.base_dataset, "identifier", str(type(self.base_dataset).__name__))
        return f"VLM[{self.response_scheme_name}]({base_id})"


def make_vlm_bh_data(
    response_scheme: str | ResponseScheme = DEFAULT_RESPONSE_SCHEME_NAME,
    detail_level: str = DEFAULT_DETAIL_LEVEL,
    val_quick_size: int | None = None,
    attr_to_default_class_idx: dict[str, int] | None = None,
    sparse_default_instruction: SparseDefaultInstruction = "per_attribute",
    upsampling_factor: int = 1,
    *,
    use_ncontext_filter: bool,
    **base_data_kwargs,
) -> dict[str, VLMIrapDataset]:
    """Factory for VLM-formatted BH datasets.

    Creates train/val/test datasets that produce examples for VLM fine-tuning. 
    Tokenization happens in the training step.

    The chosen response scheme governs both the training response format and the
    eval-step response parser. The eval step derives the correct scheme
    automatically from ``dataset.info.vlm_response_scheme``.

    Args:
        detail_level: Prompt detail level ("attr_desc_vals", "attr_vals", "attr", "none").
        val_quick_size: If set, add "val_quick" as first N samples of val for
            in-epoch quick validation. Use None to disable.
        response_scheme_name: Short name of the response scheme to use.
            One of: {schemes}. Defaults to "standard".
        attr_to_default_class_idx: For sparse schemes, mapping of attribute name
            -> default class index. If None and a sparse scheme is selected,
            defaults are computed from the training split (most common class).
        sparse_default_instruction: For sparse schemes, how to describe defaults
            in the prompt: "per_attribute" (Default: X per attr) or "no_none_not"
            (generic instruction for values starting with No/None/Not).
        use_ncontext_filter: Whether to keep only the segments of the original code's N-context
            filter (see ``irap_data.make_bh_data``).
        **base_data_kwargs: Other keyword arguments of the ``irap_data`` factory, e.g.
            ``frame_fit`` or ``input_dim_rgb`` (see ``irap_data.make_irap_data``).

    Returns:
        Dictionary with "train", "val", "test" VLMIrapDataset instances.
        Optionally includes "val_quick" when val_quick_size is set.

    Usage in run.py::
        "irap_gaim.make_vlm_bh_data(use_ncontext_filter=False)"
        "irap_gaim.make_vlm_bh_data(response_scheme='sparse_indexed', use_ncontext_filter=False)"
        "irap_gaim.make_vlm_bh_data(detail_level='attr_vals', val_quick_size=100, use_ncontext_filter=False)"
    """.format(schemes=", ".join(f'"{k}"' for k in sorted(registry)))
    base_data = make_bh_data(use_ncontext_filter=use_ncontext_filter, **base_data_kwargs)
    return _make_vlm_data(
        base_data,
        response_scheme=response_scheme,
        detail_level=detail_level,
        val_quick_size=val_quick_size,
        attr_to_default_class_idx=attr_to_default_class_idx,
        sparse_default_instruction=sparse_default_instruction,
        upsampling_factor=upsampling_factor,
    )


def make_vlm_vietnam_data(
    response_scheme: str | ResponseScheme = DEFAULT_RESPONSE_SCHEME_NAME,
    detail_level: str = DEFAULT_DETAIL_LEVEL,
    val_quick_size: int | None = None,
    attr_to_default_class_idx: dict[str, int] | None = None,
    sparse_default_instruction: SparseDefaultInstruction = "per_attribute",
    upsampling_factor: int = 1,
    **base_data_kwargs,
) -> dict[str, VLMIrapDataset]:
    """Factory for VLM-formatted IRAP-Vietnam datasets.

    Twin of :func:`make_vlm_bh_data` that builds from :func:`make_vietnam_data`.
    Attributes with no labeled sample in Vietnam (its BH-only attributes, e.g. the
    flow attributes, Roadworks, Upgrade cost) are dropped from ``attrs_to_include``
    via :func:`filter_labeled_attrs`, so prompts and ground-truth responses only
    cover scoreable attributes. See :func:`make_vlm_bh_data` for the shared
    arguments.
    """
    base_data = make_vietnam_data(**base_data_kwargs)
    return _make_vlm_data(
        base_data,
        response_scheme=response_scheme,
        detail_level=detail_level,
        val_quick_size=val_quick_size,
        attr_to_default_class_idx=attr_to_default_class_idx,
        sparse_default_instruction=sparse_default_instruction,
        upsampling_factor=upsampling_factor,
    )


def _make_vlm_data(
    base_data: dict,
    *,
    response_scheme: str | ResponseScheme,
    detail_level: str,
    val_quick_size: int | None,
    attr_to_default_class_idx: dict[str, int] | None,
    sparse_default_instruction: SparseDefaultInstruction,
    upsampling_factor: int,
) -> dict[str, VLMIrapDataset]:
    """Shared core: wrap the train/val/test splits of ``base_data`` as VLM datasets.

    The attribute subset is derived from the dataset's own metadata via
    :func:`filter_labeled_attrs`, the single source of truth shared with
    ``get_irap_metrics`` so the two never disagree. It drops attributes with no
    labeled sample in the dataset (e.g. IRAP-Vietnam's BH-only attributes), so the
    model is never prompted for attributes that can't be scored.
    """
    attr_to_value_to_class_idx = base_data["train"].info.attr_to_value_to_class_idx
    attrs_to_include = list(
        filter_labeled_attrs(get_attrs_to_include(), base_data["train"].info.attr_to_num_labeled)
    )
    prompt_config = Path(__file__).parent.parent / "attribute_prompts.yaml"

    if isinstance(response_scheme, str):
        if response_scheme in SPARSE_SCHEME_NAMES and attr_to_default_class_idx is None:
            attr_to_default_class_idx = compute_attr_to_most_common_class_idx(
                base_data["train"].info)

        response_scheme = make_response_scheme(
            response_scheme,
            attr_to_value_to_class_idx,
            prompt_config,
            attr_to_default_class_idx=attr_to_default_class_idx,
            sparse_default_instruction=sparse_default_instruction,
        )

    def _make_split(split_ds):
        return VLMIrapDataset(split_ds, response_scheme, attrs_to_include, detail_level,
                             upsampling_factor=upsampling_factor)

    result = {k: _make_split(ds) for k, ds in base_data.items()}
    if val_quick_size is not None and val_quick_size > 0:
        result["val_quick"] = result["val"][:val_quick_size]
    return result
