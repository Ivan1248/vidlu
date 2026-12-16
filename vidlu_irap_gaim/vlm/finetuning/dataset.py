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
from irap_data import make_irap_data_by_name
from vidlu_irap_gaim.class_frequencies import compute_attr_to_most_common_class_idx
from vidlu_irap_gaim.vlm.prompts import DEFAULT_DETAIL_LEVEL
from vidlu_irap_gaim.vlm.response_scheme import (
    ResponseScheme,
    SPARSE_SCHEME_NAMES,
    SparseDefaultInstruction,
    get_response_scheme_name,
    make_response_scheme,
    target_to_class_indices,
)

DEFAULT_RESPONSE_SCHEME_NAME = "standard"

# Keys VLMIRAPDataset publishes on `info`, and the only channel by which the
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
            f" created with make_vlm_data().")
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
            f" `info`. Ensure the datasets were created with make_vlm_data().")
    return vlm_config_from_dataset(dataset)


class VLMIRAPDataset(Dataset):
    """Wraps IRAPDataset to produce VLM-ready samples for Vidlu.

    Returns plain dicts with standard types:
    - image: (C, H, W) tensor
    - target: (A,) tensor of attribute indices
    - prompt: str (asks for the labeled attributes of the sample)
    - response: str (formatted ground-truth response to the prompt)
    - segment_id: str

    The prompt leaves out the attributes of ``attrs_to_include`` that are unlabeled in the
    sample. If it asked for them, the response would not answer them, and a model trained on
    such examples learns to leave attributes out. Prompts for generation are not read from the
    examples, since they ask for all of ``attrs_to_include``.

    Standard collation will:
    - Stack image tensors to (B, C, H, W)
    - Stack target tensors to (B, A)
    - Keep strings as list[str]

    Tokenization happens in VLMTrainStep/VLMEvalStep where the processor is available.

    The selected response scheme is stored in ``self.info.vlm_response_scheme`` so that eval steps
    can derive the correct parser without configuration.

    Args:
        base_dataset: IRAPDataset dataset to wrap.
        response_scheme: ResponseScheme instance that owns prompt building, ground-truth
            formatting, and response parsing.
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
        # The same list for both, since a response numbers the attributes as the prompt does.
        labeled_attrs = list(target_to_class_indices(
            target, self.attrs_to_include, self.response_scheme.attr_to_value_to_class_idx))
        prompt = self.response_scheme.build_prompt(labeled_attrs, detail_level=self.detail_level)
        response = self.response_scheme.format_ground_truth(target, labeled_attrs)
        segment_id = sample["segment_id"]

        return {
            "image": image,  # (C, H, W) tensor
            "target": target,  # (A,) tensor
            "prompt": prompt,  # str
            "response": response,  # str
            "segment_id": segment_id,  # str
        }

    @property
    def identifier(self) -> str:
        """Dataset identifier for logging."""
        base_id = getattr(self.base_dataset, "identifier", str(type(self.base_dataset).__name__))
        return f"VLM[{self.response_scheme_name}]({base_id})"


def make_vlm_data(
    dataset_name: str,
    response_scheme: str | ResponseScheme = DEFAULT_RESPONSE_SCHEME_NAME,
    detail_level: str = DEFAULT_DETAIL_LEVEL,
    val_quick_size: int | None = None,
    attr_to_default_class_idx: dict[str, int] | None = None,
    sparse_default_instruction: SparseDefaultInstruction = "per_attribute",
    upsampling_factor: int = 1,
    **base_data_kwargs,
) -> dict[str, VLMIRAPDataset]:
    """Make the VLM datasets of the splits of an iRAP dataset.

    The datasets produce the examples of VLM fine-tuning and evaluation. Tokenization happens in
    the training step. The response scheme determines both the format of the training responses
    and the parser of the evaluation step, which reads it from `info` (see
    `vlm_config_from_dataset`).

    The prompts and responses cover the attributes with a labeled sample in the training split
    (`irap_data.attrs.filter_labeled_attrs`, which `get_irap_metrics` also uses), so that the
    model is not prompted for attributes that cannot be scored, e.g. the BH-only attributes of
    iRAP-Vietnam. The prompt and response of an example also leave out the attributes that are
    unlabeled in it (see `VLMIRAPDataset`).

    Args:
        dataset_name: A key of `irap_data.IRAP_DATASET_FACTORIES`, e.g. `"iRAP-BH"` or
            `"iRAP-Vietnam-2026-11-26"`.
        response_scheme: A response scheme, or the name of one in
            `vlm.response_scheme.registry`, e.g. `"standard"` or `"sparse_indexed"`.
        detail_level: Prompt detail level ("attr_desc_vals", "attr_vals", "attr", "none").
        val_quick_size: If set, add "val_quick" as the first N samples of val for in-epoch quick
            validation. None disables it.
        attr_to_default_class_idx: For sparse schemes, mapping of attribute name -> default class
            index. If None and a sparse scheme is selected, defaults are computed from the
            training split (most common class).
        sparse_default_instruction: For sparse schemes, how to describe defaults in the prompt:
            "per_attribute" (Default: X per attr) or "no_none_not" (generic instruction for values
            starting with No/None/Not).
        upsampling_factor: The factor by which the images are upsampled before the processor
            of the model.
        **base_data_kwargs: Keyword arguments of the `irap_data` factory of the dataset (see
            `irap_data.make_irap_data_by_name`), e.g. `frame_fit`, or `use_ncontext_filter=True`
            for the segments of the N-context filter of iRAP-BH, which its preset does not apply.

    Returns:
        The `VLMIRAPDataset` of each split of the dataset, and "val_quick" if `val_quick_size`
        is set.

    Usage in run.py::
        "irap_gaim.make_vlm_data('iRAP-BH')"
        "irap_gaim.make_vlm_data('iRAP-BH', response_scheme='sparse_indexed')"
        "irap_gaim.make_vlm_data('iRAP-Vietnam-2026-11-26', detail_level='attr_vals', val_quick_size=100)"
    """
    base_data = make_irap_data_by_name(dataset_name, **base_data_kwargs)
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
        return VLMIRAPDataset(split_ds, response_scheme, attrs_to_include, detail_level,
                             upsampling_factor=upsampling_factor)

    result = {k: _make_split(ds) for k, ds in base_data.items()}
    if val_quick_size is not None and val_quick_size > 0:
        result["val_quick"] = result["val"][:val_quick_size]
    return result
