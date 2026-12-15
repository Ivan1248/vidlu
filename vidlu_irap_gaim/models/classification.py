from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import init

from irap_data import compute_item_presence

import vidlu.modules.elements as E

from .encoders import AttentionBlock, FrameEncoder, TrainabilityMode


def build_classification_heads(
    input_dim: int,
    class_counts: tuple[int, ...],
) -> nn.ModuleList:
    """
    Builds classification heads.

    Args:
        input_dim: Input dimension for the heads
        class_counts: Tuple of number of classes per attribute

    Returns:
        Heads ModuleList
    """
    heads = nn.ModuleList()
    for k in class_counts:
        fc = nn.Linear(input_dim, k)
        init.xavier_uniform_(fc.weight)
        init.zeros_(fc.bias)
        heads.append(fc)
    return heads


def build_attention_blocks(
    per_frame_attn_dim: int,
    class_counts: tuple[int, ...],
) -> nn.ModuleList:
    """
    Builds attention blocks.

    Args:
        per_frame_attn_dim: Feature dimension per frame for attention
        class_counts: Tuple of number of classes per attribute

    Returns:
        Attention blocks ModuleList
    """
    if per_frame_attn_dim <= 0:
        raise ValueError("Attention enabled but encoder produced zero channels.")

    return nn.ModuleList([AttentionBlock(per_frame_attn_dim) for _ in class_counts])


class MissingFrameEmbedding(nn.Module):
    """Learned features that stand in for those of a missing frame, one set per position in the
    sequence, as the heads treat each position differently.

    The features start as zeros and get gradients only from the examples in which the frame at
    their position is missing.

    Args:
        sequence_length: Number of frames in a sequence.
        pooled_dim: Dimension of the pooled features of a frame.
        feature_map_dim: Number of channels of the feature map of a frame. None if the feature
            maps of missing frames are not used.
    """

    def __init__(self, sequence_length: int, pooled_dim: int, feature_map_dim: int | None):
        super().__init__()
        self.pooled = nn.Parameter(torch.zeros(sequence_length, pooled_dim))
        self.feature_map = (None if feature_map_dim is None else
                            nn.Parameter(torch.zeros(sequence_length, feature_map_dim)))

    def fill_pooled(self, present_pooled: torch.Tensor, present_indices: torch.Tensor,
                    batch_size: int) -> torch.Tensor:
        """Returns the `(B*S, D)` pooled features of all frames of a batch.

        Args:
            present_pooled: `(P, D)` pooled features of the present frames.
            present_indices: `(P,)` indices of the present frames among the `B*S` frames, which
                are in the order of the examples and, within an example, of the sequence.
            batch_size: B.
        """
        return _fill_missing(self.pooled, present_pooled, present_indices, batch_size)

    def fill_feature_maps(self, present_feature_maps: torch.Tensor,
                          present_indices: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Returns the `(B*S, C, h, w)` feature maps of all frames of a batch (see `fill_pooled`).

        The feature map of a missing frame has its learned `(C,)` features at every spatial
        location, so that attention over it, whose weights sum to 1, returns these features for
        any map size.
        """
        missing_feature_maps = self.feature_map[:, :, None, None].expand(
            -1, -1, *present_feature_maps.shape[2:])
        return _fill_missing(missing_feature_maps, present_feature_maps, present_indices,
                             batch_size)


def _fill_missing(missing_features: torch.Tensor, present_features: torch.Tensor,
                  present_indices: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Returns `(B*S, ...)` features: `present_features` at `present_indices`, and elsewhere the
    `(S, ...)` `missing_features` of the position in the sequence."""
    # The dtype of the encoder's outputs, which differs from the parameters' under autocast.
    missing_features = missing_features.to(present_features.dtype)
    all_features = missing_features.repeat(batch_size, *[1] * (missing_features.ndim - 1))
    return all_features.index_copy(0, present_indices, present_features)


class ImageSequenceClassifier(E.Module):
    """Multi-attribute classifier for image sequences using a FrameEncoder backbone.

    Encodes input image frames with `frame_encoder`, concatenates pooled temporal features,
    and applies per-attribute classification heads (with optional spatial attention).

    The heads are built on the first call (see `build`), sized from the encoder's actual
    output on that input. `vidlu.factories.get_model` performs such a call with a real
    batch; anywhere else the model has to be called once before its heads are used (e.g.
    before creating an optimizer or loading a state dict).

    Args:
        class_counts: Tuple containing the number of classes for each attribute.
        sequence_length: Number of frames in each input sequence.
        attention: If True, applies per-attribute spatial attention on encoder feature maps.
        allow_missing_frames: Whether frames of the input may be missing, as with a context
            window that has optional offsets (see `irap_data.missing_frames`). A missing frame
            is not encoded, and learned features of its position stand in for its pooled
            features and feature map (see `MissingFrameEmbedding`). Each example needs a
            present frame.
        encoder_f: Factory producing a `FrameEncoder`.
    """

    def __init__(
        self,
        class_counts: tuple[int, ...],
        sequence_length: int,
        *,
        attention: bool = False,
        allow_missing_frames: bool = False,
        encoder_f: Callable[..., nn.Module],
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.attention = attention
        self.allow_missing_frames = allow_missing_frames
        self.frame_encoder = encoder_f()
        if not isinstance(self.frame_encoder, FrameEncoder):
            raise TypeError(
                f"encoder_f must produce a FrameEncoder, got {type(self.frame_encoder).__name__}.")
        self.class_counts = class_counts
        self.heads: nn.ModuleList | None = None
        self.attn_blocks: nn.ModuleList | None = None
        self.missing_frame_embedding: MissingFrameEmbedding | None = None

    def _frames_from_input(self, x) -> torch.Tensor:
        """Extracts the `(B, S, ...)` frame tensor from a tensor, array, or 'rgb' dict."""
        if isinstance(x, dict):
            if "rgb" not in x:
                raise KeyError(f"Expected key 'rgb' in input dict, got keys: {list(x.keys())}")
            rgb = x["rgb"]
        else:
            rgb = x

        if isinstance(rgb, np.ndarray):
            rgb = torch.from_numpy(rgb).float()
        if not isinstance(rgb, torch.Tensor):
            raise TypeError(f"Expected rgb to be a Tensor or numpy array, got {type(rgb)}")

        if rgb.shape[1] != self.sequence_length:
            raise ValueError(f"Expected sequence length {self.sequence_length}, got {rgb.shape[1]}")
        return rgb

    def _encode_present_frames(
            self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Encodes the present frames of `(B, S, ...)` frames, e.g. `(B, S, C, H, W)` images, or
        `(B, S, D)` precomputed features.

        Returns:
            The `(P, C', h, w)` feature maps and `(P, D)` pooled features of the P present
            frames, and their `(P,)` indices among the `B*S` frames, which are folded into the
            batch dimension. The indices are None if all frames are present.

        Raises:
            ValueError: If a frame is missing without `allow_missing_frames`, an example has no
                present frame, or a frame has NaN values but is not a missing frame (see
                `irap_data.compute_item_presence`).
        """
        # All frames are encoded in one call, folded into the batch dimension, rather than one
        # call per frame: a transformer backbone then sees B*S images per forward pass instead
        # of B, which makes a useful batch size reachable for the larger encoders.
        frames = rgb.flatten(0, 1)
        # On the CPU, so that the checks and the indices below make the host wait for the device
        # only once, in `compute_item_presence`.
        is_present = compute_item_presence(rgb, num_item_dims=rgb.dim() - 2)
        if is_present.all():
            return *self.frame_encoder(frames), None
        if not self.allow_missing_frames:
            raise ValueError("The input has missing frames, whose values are all NaN, but the"
                             " model has allow_missing_frames=False.")
        if not is_present.any(1).all():
            raise ValueError("An example has no present frame.")
        present_indices = is_present.flatten().nonzero().squeeze(1).to(frames.device)
        return *self.frame_encoder(frames.index_select(0, present_indices)), present_indices

    def build(self, x):
        """Sizes the heads, and the features of missing frames if the model allows them, from
        the encoder's output widths on the first input.

        The widths of every supported encoder are independent of the input resolution,
        so the shapes of this input carry over to all later ones.
        """
        rgb = self._frames_from_input(x)
        # Only shapes are needed: in eval mode the pass leaves BatchNorm running statistics
        # (and any other train-mode state) untouched.
        was_training = self.frame_encoder.training
        self.frame_encoder.eval()
        try:
            with torch.no_grad():
                feature_map, pooled, _ = self._encode_present_frames(rgb)
        finally:
            self.frame_encoder.train(was_training)
        pooled_dim = pooled.shape[1]
        per_frame_attn_dim = feature_map.shape[1] if self.attention else 0
        head_input_dim = self.sequence_length * (pooled_dim + per_frame_attn_dim)
        self.heads = build_classification_heads(head_input_dim, self.class_counts)
        if self.attention:
            self.attn_blocks = build_attention_blocks(per_frame_attn_dim, self.class_counts)
        if self.allow_missing_frames:
            self.missing_frame_embedding = MissingFrameEmbedding(
                self.sequence_length, pooled_dim,
                feature_map_dim=per_frame_attn_dim if self.attention else None)

    def forward(self, x, return_features: bool = False):
        """Forward pass across the sequence.

        Args:
            x: Input tensor of shape `(batch_size, sequence_length, C, H, W)`, or a dict
                with an 'rgb' entry of that shape. A frame can have any shape that the frame
                encoder accepts, e.g. `(D,)` for an encoder of precomputed features.
            return_features: If True, returns a tuple `(logits_tuple, pooled_features)`.

        Returns:
            Tuple of per-attribute logit tensors, each of shape `(batch_size, num_classes)`.
            If `return_features` is True, returns `(logits_tuple, seq_features)`.
        """
        rgb = self._frames_from_input(x)
        B, S = rgb.shape[:2]

        feature_maps, pooled, present_indices = self._encode_present_frames(rgb)
        if present_indices is not None:
            pooled = self.missing_frame_embedding.fill_pooled(pooled, present_indices, B)
            if self.attention:
                feature_maps = self.missing_frame_embedding.fill_feature_maps(
                    feature_maps, present_indices, B)
        seq_feat = pooled.reshape(B, -1)  # [frame 0 | frame 1 | ...] per example

        if self.attention:
            per_frame_maps = feature_maps.reshape(B, S, *feature_maps.shape[1:])
            outs = [
                fc(torch.cat([attn_block(per_frame_maps[:, i]) for i in range(S)] + [seq_feat],
                             dim=1))
                for fc, attn_block in zip(self.heads, self.attn_blocks)
            ]
        else:
            outs = [fc(seq_feat) for fc in self.heads]

        if return_features:
            return tuple(outs), seq_feat
        return tuple(outs)

    def head_modules(self) -> list[nn.Module]:
        """Returns the modules after the frame encoder: the classification heads, the attention
        blocks and the features of missing frames."""
        if not self.is_built():
            raise RuntimeError(
                f"{type(self).__name__} has no heads yet: they are built on the first call."
                f" Call the model on a batch before using its heads.")
        return [m for m in (self.heads, self.attn_blocks, self.missing_frame_embedding)
                if m is not None]

    def head_parameters(self) -> list[nn.Parameter]:
        return [p for m in self.head_modules() for p in m.parameters()]

    def head_param_groups(self, *, lr: float, weight_decay: float) -> list[dict]:
        """Returns the optimizer parameter groups of `head_parameters`.

        The features of missing frames take no weight decay, as is usual for embeddings: it
        would pull them towards zero, the features of a frame without activations.

        Args:
            lr: The learning rate of all groups.
            weight_decay: The weight decay of the classification heads and attention blocks.
        """
        modules = self.head_modules()
        groups = [dict(params=[p for m in modules if m is not self.missing_frame_embedding
                               for p in m.parameters()],
                       lr=lr, weight_decay=weight_decay)]
        if self.missing_frame_embedding is not None:
            groups.append(dict(params=list(self.missing_frame_embedding.parameters()), lr=lr,
                               weight_decay=0.))
        return groups

    def set_encoder_trainable(self, mode: TrainabilityMode) -> None:
        """Sets trainability mode for the frame encoder backbone while keeping heads trainable.

        Args:
            mode: Backbone trainability mode ('none', 'pool', 'lora', 'last_blocks', 'all').
        """
        self.frame_encoder.set_trainable(mode)
        for m in self.head_modules():
            m.requires_grad_(True)

    def load_state_dict(self, state_dict, strict: bool = True):
        # `E.Module` would otherwise defer the load to the first call and drop `strict`
        # and the missing/unexpected-keys result. Requiring an explicit build keeps
        # partial (`strict=False`) loads honest.
        if not self.is_built():
            raise RuntimeError(
                f"{type(self).__name__} is not built yet, so a state dict cannot be loaded into"
                f" it. Call the model on a batch first.")
        return super().load_state_dict(state_dict, strict=strict)
