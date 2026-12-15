import torch

from .base import FrameEncoder


class PrecomputedFeatureEncoder(FrameEncoder):
    """A frame encoder whose frames are their pooled features, computed beforehand by another
    encoder.

    It returns the features of a frame as its pooled features and as a 1×1 feature map. It has no
    parameters, so a classifier with it trains only its heads.
    """

    def __init__(self):
        super().__init__()
        self._set_pixel_stats(None)

    def encode(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map `(B, D)` features to the `(B, D, 1, 1)` feature map and the `(B, D)` pooled
        features."""
        if frames.dim() != 2:
            raise ValueError(f"Expected (B, D) features, got the shape {tuple(frames.shape)}.")
        return frames[:, :, None, None], frames
