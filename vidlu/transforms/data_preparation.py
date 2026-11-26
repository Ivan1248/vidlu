import typing as T

import numpy as np
import PIL.Image as pimg
import torch

import vidlu.transforms.image as vti
import vidlu.data.types as dt


def prepare_element(x, key_or_type):
    dom = dt.from_key.get(key_or_type, None) if isinstance(key_or_type, str) else key_or_type
    if dom is None:
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        return x
    if dom is dt.Image:
        if isinstance(x, torch.Tensor):
            # Pre-tensorized path: caller must supply CHW float in [0, 1].
            if x.ndim != 3:
                raise ValueError(f"Expected 3-D CHW tensor, got shape {x.shape}")
            x = x.to(dtype=torch.float)
        else:
            x = vti.hwc_to_chw(vti.to_torch(x)).to(dtype=torch.float) / 255
    elif dom in (dt.ClassLabel, dt.SegMap):
        if isinstance(x, torch.Tensor):
            x = x.to(torch.int64)
        else:
            x = torch.tensor(x, dtype=torch.int64)  # the loss supports only int64
    return dom(x)


def prepared_image_batch_to_pil(images: torch.Tensor) -> list[pimg.Image]:
    """Converts a batch of images as prepared by `prepare_element`, (N, C, H, W) with values in
    [0, 1], to 8-bit PIL images.

    Values are clamped to [0, 1], since e.g. jittering can push them slightly out of the range.
    They are scaled in float32, so that half-precision images give the same 8-bit values.
    """
    images = images.detach().as_subclass(torch.Tensor).float()
    images_uint8 = (images.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    return [vti.torch_to_pil(image.contiguous()) for image in vti.chw_to_hwc(images_uint8)]
