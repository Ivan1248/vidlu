import numpy as np
import torch

from vidlu.transforms.data_preparation import prepared_image_batch_to_pil


def _to_uint8_hwc(images: torch.Tensor) -> np.ndarray:
    return (images.float().clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def test_prepared_image_batch_to_pil_gives_an_rgb_image_per_batch_element():
    images = torch.rand(2, 3, 8, 6)
    pil_images = prepared_image_batch_to_pil(images)
    assert [(p.mode, p.size) for p in pil_images] == [("RGB", (6, 8))] * 2  # PIL is (W, H)
    assert np.array_equal(np.stack([np.asarray(p) for p in pil_images]), _to_uint8_hwc(images))


def test_prepared_image_batch_to_pil_clamps():
    images = torch.tensor([-1.0, 2.0]).view(1, 1, 1, 2).expand(1, 3, 1, 2)
    assert np.asarray(prepared_image_batch_to_pil(images)[0]).tolist() == [[[0] * 3, [255] * 3]]


def test_prepared_image_batch_to_pil_scales_half_precision_images_in_float32():
    """bfloat16 has 8 significant bits, too few for `x * 255` to round to the right integer: 64
    of the bfloat16 values in [0, 1] would be off by one (torch 2.15.0, CPU)."""
    values = torch.arange(2 ** 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    values = values[torch.isfinite(values) & (values >= 0) & (values <= 1)]
    images = values.view(1, 1, 1, -1).expand(1, 3, 1, -1)
    assert np.array_equal(np.asarray(prepared_image_batch_to_pil(images)[0])[None],
                          _to_uint8_hwc(images))
