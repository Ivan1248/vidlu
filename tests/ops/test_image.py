import pytest
import torch

import vidlu.ops.image as voi

IMAGE_SHAPES = [(3, 8, 8), (2, 3, 8, 8), (2, 2, 3, 8, 8), (2, 3, 3, 8, 8)]


def _make_random_array(shape):
    """Returns an array of the given shape with the same random values in [0, 1) on each call."""
    return torch.rand(shape, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("shape", IMAGE_SHAPES)
def test_hsv_to_rgb_inverts_rgb_to_hsv(shape):
    x = _make_random_array(shape)
    assert torch.allclose(voi.hsv_to_rgb(voi.rgb_to_hsv(x)), x, atol=1e-6)


@pytest.mark.parametrize("conversion", [voi.rgb_to_hsv, voi.hsv_to_rgb, voi.rgb_to_hsl,
                                        voi.hsl_to_rgb, voi.rgb_to_hsi, voi.hsi_to_rgb,
                                        voi.rgb_to_luma, voi.min_max_rescale])
@pytest.mark.parametrize("num_frames", [2, 3])
def test_a_conversion_of_image_sequences_converts_each_image(conversion, num_frames):
    """The channel dimension is the third from the end, whatever the number of leading
    dimensions, e.g. in a batch of image sequences with the shape (B, S, 3, H, W)."""
    sequences = _make_random_array((2, num_frames, 3, 8, 8))
    images_converted = conversion(sequences.flatten(0, 1))
    assert torch.equal(conversion(sequences), images_converted.unflatten(0, (2, num_frames)))


@pytest.mark.parametrize("shape", IMAGE_SHAPES)
def test_rgb_to_luma_of_a_grey_image_is_its_grey_level(shape):
    grey_levels = _make_random_array((*shape[:-3], *shape[-2:]))
    images = grey_levels.unsqueeze(-3).expand(shape)
    assert torch.allclose(voi.rgb_to_luma(images), grey_levels, atol=1e-6)


@pytest.mark.parametrize("shape", IMAGE_SHAPES)
def test_min_max_rescale_maps_the_extremes_of_each_image_to_0_and_1(shape):
    x = _make_random_array(shape) * 0.5 + 0.25
    rescaled = voi.min_max_rescale(x)
    assert rescaled.shape == x.shape
    assert torch.equal(rescaled.amin((-3, -2, -1)), torch.zeros(shape[:-3]))
    assert torch.equal(rescaled.amax((-3, -2, -1)), torch.ones(shape[:-3]))


def test_rgb_to_luma_keeps_the_dtype_of_the_images():
    images = _make_random_array((2, 3, 8, 8)).double()
    assert voi.rgb_to_luma(images).dtype == torch.float64


def test_min_max_rescale_makes_a_constant_image_zero_with_a_finite_gradient():
    sequences = _make_random_array((2, 3, 3, 8, 8)).requires_grad_()
    with torch.no_grad():
        sequences[0, 1] = 0.5
    rescaled = voi.min_max_rescale(sequences)
    assert torch.equal(rescaled[0, 1], torch.zeros(3, 8, 8))
    rescaled.sum().backward()
    assert sequences.grad.isfinite().all()


def test_min_max_rescale_of_a_nan_image_keeps_the_other_images_finite():
    sequences = _make_random_array((2, 3, 3, 8, 8))
    sequences[0, 1] = float("nan")
    is_nan_image = voi.min_max_rescale(sequences).isnan().flatten(-3)
    assert is_nan_image[0, 1].all()
    is_nan_image[0, 1] = False
    assert not is_nan_image.any()
