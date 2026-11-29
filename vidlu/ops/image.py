import torch
import torch.nn.functional as F

from . import batch


# Conversion from RGB

def _rgb_to_hcmm(im):
    # https://en.wikipedia.org/wiki/HSL_and_HSV
    R, G, B = (im[..., i, :, :] for i in range(3))

    M, m = im.max(-3).values, im.min(-3).values
    C = M - m  # chroma
    C_zero = C == 0

    C_div = torch.where(C_zero, C.new_tensor(1.), C)
    maxg, maxb = (G == M, B == M)

    H = (G - B).div_(C_div)
    H[maxg] = (B - R).div_(C_div)[maxg].add_(2.)
    H[maxb] = (R - G).div_(C_div)[maxb].add_(4.)
    H[C_zero] = 0.
    H = (H / 6.0) % 1.0

    return H, C, M, m


def rgb_to_hsv(im):
    r"""Converts a RGB image to HSV.

    All channels are assumed to have values in [0, 1].

    Args:
        im (torch.Tensor): RGB images with the shape `(..., 3, H, W)`.

    Returns:
        torch.Tensor: HSV images with the shape of `im`.
    """
    H, C, M, m = _rgb_to_hcmm(im)
    S = C / torch.where(M == 0, M.new_tensor(1.), M)
    return torch.stack([H, S, M], dim=-3)


def rgb_to_hsl(im):
    r"""Converts a RGB image to HSL.

    All channels are assumed to have values in [0, 1].

    Args:
        im (torch.Tensor): RGB images with the shape `(..., 3, H, W)`.

    Returns:
        torch.Tensor: HSL images with the shape of `im`.
    """

    H, C, M, m = _rgb_to_hcmm(im)
    L2 = M.add_(m)  # del M
    S = C.div_(torch.where((L2 == 0) | (L2 == 2), C.new_tensor(1.), 1 - (L2 - 1).abs_()))
    L = L2.mul_(0.5)  # del L2
    return torch.stack([H, S, L], dim=-3)


def rgb_to_hsi(im):
    r"""Converts a RGB image to HSI.

    All channels are assumed to have values in [0, 1].

    Args:
        im (torch.Tensor): RGB images with the shape `(..., 3, H, W)`.

    Returns:
        torch.Tensor: HSI images with the shape of `im`.
    """

    H, C, M, m = _rgb_to_hcmm(im)
    I = im.mean(-3)
    S = torch.where(I == 0, I.new_tensor(0.), 1 - m.div_(I))
    return torch.stack([H, S, I], dim=-3)


def rgb_to_luma(im, rec='709'):
    r"""Computes the luma of RGB images.

    Args:
        im (torch.Tensor): RGB images with the shape `(..., 3, H, W)`.
        rec (str or int): The recommendation that defines the channel weights, Rec. 709 (`'709'`)
            or Rec. 601 (`'601'`).

    Returns:
        torch.Tensor: Luma with the shape `(..., H, W)`.
    """
    rec = str(rec)
    if rec not in ['709', '601']:
        raise ValueError("Only Rec. 601 ('601') and Rec. 709 ('709') are supported,")
    weights = im.new_tensor([.2126, .7152, .0722] if rec == '709' else [.2989, .5870, .1140])
    return torch.einsum('c, ...chw -> ...hw', weights, im)


# Conversion to RGB

def _hcm_to_rgb(h, c, m):
    # https://en.wikipedia.org/wiki/HSL_and_HSV
    H6 = 6 * h
    min_ = lambda a, b: torch.min(a, b)  # , out=a)
    one = c.new_tensor(1.)

    def f(shift):
        Hs = (H6 + shift) % 6
        # Autograd error if mul_ used instead of mul
        return m - F.relu(min_(min_(Hs, 4 - Hs), one), inplace=True).mul(c)

    return torch.stack([f(5), f(3), f(1)], dim=-3)


def hsv_to_rgb(im):
    r"""Converts an HSV image to RGB.

    All channels are assumed to have values in [0, 1].

    Args:
        im (torch.Tensor): HSV images with the shape `(..., 3, H, W)`.

    Returns:
        torch.Tensor: RGB images with the shape of `im`.
    """
    H, S, V = im.unbind(-3)
    return _hcm_to_rgb(H, c=V * S, m=V)


def hsl_to_rgb(im):
    r"""Converts an HSL image to RGB.

    All channels are assumed to have values in [0, 1].

    Args:
        im (torch.Tensor): HSL images with the shape `(..., 3, H, W)`.

    Returns:
        torch.Tensor: RGB images with the shape of `im`.
    """
    H, S, L = im.unbind(-3)
    C = (1 - (2 * L).sub_(1).abs_()).mul_(S)
    return _hcm_to_rgb(H, C, m=(C * 0.5).add_(L))


def hsi_to_rgb(im):
    r"""Converts an HSI image to RGB.

    All channels are assumed to have values in [0, 1].

    Args:
        im (torch.Tensor): HSI images with the shape `(..., 3, H, W)`.

    Returns:
        torch.Tensor: RGB images with the shape of `im`.
    """
    H, S, I = im.unbind(-3)
    C = (I * S).mul_(3).div_(2 - (((6 * H) % 2).sub_(1)).abs())
    m = (1 - S).mul_(I)
    return _hcm_to_rgb(H, C, m=C + m)


# Value range

def min_max_rescale(im):
    r"""Rescales each image linearly so that its minimum is 0 and its maximum is 1.

    An image with equal elements becomes all zeros, and an image with a NaN element all NaN.

    Args:
        im (torch.Tensor): Images with the shape `(..., C, H, W)`.

    Returns:
        torch.Tensor: Rescaled images with the shape of `im`.
    """
    return batch.min_max_rescale(im.reshape(-1, *im.shape[-3:])).view(im.shape)
