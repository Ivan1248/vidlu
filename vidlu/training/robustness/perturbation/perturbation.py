import torch
from numpy import s_

import vidlu.modules.inputwise as vmi
import vidlu.modules as vm
from vidlu.modules.inputwise import PertModel, PertModelBase, SeqPertModel
import vidlu.ops.image as voi
import vidlu.ops as vo
from vidlu.utils.func import partial
import vidlu.utils.func as vmf
from vidlu.utils.collections import NameDict

t = vmf.ArgTree


# Perturbation models

class Alglibiwasc(vm.Seq, PertModelBase):
    """Perturbs a batch of images `(N, C, H, W)` with a gamma and a factor per channel, an addend
    per element, and a thin-plate-spline warp.

    Other input shapes are rejected by `vmi.MorsicTPSWarp`.
    """

    def __init__(self):
        super().__init__(vm.Seq(
            gamma=vmi.AlterLogGamma((-2, -1)),
            lightness=vmi.Multiply((-2, -1)),
            bias=vmi.Add(()),
            morsic_warp=vmi.MorsicTPSWarp(grid_shape=(2, 2), label_padding_mode='zeros'),
            soft_clamp=vm.Func(partial(vo.soft_clamp, min_=0, max_=1, eps=0.01))))


class AlgTohchabTorbiwasc(PertModel):
    """Perturbs a batch of images `(N, 3, H, W)` with a gamma per RGB channel, an addend per HSV
    channel, and a thin-plate-spline warp.

    Other input shapes are rejected by `vmi.MorsicTPSWarp`.
    """

    def __init__(self):
        super().__init__(vm.Seq(
            gamma=vmi.AlterLogGamma((-2, -1)),
            to_hsv=PertModel(voi.rgb_to_hsv, forward_arg_count=1),
            ch_bias=vmi.Add((-2, -1)),
            to_rgb=PertModel(voi.hsv_to_rgb, forward_arg_count=1),
            # bias=vmi.Additive(()),
            morsic_warp=vmi.MorsicTPSWarp(grid_shape=(2, 2), label_padding_mode='zeros'),
            soft_clamp=PertModel(partial(vo.soft_clamp, min_=0, max_=1, eps=0.01),
                                 forward_arg_count=1)))


class ChannelGammaHsv(PertModel):
    """Perturbs images with the shape `(..., 3, H, W)` with a gamma per RGB channel and an addend
    per HSV channel.

    Each image, i.e. each `(3, H, W)` slice, has its own perturbation parameters.
    """

    def __init__(self, forward_arg_count=None):
        super().__init__(
            vm.Seq(
                gamma=vmi.AlterLogGamma((-2, -1)),
                # mul=vmi.Multiplicative((2,3)),
                to_hsv=PertModel(voi.rgb_to_hsv, forward_arg_count=1),
                additive=vmi.Add((-2, -1), slice=(...,)),
                to_rgb=PertModel(voi.hsv_to_rgb, forward_arg_count=1),
                soft_clamp=PertModel(partial(vo.soft_clamp, min_=0, max_=1, eps=0.01),
                                     forward_arg_count=1),
                # tps=vmi.BackwardTPSWarp()
            ),
            forward_arg_count=forward_arg_count)


class Maybe(PertModel):
    def __init__(self, module, forward_arg_count=None):
        super().__init__(module, forward_arg_count=forward_arg_count)
        self.value = torch.full((), False)

    def forward(self, arg):
        return super().forward(arg) if self.value.item() else arg


class Photometric20(SeqPertModel):
    """Perturbs the hue, saturation and value of images with the shape `(..., 3, H, W)`.

    Each image, i.e. each `(3, H, W)` slice, has its own perturbation parameters. With
    `projection="scale"`, each output image is min-max rescaled on its own.
    """

    def __init__(self, clamp=False, projection=None, forward_arg_count=None):
        add_f = partial(vmi.Add, equivariant_dims=(-2, -1))
        mul_f = partial(vmi.Multiply, equivariant_dims=(-2, -1))
        modules = NameDict(to_hsv=PertModel(voi.rgb_to_hsv),
                           add_v=add_f(slice=s_[..., 2:, :, :]),
                           mul_s=mul_f(slice=s_[..., 1:2, :, :]),
                           add_h=add_f(slice=s_[..., 0:1, :, :]),
                           mul_v=mul_f(slice=s_[..., 2:, :, :]),
                           to_rgb=PertModel(voi.hsv_to_rgb),
                           shuffle=Maybe(partial(vm.shuffle, dim=-3),
                                         forward_arg_count=forward_arg_count))
        if clamp:
            modules.soft_clamp = PertModel(partial(vo.soft_clamp, min_=0, max_=1, eps=0.01),
                                           forward_arg_count=1)
        if projection == "scale":
            modules.rescale = PertModel(voi.min_max_rescale, forward_arg_count=1)

        super().__init__(**modules, forward_arg_count=forward_arg_count)


class PhotoTPS20(SeqPertModel):
    """Applies `Photometric20` and a thin-plate-spline warp to a batch of images `(N, 3, H, W)`.

    Other input shapes are rejected by `vmi.TPSWarp`.
    """

    def __init__(self, clamp=False, projection=None, forward_arg_count=None):
        super().__init__(
            photometric=Photometric20(clamp, projection=projection, forward_arg_count=1),
            tps=vmi.BackwardTPSWarp(label_interpolation_mode='nearest',
                                    label_padding_mode=-1),
            forward_arg_count=forward_arg_count)


class PhotoWarp1(SeqPertModel):
    """Applies a smooth warp and `Photometric20` to a batch of images `(N, 3, H, W)`.

    Other input shapes are rejected by `vmi.SmoothWarp`.
    """

    def __init__(self, clamp, forward_arg_count=None, sigma=3):
        super().__init__(warp=vmf.tree_partial(vmi.SmoothWarp, smooth_f=t(sigma=sigma))(),
                         photometric=Photometric20(clamp, forward_arg_count=1),
                         forward_arg_count=forward_arg_count)


class Photometric3(SeqPertModel):
    """Perturbs the hue, saturation and value of images with the shape `(..., 3, H, W)`.

    Each image, i.e. each `(3, H, W)` slice, has its own perturbation parameters.
    """

    def __init__(self, clamp, forward_arg_count=1):
        add_f = partial(vmi.Add, equivariant_dims=(-2, -1))
        mul_f = partial(vmi.Multiply, equivariant_dims=(-2, -1))
        modules = NameDict(to_hsv=PertModel(voi.rgb_to_hsv),
                           add_h=add_f(slice=s_[..., 0:1, :, :]),
                           add_s=add_f(slice=s_[..., 1:2, :, :]),
                           add_v=add_f(slice=s_[..., 2:, :, :]),
                           mul_v=mul_f(slice=s_[..., 2:, :, :]),
                           to_rgb=PertModel(voi.hsv_to_rgb))
        if clamp:
            modules.soft_clamp = PertModel(partial(vo.soft_clamp, min_=0, max_=1, eps=0.01),
                                           forward_arg_count=1)
        super().__init__(**modules, forward_arg_count=forward_arg_count)


class PhotoTPS3(SeqPertModel):
    """Applies `Photometric3` and a thin-plate-spline warp to a batch of images `(N, 3, H, W)`.

    Other input shapes are rejected by `vmi.TPSWarp`.
    """

    def __init__(self, clamp, forward_arg_count=None):
        super().__init__(photometric=Photometric3(clamp, forward_arg_count=1),
                         tps=vmi.BackwardTPSWarp(label_interpolation_mode='nearest',
                                                 label_padding_mode=-1),
                         forward_arg_count=forward_arg_count)
