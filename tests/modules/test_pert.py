import pytest
import torch
from numpy import s_

import vidlu.data.types as dt
import vidlu.modules.pert as vmp


class _EquivariantScale(vmp.EquivariantPertModel):
    param_defaults = dict(factor=dict(value=1., bounds=[0, float('inf')]))

    def forward_single(self, x):
        return x * self.factor


EQUIVARIANT_PERT_MODEL_FACTORIES = {
    "EquivariantPertModel": _EquivariantScale,
    "Space2dEquivariantPertModel": vmp.AlterLogGamma,
    "SliceEquivariantPertModel": vmp.Add,
}


def _get_param_shapes(pert_model, shape):
    x = dt.Image(torch.rand(shape, generator=torch.Generator().manual_seed(0)))
    with torch.no_grad():
        output, = pert_model((x,))
    assert torch.equal(output, x)  # default parameters
    return [tuple(param.shape) for param in pert_model.parameters()]


@pytest.mark.parametrize("model_name", EQUIVARIANT_PERT_MODEL_FACTORIES)
@pytest.mark.parametrize("negative_dims, dims, shape, param_shape", [
    ((-2, -1), (2, 3), (2, 3, 8, 8), (2, 3, 1, 1)),
    ((-1,), (3,), (2, 3, 8, 8), (2, 3, 8, 1)),
    ((-3,), (1,), (2, 3, 8, 8), (2, 1, 8, 8)),
    ((-2, -1), (3, 4), (2, 3, 3, 8, 8), (2, 3, 3, 1, 1)),
])
def test_negative_equivariant_dims_are_counted_from_the_end(model_name, negative_dims, dims, shape,
                                                            param_shape):
    make_pert_model = EQUIVARIANT_PERT_MODEL_FACTORIES[model_name]
    assert _get_param_shapes(make_pert_model(negative_dims), shape) == [param_shape]
    assert _get_param_shapes(make_pert_model(dims), shape) == [param_shape]


def test_negative_equivariant_dims_refer_to_the_slice_of_a_slice_equivariant_pert_model():
    pert_model = vmp.Multiply((-2, -1), slice=s_[..., 0:1, :, :])
    assert _get_param_shapes(pert_model, (2, 3, 3, 8, 8)) == [(2, 3, 1, 1, 1)]
