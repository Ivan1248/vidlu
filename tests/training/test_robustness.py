import functools
import re

import pytest
import torch
from torch import nn

import vidlu.modules as vm
import vidlu.modules.inputwise as vmi
from vidlu.configs import robustness
from vidlu.modules.losses import nll_loss_l
from vidlu.training.robustness import attacks
from vidlu.training.robustness import perturbation as pert
from vidlu.transforms.jitter import BoxMaskGenerator
from vidlu.utils.func import partial

PHOTOMETRIC_ATTACK_NAMES = ["ph20_attack", "ph3_attack"]

# Perturbation models that perturb each `(3, H, W)` slice of the input as an image
IMAGEWISE_PERT_MODEL_FACTORIES = {
    "ChannelGammaHsv": pert.ChannelGammaHsv,
    "Photometric20(projection='scale')": partial(pert.Photometric20, projection="scale",
                                                 forward_arg_count=1),
    "pmodel_attack_1": robustness.pmodel_attack_1.pert_model_f,
}

# Perturbation models that accept only a batch of images with the shape `(N, C, H, W)`
IMAGE_BATCH_PERT_MODEL_FACTORIES = {
    "Warp": vmi.Warp,
    "SmoothWarp": vmi.SmoothWarp,
    "MorsicTPSWarp": vmi.MorsicTPSWarp,
    "BackwardTPSWarp": vmi.BackwardTPSWarp,
    "PhotoTPS20": partial(pert.PhotoTPS20, forward_arg_count=1),
    "PhotoTPS3": partial(pert.PhotoTPS3, clamp=False, forward_arg_count=1),
    "PhotoWarp1": partial(pert.PhotoWarp1, clamp=False, forward_arg_count=1),
    "Alglibiwasc": pert.Alglibiwasc,
    "AlgTohchabTorbiwasc": pert.AlgTohchabTorbiwasc,
}

IMAGE_BATCH_SHAPE_ERROR = re.escape("expects a batch of images with the shape (N, C, H, W)")


def _make_images(shape):
    """Returns random images with values in [0.1, 0.9], where the soft clamp is the identity."""
    return torch.rand(shape, generator=torch.Generator().manual_seed(0)) * 0.8 + 0.1


def _make_built_pert_model(make_pert_model, x):
    pert_model = make_pert_model()
    vm.call_if_not_built(pert_model, x.clone())  # some models change their input in place
    return pert_model


def _make_photometric_pert_model(attack_name, x):
    return _make_built_pert_model(getattr(robustness, attack_name).pert_model_f, x)


# Photometric perturbation models ##################################################################

@pytest.mark.parametrize("attack_name", PHOTOMETRIC_ATTACK_NAMES)
@pytest.mark.parametrize("shape", [(2, 3, 8, 8), (2, 2, 3, 8, 8), (2, 3, 3, 8, 8)])
def test_photometric_pert_models_with_default_parameters_keep_the_input(attack_name, shape):
    x = torch.rand(shape, generator=torch.Generator().manual_seed(0))
    pert_model = _make_photometric_pert_model(attack_name, x)
    with torch.no_grad():
        assert torch.allclose(pert_model(x), x, atol=1e-6)


@pytest.mark.parametrize("attack_name", PHOTOMETRIC_ATTACK_NAMES)
@pytest.mark.parametrize("num_frames", [2, 3])
def test_photometric_pert_models_perturb_each_frame_of_a_sequence_as_an_image(attack_name,
                                                                             num_frames):
    """A batch of image sequences with the shape (B, S, 3, H, W) is perturbed as the batch of its
    B * S images, with parameters per image."""
    torch.manual_seed(0)
    sequences = torch.rand(2, num_frames, 3, 8, 8)
    images = sequences.flatten(0, 1)
    sequence_pert_model = _make_photometric_pert_model(attack_name, sequences)
    image_pert_model = _make_photometric_pert_model(attack_name, images)
    with torch.no_grad():
        getattr(robustness, attack_name).initializer(sequence_pert_model)
        for (name, sequence_param), image_param in zip(sequence_pert_model.named_parameters(),
                                                       image_pert_model.parameters()):
            assert sequence_param.shape == (2, num_frames, 1, 1, 1), name
            image_param.set_(sequence_param.flatten(0, 1).clone())
        assert torch.allclose(sequence_pert_model(sequences).flatten(0, 1),
                              image_pert_model(images), atol=1e-6)


def test_the_channel_shuffle_of_photometric20_permutes_the_channels_of_each_image():
    sequences = torch.rand(2, 3, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    pert_model = _make_photometric_pert_model("ph20_attack", sequences)
    pert_model.shuffle.value = torch.tensor(True)
    with torch.no_grad():
        shuffled = pert_model(sequences)
    assert torch.allclose(shuffled.sort(dim=-3).values, sequences.sort(dim=-3).values, atol=1e-6)


# Perturbation models on batches of image sequences ################################################

@pytest.mark.parametrize("model_name", ["ChannelGammaHsv", "pmodel_attack_1"])
@pytest.mark.parametrize("shape", [(2, 3, 8, 8), (2, 2, 3, 8, 8), (2, 3, 3, 8, 8)])
def test_imagewise_pert_models_with_default_parameters_keep_the_input(model_name, shape):
    x = _make_images(shape)
    pert_model = _make_built_pert_model(IMAGEWISE_PERT_MODEL_FACTORIES[model_name], x)
    with torch.no_grad():
        assert torch.allclose(pert_model(x.clone()), x, atol=1e-6)


@pytest.mark.parametrize("model_name", IMAGEWISE_PERT_MODEL_FACTORIES)
@pytest.mark.parametrize("num_frames", [2, 3])
def test_imagewise_pert_models_perturb_each_frame_of_a_sequence_as_an_image(model_name,
                                                                           num_frames):
    """A batch of image sequences with the shape (B, S, 3, H, W) is perturbed as the batch of its
    B * S images, with parameters per image."""
    torch.manual_seed(0)
    sequences = _make_images((2, num_frames, 3, 8, 8))
    images = sequences.flatten(0, 1)
    make_pert_model = IMAGEWISE_PERT_MODEL_FACTORIES[model_name]
    sequence_pert_model = _make_built_pert_model(make_pert_model, sequences)
    image_pert_model = _make_built_pert_model(make_pert_model, images)
    with torch.no_grad():
        for (name, sequence_param), image_param in zip(sequence_pert_model.named_parameters(),
                                                       image_pert_model.parameters()):
            assert sequence_param.shape[:2] == (2, num_frames), name
            assert sequence_param.shape[-2:] == (1, 1), name
            sequence_param.add_(0.1 * torch.randn(sequence_param.shape))
            image_param.set_(sequence_param.flatten(0, 1).clone())
        perturbed_sequences = sequence_pert_model(sequences.clone())
        assert not torch.allclose(perturbed_sequences, sequences, atol=1e-3)
        assert torch.allclose(perturbed_sequences.flatten(0, 1), image_pert_model(images.clone()),
                              atol=1e-6)


def test_alter_gamma_keeps_its_input_and_has_finite_gradients_at_zero():
    """The input is a leaf that requires a gradient, which an in-place change would reject."""
    x = torch.zeros(2, 3, 4, 4).requires_grad_()
    pert_model = vmi.AlterGamma((-2, -1))
    vm.call_if_not_built(pert_model, x)
    with torch.no_grad():
        pert_model.gamma.fill_(0.5)
    pert_model(x).sum().backward()
    assert torch.equal(x, torch.zeros_like(x))
    assert x.grad.isfinite().all() and pert_model.gamma.grad.isfinite().all()


def test_the_scale_projection_of_photometric20_rescales_each_image():
    sequences = _make_images((2, 3, 3, 8, 8))
    pert_model = _make_built_pert_model(
        IMAGEWISE_PERT_MODEL_FACTORIES["Photometric20(projection='scale')"], sequences)
    with torch.no_grad():
        rescaled = pert_model(sequences)
    assert torch.equal(rescaled.amin((-3, -2, -1)), torch.zeros(2, 3))
    assert torch.equal(rescaled.amax((-3, -2, -1)), torch.ones(2, 3))


@pytest.mark.parametrize("model_name", IMAGE_BATCH_PERT_MODEL_FACTORIES)
def test_image_batch_pert_models_with_default_parameters_keep_the_input(model_name):
    x = _make_images((2, 3, 8, 8))
    pert_model = _make_built_pert_model(IMAGE_BATCH_PERT_MODEL_FACTORIES[model_name], x)
    with torch.no_grad():
        assert torch.allclose(pert_model(x), x, atol=1e-5)


@pytest.mark.parametrize("model_name", IMAGE_BATCH_PERT_MODEL_FACTORIES)
@pytest.mark.parametrize("shape", [(2, 2, 3, 8, 8), (2, 3, 3, 8, 8), (3, 8, 8)])
def test_image_batch_pert_models_reject_other_input_shapes(model_name, shape):
    pert_model = IMAGE_BATCH_PERT_MODEL_FACTORIES[model_name]()
    with pytest.raises(ValueError, match=IMAGE_BATCH_SHAPE_ERROR):
        pert_model(_make_images(shape))


@pytest.mark.parametrize("model_name", ["Warp", "SmoothWarp", "MorsicTPSWarp", "BackwardTPSWarp"])
def test_an_image_batch_pert_model_rejects_image_sequences_after_it_is_built(model_name):
    images = _make_images((2, 3, 8, 8))
    pert_model = _make_built_pert_model(IMAGE_BATCH_PERT_MODEL_FACTORIES[model_name], images)
    with pytest.raises(ValueError, match=IMAGE_BATCH_SHAPE_ERROR):
        pert_model(_make_images((2, 3, 3, 8, 8)))


@pytest.mark.parametrize("combination", ["pairs", "roll"])
def test_cutmix_rejects_image_sequences(combination):
    pert_model = vmi.CutMix(BoxMaskGenerator(prop_range=0.5), combination=combination)
    with pytest.raises(ValueError, match=re.escape("(N, C, H, W) or (N, H, W)")):
        pert_model(_make_images((2, 3, 3, 8, 8)))


def test_batch_rand_augment_rejects_image_sequences():
    with pytest.raises(ValueError, match=IMAGE_BATCH_SHAPE_ERROR):
        robustness.BatchRandAugment(3, 4)(_make_images((2, 3, 3, 8, 8)))


# Iterative attacks ################################################################################

PERTURBATION_BOUND = 0.1  # maximum absolute difference between a perturbed and an original element

ITERATIVE_ATTACK_FACTORIES = {
    "PertModelAttack": partial(attacks.PertModelAttack, pert_model_f=partial(vmi.Add, ()),
                               initializer=None, projection=PERTURBATION_BOUND, step_size=0.01,
                               step_count=2),
    "PGDAttackOld": partial(attacks.PGDAttackOld, eps=PERTURBATION_BOUND, step_count=2,
                            rand_init=False),
    "PGDAttack": partial(attacks.PGDAttack, eps=PERTURBATION_BOUND, step_count=2, rand_init=False),
}


def _make_classification_problem():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 5))
    x, y = torch.rand(2, 3, 4, 4) * 0.5 + 0.25, torch.tensor([1, 3])
    return model, x, y


def _compute_loss(model, x, y):
    with torch.no_grad():
        return nll_loss_l(model(x), y).sum().item()


@pytest.mark.parametrize("attack_name", list(ITERATIVE_ATTACK_FACTORIES))
def test_iterative_attacks_increase_the_loss_within_the_bound(attack_name):
    model, x, y = _make_classification_problem()
    x_adv = ITERATIVE_ATTACK_FACTORIES[attack_name]().perturb(model, x, y)[0]
    perturbation_size = (x_adv - x).abs().max().item()
    assert 0 < perturbation_size <= PERTURBATION_BOUND + 1e-6
    assert _compute_loss(model, x_adv, y) > _compute_loss(model, x, y)


@pytest.mark.parametrize("attack_name", list(ITERATIVE_ATTACK_FACTORIES))
def test_iterative_attacks_without_a_loss_mask_accept_a_loss_per_pixel(attack_name):
    """The loss has the shape (N, H, W) with W != N, which an unmasked loss has to keep."""
    torch.manual_seed(0)
    model = nn.Conv2d(3, 5, 1)
    x, y = torch.rand(2, 3, 4, 3) * 0.5 + 0.25, torch.randint(5, (2, 4, 3))
    x_adv = ITERATIVE_ATTACK_FACTORIES[attack_name]().perturb(model, x, y)[0]
    assert _compute_loss(model, x_adv, y) > _compute_loss(model, x, y)


@pytest.mark.parametrize("attack_name", ["PGDAttackOld", "PGDAttack"])
def test_iterative_attacks_without_a_loss_mask_can_stop_on_success(attack_name):
    model, x, y = _make_classification_problem()
    attack = ITERATIVE_ATTACK_FACTORIES[attack_name](stop_on_success=True)
    x_adv = attack.perturb(model, x, y)[0]
    assert x_adv.shape == x.shape


def test_a_pert_model_attack_within_the_bounds_does_not_warn_about_them(recwarn):
    model, x, y = _make_classification_problem()
    ITERATIVE_ATTACK_FACTORIES["PertModelAttack"]().perturb(model, x, y)
    assert not [w for w in recwarn if "does not limit input values" in str(w.message)]


def test_the_optimizer_factory_of_pgd_attack_is_not_bound_to_the_attack():
    """From Python 3.14 on, a `functools.partial` class attribute read through an instance is a
    bound method."""
    assert isinstance(attacks.PGDAttack().optim_f, functools.partial)
