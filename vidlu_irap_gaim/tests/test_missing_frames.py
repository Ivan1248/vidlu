"""Tests of missing context frames (`irap_data.missing_frames`) in `ImageSequenceClassifier` and
in the training and evaluation steps of iRAP models."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from irap_data import (ContextWindow, compute_frame_presence, make_missing_frame_like,
                       make_sequence_color_jitter)
from test_semisup import make_tiny_irap_data
from vidlu_irap_gaim.models.classification import (ImageSequenceClassifier,
                                                   MissingFrameEmbedding)
from vidlu_irap_gaim.models.encoders import AttentionBlock, FrameEncoder, PixelStats
from vidlu_irap_gaim.models.multiscale import MultiScaleSequenceInference
from vidlu_irap_gaim.training.optim import EncoderOptimizerMaker


class _RecordingEncoder(FrameEncoder):
    """A frame encoder with batch normalization that records the frames it encodes."""

    def __init__(self, dim=4):
        super().__init__()
        self.conv = nn.Conv2d(3, dim, 1)
        self.norm = nn.BatchNorm2d(dim)
        self.encoded_frames: list[torch.Tensor] = []
        self._set_pixel_stats(PixelStats(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)))

    def encode(self, frames):
        self.encoded_frames.append(frames.detach().clone())
        feature_maps = self.norm(self.conv(frames))
        return feature_maps, feature_maps.mean(dim=(2, 3))


def _make_model(*, allow_missing_frames=True, attention=False):
    torch.manual_seed(0)
    return ImageSequenceClassifier(class_counts=(3, 4), sequence_length=3, attention=attention,
                                   allow_missing_frames=allow_missing_frames,
                                   encoder_f=_RecordingEncoder)


def _make_frames(*missing_positions: tuple[int, int]) -> torch.Tensor:
    """(2, 3, 3, 8, 8) random frames with missing frames at the (example, frame) positions."""
    frames = torch.rand(2, 3, 3, 8, 8)
    for example, frame in missing_positions:
        frames[example, frame] = make_missing_frame_like(frames[example, frame])
    return frames


def test_a_model_without_the_option_rejects_missing_frames():
    model = _make_model(allow_missing_frames=False)
    frames = _make_frames((0, 2))
    with pytest.raises(ValueError, match="allow_missing_frames=False"):
        model(frames)  # The first call builds the heads.
    model(_make_frames())
    with pytest.raises(ValueError, match="allow_missing_frames=False"):
        model(frames)


def test_a_partly_nan_frame_and_an_example_without_a_present_frame_are_rejected():
    model = _make_model()
    model(_make_frames())
    partly_nan = _make_frames()
    partly_nan[0, 1, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="not only NaN values"):
        model(partly_nan)
    with pytest.raises(ValueError, match="no present frame"):
        model(_make_frames((1, 0), (1, 1), (1, 2)))


@pytest.mark.parametrize("attention", [False, True])
def test_complete_input_gives_the_same_output_with_and_without_the_option(attention):
    frames = _make_frames()
    with_option = _make_model(attention=attention).eval()
    without_option = _make_model(attention=attention, allow_missing_frames=False).eval()
    with_option(frames), without_option(frames)  # builds the heads
    # The models differ only in the features of missing frames.
    incompatible_keys = without_option.load_state_dict(with_option.state_dict(), strict=False)
    assert incompatible_keys.missing_keys == []
    assert set(incompatible_keys.unexpected_keys) == {"missing_frame_embedding.pooled"} | (
        {"missing_frame_embedding.feature_map"} if attention else set())
    for output, expected in zip(with_option(frames), without_option(frames)):
        assert torch.equal(output, expected)


@pytest.mark.parametrize("attention", [False, True])
def test_missing_frames_are_not_encoded_and_have_the_features_of_their_position(attention):
    model = _make_model(attention=attention).eval()
    frames = _make_frames((0, 2), (1, 1))
    model(frames)  # The first call builds the heads.
    _, features = model(frames, return_features=True)

    encoder = model.frame_encoder
    # The frames of the build and of the two forward passes.
    assert [len(f) for f in encoder.encoded_frames] == [4, 4, 4]
    assert all(f.isfinite().all() for f in encoder.encoded_frames)
    # The features of missing frames start as zeros.
    pooled = features.reshape(2, 3, -1)
    assert (pooled[0, 2] == 0).all() and (pooled[1, 1] == 0).all()
    assert pooled[0, :2].ne(0).any(dim=1).all()
    assert all(output.isfinite().all() for output in model(frames))

    missing_pooled = model.missing_frame_embedding.pooled
    with torch.no_grad():
        missing_pooled.copy_(torch.randn_like(missing_pooled))
    outputs, new_features = model(frames, return_features=True)
    new_pooled = new_features.reshape(2, 3, -1)
    assert torch.equal(new_pooled[0, 2], missing_pooled[2])
    assert torch.equal(new_pooled[1, 1], missing_pooled[1])
    assert torch.equal(new_pooled[0, :2], pooled[0, :2])
    assert all(output.isfinite().all() for output in outputs)


def test_attention_over_the_feature_map_of_a_missing_frame_returns_its_features():
    embedding = MissingFrameEmbedding(sequence_length=3, pooled_dim=5, feature_map_dim=4)
    with torch.no_grad():
        embedding.feature_map.copy_(torch.randn(3, 4))
    present_feature_maps = torch.randn(4, 4, 2, 6)
    # Of the 2 * 3 frames, frame 2 of example 0 and frame 1 of example 1 are missing.
    present_indices = torch.tensor([0, 1, 3, 5])
    feature_maps = embedding.fill_feature_maps(present_feature_maps, present_indices,
                                               batch_size=2)
    assert feature_maps.shape == (6, 4, 2, 6)
    assert torch.equal(feature_maps[present_indices], present_feature_maps)
    attended = AttentionBlock(4)(feature_maps[[2, 4]])
    assert torch.allclose(attended, embedding.feature_map[[2, 1]], atol=1e-6)


def test_the_features_of_a_missing_frame_learn_only_from_examples_that_lack_it():
    model = _make_model(attention=True)
    frames = _make_frames((0, 2))
    model(frames)  # builds the heads
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    sum(output.sum() for output in model(frames)).backward()
    optimizer.step()
    embedding = model.missing_frame_embedding
    for features in (embedding.pooled, embedding.feature_map):
        assert features[2].ne(0).any()
        assert (features[:2] == 0).all()


def test_the_features_of_missing_frames_are_trained_without_weight_decay():
    model = _make_model(attention=True)
    model(_make_frames())  # builds the heads
    optimizer = EncoderOptimizerMaker(torch.optim.AdamW, trainable="none", lr=1e-4,
                                      head_lr_multiplier=10., head_weight_decay=1e-4)(model)
    embedding_parameters = list(model.missing_frame_embedding.parameters())
    assert len(embedding_parameters) == 2
    assert all(parameter.requires_grad for parameter in embedding_parameters)

    def get_group(parameters):
        ids = {id(parameter) for parameter in parameters}
        (group,) = [g for g in optimizer.param_groups if {id(p) for p in g["params"]} == ids]
        return group

    embedding_group = get_group(embedding_parameters)
    assert embedding_group["weight_decay"] == 0
    assert embedding_group["lr"] == pytest.approx(1e-3)
    other_head_parameters = [*model.heads.parameters(), *model.attn_blocks.parameters()]
    assert get_group(other_head_parameters)["weight_decay"] == 1e-4
    optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert optimized == {id(p) for p in model.head_parameters()}


def test_the_output_for_an_example_does_not_depend_on_what_other_examples_lack():
    model = _make_model(attention=True).eval()
    frames = _make_frames()
    other_frames = frames.clone()
    other_frames[1, 1:] = make_missing_frame_like(other_frames[1, 1:])
    for output, other_output in zip(model(frames), model(other_frames)):
        assert torch.allclose(output[0], other_output[0])
        assert not torch.allclose(output[1], other_output[1])


def test_multi_scale_inference_keeps_missing_frames_missing():
    model = _make_model().eval()
    model(_make_frames())
    encoder = model.frame_encoder
    num_earlier_calls = len(encoder.encoded_frames)
    probs = MultiScaleSequenceInference(model)(_make_frames((0, 1), (1, 2)))
    # Each of the 3 scales encodes only the 4 present frames.
    scale_frames = encoder.encoded_frames[num_earlier_calls:]
    assert [len(f) for f in scale_frames] == [4, 4, 4]
    assert all(f.isfinite().all() for f in scale_frames)
    assert all(p.isfinite().all() for p in probs)


def test_training_and_evaluation_steps_give_finite_losses_with_missing_frames(tmp_path):
    from vidlu.data.utils.data_loaders import auto_data_loader
    from vidlu.factories.factories import prepare_dataset
    from vidlu.training.steps import SemisupConsStep, SupervisedStep
    from vidlu_irap_gaim.losses import MultiAttributeCrossEntropyLoss
    from vidlu_irap_gaim.training.semisup import multi_attribute_kl_div_ll
    from vidlu_irap_gaim.training.steps import ColorJitterAttack, MultiScaleSupervisedStep

    data = make_tiny_irap_data(
        tmp_path, context_window=ContextWindow.optional_except_zero((0, -1, -4)))
    # As in training: preparation, then the per-example jitter of the trainer.
    jitter = make_sequence_color_jitter()
    labeled, unlabeled = (prepare_dataset(data[name]).map(jitter)
                          for name in ("train", "unlabeled_train"))
    batch = next(iter(auto_data_loader(labeled, unlabeled, batch_size=3, drop_last=True,
                                       shuffle=False, num_workers=0)))
    labeled_batch = batch[0]
    # The first train segments start the road, so they lack the frames at -1 and -4.
    assert compute_frame_presence(labeled_batch["rgb"]).tolist() == [
        [True, False, False], [True, True, False], [True, True, False]]

    model = _make_model()
    model(labeled_batch["rgb"])  # builds the heads, as `vidlu.factories.get_model` does
    trainer = SimpleNamespace(model=model, loss=MultiAttributeCrossEntropyLoss(),
                              optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                              attack=ColorJitterAttack())
    for step in (SupervisedStep(), SupervisedStep(eval=True), MultiScaleSupervisedStep()):
        assert math.isfinite(step(trainer, labeled_batch).loss)
    result = SemisupConsStep(loss_cons=multi_attribute_kl_div_ll)(trainer, batch)
    assert math.isfinite(result.loss_l) and math.isfinite(result.loss_u)
    assert all(p.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("attack_name", ["ph20_attack", "ph3_attack"])
def test_photometric_attacks_keep_missing_frames_missing(attack_name):
    from vidlu.configs import robustness
    from vidlu_irap_gaim.training.semisup import multi_attribute_kl_div_ll

    model = _make_model()
    model(_make_frames())
    frames = _make_frames((0, 2), (1, 0))
    attack = getattr(robustness, attack_name)(step_count=0, loss=multi_attribute_kl_div_ll,
                                              output_to_target=lambda target: target)
    target = tuple(output.detach() for output in model(_make_frames()))
    perturbed = attack(model, frames, target)(frames, target)[0]

    presence = compute_frame_presence(frames)
    assert torch.equal(compute_frame_presence(perturbed), presence)
    assert perturbed[~presence].isnan().all() and perturbed[presence].isfinite().all()
    # Each present frame is perturbed.
    assert (perturbed[presence] - frames[presence]).abs().flatten(1).amax(1).gt(1e-3).all()
    assert all(output.isfinite().all() for output in model(perturbed))
