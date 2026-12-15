"""Tests of the linear probes: the trainer configurations with a fixed backbone, and the probe on
frame features computed once (`frame_features`), with tiny encoders and data, without a GPU."""

import json
from functools import partial
from types import SimpleNamespace

import cv2
import irap_evaluation as ie
import numpy as np
import pytest
import torch
from torch import nn

from irap_data import ContextWindow, compute_frame_presence
from test_semisup import make_tiny_irap_data
from vidlu.data import DataLoader
from vidlu.factories.factories import prepare_dataset
from vidlu.utils.func import ObjectUpdatree
from vidlu_irap_gaim.frame_features import (FRAME_FEATURE_DIR_NAME, extract_frame_features,
                                            make_frame_feature_data)
from vidlu_irap_gaim.models.classification import ImageSequenceClassifier
from vidlu_irap_gaim.models.encoders import (FrameEncoder, PixelStats, PrecomputedFeatureEncoder,
                                             ResNetEncoder)
from vidlu_irap_gaim.training.configs import (irap_frame_feature_linear_probe, irap_linear_probe,
                                              irap_vit_linear_probe)
from vidlu_irap_gaim.training.extensions import VisualizationExtension

PADDED_WINDOW = ContextWindow.optional_except_zero((0, -1, -4))


# Fixed backbone ###################################################################################

def _make_resnet_classifier():
    torch.manual_seed(0)
    model = ImageSequenceClassifier(
        class_counts=(3, 4), sequence_length=2,
        encoder_f=partial(ResNetEncoder, pretrained=False,
                          pixel_stats=PixelStats(mean=(0.5,) * 3, std=(0.25,) * 3)))
    model(torch.rand(2, 2, 3, 64, 64))  # builds the heads
    return model


def _get_optimized_ids(optimizer) -> set[int]:
    return {id(p) for group in optimizer.param_groups for p in group["params"]}


def _clone_state(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _changed_keys(module: nn.Module, state: dict[str, torch.Tensor]) -> set[str]:
    return {k for k, v in module.state_dict().items() if not torch.equal(v, state[k])}


def _do_training_step(model, optimizer):
    model.train()
    optimizer.zero_grad()
    sum(output.sum() for output in model(torch.rand(4, 2, 3, 64, 64))).backward()
    optimizer.step()


def test_the_linear_probe_trains_only_the_heads_and_keeps_a_resnet_fixed():
    model = _make_resnet_classifier()
    optimizer = irap_linear_probe["optimizer_f"](model)
    assert _get_optimized_ids(optimizer) == {id(p) for p in model.head_parameters()}
    encoder_state, head_state = _clone_state(model.frame_encoder), _clone_state(model.heads)

    _do_training_step(model, optimizer)

    # The batch normalization of the backbone and of its pretrained SPP keeps its statistics.
    assert not model.frame_encoder.training and model.heads.training
    assert _changed_keys(model.frame_encoder, encoder_state) == set()
    assert _changed_keys(model.heads, head_state) != set()


def test_the_vit_linear_probe_trains_the_spp_of_a_resnet_and_updates_its_statistics():
    """`irap_vit_linear_probe` trains what `trainable='pool'` selects, which for a ResNet is its
    SPP, and leaves the backbone in training mode."""
    model = _make_resnet_classifier()
    optimizer = irap_vit_linear_probe["optimizer_f"](model)
    spp_parameters = list(model.frame_encoder.resnet.spp.parameters())
    assert _get_optimized_ids(optimizer) == {id(p) for p in
                                              [*spp_parameters, *model.head_parameters()]}
    encoder_state = _clone_state(model.frame_encoder)

    _do_training_step(model, optimizer)

    changed = _changed_keys(model.frame_encoder, encoder_state)
    # The parameters of the backbone stay, but its batch-normalization statistics change.
    assert all(k.endswith(("running_mean", "running_var", "num_batches_tracked"))
               for k in changed if not k.startswith("resnet.spp."))
    assert "resnet.bn1.running_mean" in changed
    assert "resnet.spp.spp.spp_bn.conv.weight" in changed


def test_a_fixed_encoder_is_in_evaluation_mode_until_it_is_trained_again():
    model = _make_resnet_classifier()
    model.train()
    model.set_encoder_trainable("none")
    assert not model.frame_encoder.training
    model.train()
    assert not any(m.training for m in model.frame_encoder.modules())
    model.set_encoder_trainable("all")
    model.train()
    assert all(m.training for m in model.frame_encoder.modules())


def test_the_learning_rate_of_the_probe_is_an_argument_of_the_trainer_string():
    """As `run.py` applies `irap_gaim.irap_linear_probe,optimizer_f=ot(lr=1e-2)`."""
    config = ObjectUpdatree(optimizer_f=ObjectUpdatree(lr=1e-2)).apply(irap_linear_probe)
    model = _make_resnet_classifier()
    assert {group["lr"] for group in config.optimizer_f(model).param_groups} == {1e-2}
    assert irap_linear_probe.optimizer_f.lr == 1e-3


def test_the_frame_feature_probe_differs_from_the_probe_only_in_what_needs_images():
    assert irap_frame_feature_linear_probe.jitter is None
    assert irap_frame_feature_linear_probe.optimizer_f is irap_linear_probe.optimizer_f
    assert list(irap_frame_feature_linear_probe.extension_fs) == [
        ext for ext in irap_linear_probe.extension_fs if ext is not VisualizationExtension]
    assert VisualizationExtension in irap_linear_probe.extension_fs


# Frame features ###################################################################################

class _TinyEncoder(FrameEncoder):
    """A frame encoder with batch normalization that counts the frames it encodes."""

    def __init__(self, dim=5):
        super().__init__()
        self.conv = nn.Conv2d(3, dim, 3)
        self.norm = nn.BatchNorm2d(dim)
        self.num_encoded_frames = 0
        self._set_pixel_stats(PixelStats(mean=(0.5,) * 3, std=(0.25,) * 3))

    def encode(self, frames):
        self.num_encoded_frames += len(frames)
        feature_maps = self.norm(self.conv(frames)).relu()
        return feature_maps, feature_maps.mean(dim=(2, 3))


def _make_data(root):
    """The tiny iRAP data of `test_semisup` with random images and the padded window, so that
    the first train segments have missing frames."""
    data = make_tiny_irap_data(root, context_window=PADDED_WINDOW)
    rng = np.random.default_rng(0)
    for path in (root / "DATA" / "images").glob("*.png"):
        cv2.imwrite(str(path), rng.integers(0, 256, (12, 16, 3), dtype=np.uint8))
    return data


class _StubTrainer:
    eval_batch_size = 3

    def __init__(self, model):
        self.model = model

    def get_data_loader(self, dataset, *, batch_size, drop_last, shuffle):
        return DataLoader(dataset, batch_size=batch_size, num_workers=0, shuffle=shuffle,
                          drop_last=drop_last)

    def prepare_batch(self, batch):
        return batch


def _make_stub_experiment(data, model):
    return SimpleNamespace(data={name: prepare_dataset(ds) for name, ds in data.items()},
                           trainer=_StubTrainer(model),
                           cpman=SimpleNamespace(experiment_name="base",
                                                 loaded_checkpoint_name=None))


def _stack_field(dataset, field) -> torch.Tensor:
    return torch.stack([example[field] for example in dataset])


def test_the_probe_on_frame_features_gives_the_outputs_of_the_model_with_the_backbone(tmp_path):
    data = _make_data(tmp_path)
    torch.manual_seed(0)
    model = ImageSequenceClassifier(class_counts=(2, 3), sequence_length=3,
                                    allow_missing_frames=True, encoder_f=_TinyEncoder)
    images = _stack_field(prepare_dataset(data["train"]), "rgb")
    model(images)  # builds the heads
    model.train()
    model(images)  # changes the statistics of batch normalization from their initial values
    with torch.no_grad():
        model.missing_frame_embedding.pooled.copy_(torch.randn(3, 5))
    exp = _make_stub_experiment(data, model)

    feature_dir = extract_frame_features(exp, output_cache_root=tmp_path / "cache")

    # Each frame of a window is encoded once, also those of other splits, e.g. the train
    # frames that val reads.
    num_frames = len(list((feature_dir / FRAME_FEATURE_DIR_NAME).glob("[!_]*.npy")))
    assert num_frames == len(data["train"]) + 2 + 3  # with val, test and unlabeled_train
    probe_data = make_frame_feature_data(data, feature_dir=feature_dir)
    assert list(probe_data) == list(data)
    assert probe_data["val"].info["dataset_name"] == data["val"].info["dataset_name"]
    features = _stack_field(probe_data["train"], "frame_features")
    assert features.shape == (len(data["train"]), 3, 5)
    is_present = compute_frame_presence(images)
    assert not is_present.all()
    assert torch.equal(features.isnan().all(dim=2), ~is_present)
    assert torch.equal(_stack_field(probe_data["train"], "target"),
                       _stack_field(data["train"], "target"))

    probe = ImageSequenceClassifier(class_counts=(2, 3), sequence_length=3,
                                    allow_missing_frames=True,
                                    encoder_f=PrecomputedFeatureEncoder)
    probe(features)  # builds the heads
    probe.load_state_dict({k: v for k, v in model.state_dict().items()
                           if not k.startswith("frame_encoder.")})
    model.eval(), probe.eval()
    with torch.no_grad():
        for output, probe_output in zip(model(images), probe(features), strict=True):
            assert torch.allclose(output, probe_output, atol=1e-5)


def test_frame_features_are_extracted_once_and_cover_the_windows(tmp_path):
    data = _make_data(tmp_path)
    model = ImageSequenceClassifier(class_counts=(2, 3), sequence_length=3,
                                    allow_missing_frames=True, encoder_f=_TinyEncoder)
    model(_stack_field(prepare_dataset(data["train"]), "rgb"))  # builds the heads
    encoder = model.frame_encoder
    val_exp = _make_stub_experiment({"val": data["val"]}, model)
    num_frames_before = encoder.num_encoded_frames

    val_feature_dir = extract_frame_features(val_exp, output_cache_root=tmp_path / "cache")
    num_val_frames = encoder.num_encoded_frames - num_frames_before
    assert num_val_frames == 3  # V0, T9 and T6
    # The val windows are covered, but not those of train.
    make_frame_feature_data({"val": data["val"]}, feature_dir=val_feature_dir)
    with pytest.raises(RuntimeError, match="have no features"):
        make_frame_feature_data(data, feature_dir=val_feature_dir)

    # Extracting again extracts nothing, and features of another dtype are refused.
    assert extract_frame_features(val_exp, output_cache_root=tmp_path / "cache") == (
        val_feature_dir)
    assert encoder.num_encoded_frames - num_frames_before == num_val_frames
    with pytest.raises(RuntimeError, match="feat_dtype"):
        extract_frame_features(val_exp, output_cache_root=tmp_path / "cache",
                               feat_dtype="float16")
    # Another checkpoint is another cache.
    val_exp.cpman.loaded_checkpoint_name = "2_2_0.611"
    assert extract_frame_features(val_exp, output_cache_root=tmp_path / "cache") != (
        val_feature_dir)


def test_frame_feature_data_needs_a_frame_feature_cache(tmp_path):
    data = _make_data(tmp_path)
    with pytest.raises(RuntimeError, match="not a cache directory"):
        make_frame_feature_data(data, feature_dir=tmp_path)
    (tmp_path / "provenance.json").write_text(json.dumps({"format_version": 2}))
    with pytest.raises(RuntimeError, match="format version 2"):
        make_frame_feature_data(data, feature_dir=tmp_path)


# The experiment ###################################################################################

def _make_stub_dirs(root):
    dirs = SimpleNamespace(datasets=root / "datasets", cache=root / "cache",
                           saved_states=root / "saved_states", pretrained=root / "pretrained",
                           experiments=root / "experiments")
    for d in vars(dirs).values():
        d.mkdir()
    return dirs


# The attributes of the tiny data, for the metrics and the class weights, whose default is those of
# iRAP-BH.
TINY_ATTRS_STR = "attrs_to_include=('A','B')"


def _make_experiment_args(data_str, model_str, trainer_str, resume):
    from vidlu.experiments.experiment import TrainingExperimentFactoryArgs

    return TrainingExperimentFactoryArgs(
        data=data_str, input_adapter="id", model=model_str,
        trainer=f"{trainer_str},{TINY_ATTRS_STR}",
        metrics=f"irap_gaim.get_irap_metrics(data.val,{TINY_ATTRS_STR})", params=None, attach="[]",
        imports="irap_gaim=vidlu_irap_gaim", pre="", experiment_suffix="", quick_eval_count=100,
        resume=resume, tracker=None, device="cpu", verbosity=1, deterministic=False,
        factory_version=2, distributed=False, seed=0)


def _make_model_str(encoder_str):
    return ("irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,"
            "sequence_length=3,"
            "allow_missing_frames=data.train.info.context_window.has_optional_offsets,"
            f"encoder_f={encoder_str}")


def test_the_probe_on_frame_features_is_an_experiment_with_prediction_files(tmp_path):
    from vidlu.experiments.experiment import open_experiment, seed_rngs
    from vidlu.training import get_training_data
    from vidlu_irap_gaim.tools import inference

    make_tiny_irap_data(tmp_path, context_window=PADDED_WINDOW)  # writes the files
    dirs = _make_stub_dirs(tmp_path)
    image_data_str = (
        f"d=irap_gaim.make_irap_data(dataset_dir='{(tmp_path / 'DATA').as_posix()}',"
        f"metadata_dir='{(tmp_path / 'DATA_METADATA').as_posix()}',"
        f"context_window=irap_gaim.ContextWindow.optional_except_zero((0,-1,-4)),"
        f"input_dim_rgb=(16,12,3),dataset_name='iRAP-BH')")

    # The features of the pretrained backbone, without training.
    seed_rngs(0)
    with open_experiment(_make_experiment_args(
            f"{image_data_str}; data=dict(d, val_quick=d.val)",
            _make_model_str("partial(irap_gaim.ResNetEncoder,pretrained=False,"
                            "pixel_stats=data.train.info.pixel_stats)"),
            "irap_gaim.irap_linear_probe", resume=None), dirs) as exp:
        feature_dir = extract_frame_features(exp, dirs=dirs)

    probe_data_str = (f"{image_data_str}; f=irap_gaim.make_frame_feature_data(d,"
                      f"feature_dir='{feature_dir.as_posix()}'); data=dict(f, val_quick=f['val'])")
    probe_model_str = _make_model_str("irap_gaim.PrecomputedFeatureEncoder")
    probe_trainer_str = ("irap_gaim.irap_frame_feature_linear_probe,epoch_count=2,eval_count=2,"
                         "batch_size=4,eval_batch_size=4,optimizer_f=ot(lr=1e-2)")
    seed_rngs(0)
    with open_experiment(_make_experiment_args(probe_data_str, probe_model_str,
                                               probe_trainer_str, resume=None), dirs) as exp:
        assert {group["lr"] for group in exp.trainer.optimizer.param_groups} == {1e-2}
        # The 2100 SPP features of each of the 3 frames of ResNet-18.
        assert exp.trainer.model.heads[0].in_features == 3 * 2100
        exp.trainer.train(*get_training_data(exp.data).values(), restart=False)

    with open_experiment(_make_experiment_args(probe_data_str, probe_model_str,
                                               probe_trainer_str, resume="strict"), dirs) as exp:
        inference.run(exp, split="val", save_images=False, save_predictions=True,
                      method_name="ResNet-18-linBH-c0,-1,-4", other_training_datasets=[])
        output_dir = exp.cpman.experiment_dir / "inference_output"
    predictions = ie.read_predictions(
        output_dir / ie.make_prediction_file_name("ResNet-18-linBH-c0,-1,-4", 0, "val"))
    assert predictions.segment_ids == ("V0",)
    model = predictions.header.model
    assert (model.training_splits, model.early_stopping_splits) == (("train",), ())
    assert model.details["optional_context_offsets"] == [-1, -4]
