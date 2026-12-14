"""Tests of `_BaseVLMClassifier.without_adapter` and of `run_zero_shot_eval`, which evaluates the
experiment's model with it, on a small randomly initialized causal language model of transformers
with a LoRA adapter, so that no weights or network are needed."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from vidlu_irap_gaim.vlm.finetuning import predictor
from vidlu_irap_gaim.vlm.finetuning.model import _BaseVLMClassifier

INPUT_IDS = torch.tensor([[1, 5, 7, 2, 9]])


class _Classifier(_BaseVLMClassifier):
    """A loaded classifier around a given model."""

    def __init__(self, model, *, use_lora):
        super().__init__(model_id="tiny-llama", use_lora=use_lora)
        self._model = model
        self._loaded = True

    def logits(self):
        with torch.no_grad():
            return self._model(input_ids=INPUT_IDS).logits


def _make_model():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
    return transformers.LlamaForCausalLM(config).eval()


def _make_classifier_with_adapter():
    """The classifier, with a LoRA adapter that changes the outputs, and the logits of the
    pretrained model."""
    model = _make_model()
    with torch.no_grad():
        pretrained_logits = model(input_ids=INPUT_IDS).logits
    model = peft.get_peft_model(model, peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
    # LoRA starts as the identity (B = 0); a trained adapter does not.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_()
    return _Classifier(model, use_lora=True), pretrained_logits


def test_without_the_adapter_the_model_is_the_pretrained_one():
    classifier, pretrained_logits = _make_classifier_with_adapter()
    assert not torch.allclose(classifier.logits(), pretrained_logits), "the adapter is used"

    with classifier.without_adapter():
        torch.testing.assert_close(classifier.logits(), pretrained_logits)

    assert not torch.allclose(classifier.logits(), pretrained_logits), "the adapter is back"


def test_a_classifier_without_an_adapter_is_unchanged():
    classifier = _Classifier(_make_model(), use_lora=False)
    logits = classifier.logits()

    with classifier.without_adapter():
        torch.testing.assert_close(classifier.logits(), logits)


# `DataParallel` stands in for the `DistributedDataParallel` of distributed training, which needs a
# process group: `unwrap_from_data_parallel` unwraps both.
@pytest.mark.parametrize("wrap", [lambda m: m, torch.nn.DataParallel])
def test_zero_shot_evaluation_uses_the_experiments_model_without_its_adapter(monkeypatch, wrap):
    """No second copy of the base model is loaded: for a 27B model, two do not leave room for
    generation on a 48 GiB GPU. A wrapped model is unwrapped."""
    classifier, pretrained_logits = _make_classifier_with_adapter()
    evaluations = []

    def run_eval(evaluated, data, split_prefix, output_dir, model_info, **kwargs):
        evaluations.append(dict(classifier=evaluated, logits=evaluated.logits(),
                                output_dir=output_dir, method_name=model_info.method_name))
        return "results"

    monkeypatch.setattr(predictor, "run_eval", run_eval)
    experiment = SimpleNamespace(trainer=SimpleNamespace(model=wrap(classifier)), data={},
                                 cpman=SimpleNamespace(experiment_dir=Path("experiment")))

    assert predictor.run_zero_shot_eval(experiment, "val", output_subdir="zs") == "results"

    (evaluation,) = evaluations
    assert evaluation["classifier"] is classifier
    torch.testing.assert_close(evaluation["logits"], pretrained_logits)
    assert evaluation["output_dir"] == Path("experiment") / "zs"
    assert evaluation["method_name"] == "tiny-llama"
    assert not torch.allclose(classifier.logits(), pretrained_logits), "the adapter is back"
