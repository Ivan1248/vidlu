"""Tests of `forward_with_response_loss` on a small randomly initialized causal language model of
transformers, so that no weights or network are needed."""
import pytest
import torch

transformers = pytest.importorskip("transformers")

from vidlu_irap_gaim.vlm.finetuning.model import IGNORED_LABEL, forward_with_response_loss

VOCABULARY_SIZE = 50


def _make_model():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=VOCABULARY_SIZE, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    return transformers.LlamaForCausalLM(config)


def _make_inputs():
    """2 examples of 12 tokens: a prompt of 7 tokens, then a response of 5 tokens in the first
    example and of 3 tokens and 2 padding tokens in the second."""
    input_ids = torch.randint(0, VOCABULARY_SIZE, (2, 12))
    labels = input_ids.clone()
    labels[:, :7] = IGNORED_LABEL
    labels[1, 10:] = IGNORED_LABEL
    return input_ids, labels


def test_the_loss_and_its_gradients_are_those_of_transformers():
    model = _make_model()
    input_ids, labels = _make_inputs()

    expected_loss = model(input_ids=input_ids, labels=labels).loss
    expected_loss.backward()
    expected_grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()

    loss = forward_with_response_loss(model, labels, input_ids=input_ids).loss
    loss.backward()

    torch.testing.assert_close(loss, expected_loss)
    for p, expected_grad in zip(model.parameters(), expected_grads):
        torch.testing.assert_close(p.grad, expected_grad)


def test_the_logits_are_computed_only_where_a_label_is_predicted():
    model = _make_model()
    input_ids, labels = _make_inputs()

    outputs = forward_with_response_loss(model, labels, input_ids=input_ids)

    # Positions 6 to 10 predict the labels at positions 7 to 11, which some example has.
    assert outputs.logits.shape == (2, 5, VOCABULARY_SIZE)
    torch.testing.assert_close(outputs.logits, model(input_ids=input_ids).logits[:, 6:11])
