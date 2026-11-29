"""Tests of the selection of hard pseudo-labels, on the fly and offline."""

import numpy as np
import pytest
import torch

from vidlu_irap_gaim.tools.generate_pseudo_labels import generate_pseudo_labels
from vidlu_irap_gaim.training.semisup import (get_hard_pseudo_labels,
                                              get_log_odds_and_predictions,
                                              select_class_balanced)


def test_hard_pseudo_labels_keep_probabilities_above_the_threshold():
    # Maximum probabilities: 0.5 (a tie) for the first example, ~0.88 for the second.
    logits = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    labels = get_hard_pseudo_labels((logits,), conf_thresh=0.5)
    assert labels.tolist() == [[-1], [0]]


def test_temperature_changes_which_labels_are_kept():
    logits = torch.tensor([[2.0, 0.0]])  # maximum probability ~0.88
    assert get_hard_pseudo_labels((logits,), temperature=1.0, conf_thresh=0.8).item() == 0
    assert get_hard_pseudo_labels((logits,), temperature=4.0, conf_thresh=0.8).item() == -1


def test_log_odds_rank_predictions_that_saturate_the_probability():
    logits = torch.tensor([[40.0, 0.0, -1.0], [-1.0, 30.0, 0.0]])
    log_odds, predictions = get_log_odds_and_predictions((logits,))
    assert torch.softmax(logits, dim=1).max(dim=1).values.tolist() == [1.0, 1.0]
    assert torch.log_softmax(logits, dim=1).max(dim=1).values.tolist() == [0.0, 0.0]
    assert log_odds[0, 0] > log_odds[1, 0]
    assert predictions.tolist() == [[0], [1]]


def test_log_odds_give_the_maximum_probability():
    logits = torch.randn(5, 4) * 3
    log_odds, _ = get_log_odds_and_predictions((logits,), temperature=2.0)
    expected = torch.softmax(logits / 2.0, dim=1).max(dim=1).values
    assert torch.allclose(torch.sigmoid(log_odds[:, 0]), expected)


def test_class_balanced_selection_keeps_a_fraction_of_each_predicted_class():
    # Attribute 0: class 0 predicted 5 times, class 1 twice; attribute 1: class 2 always.
    predictions = np.array([[0, 2], [0, 2], [0, 2], [0, 2], [0, 2], [1, 2], [1, 2]])
    confidences = np.array([[0.1, 7], [0.5, 6], [0.3, 5], [0.9, 4], [0.2, 3],
                            [0.05, 2], [0.01, 1]], dtype=np.float32)

    mask = select_class_balanced(predictions, confidences, kept_fraction=0.2)

    # ceil(0.2 * 5) = 1 of class 0, ceil(0.2 * 2) = 1 of class 1, ceil(0.2 * 7) = 2 of class 2.
    assert np.flatnonzero(mask[:, 0]).tolist() == [3, 5]
    assert np.flatnonzero(mask[:, 1]).tolist() == [0, 1]


def test_class_balanced_selection_breaks_ties_by_example_order():
    mask = select_class_balanced(np.zeros((4, 1), dtype=int), np.zeros((4, 1)), kept_fraction=0.5)
    assert mask[:, 0].tolist() == [True, True, False, False]


@pytest.mark.parametrize("kept_fraction", [0.0, 1.5])
def test_class_balanced_selection_rejects_an_invalid_fraction(kept_fraction):
    with pytest.raises(ValueError, match="kept_fraction"):
        select_class_balanced(np.zeros((2, 1), dtype=int), np.zeros((2, 1)), kept_fraction)


class _FixedLogitsModel(torch.nn.Module):
    """Returns the logits stored for each input index, for one 2-class and one 3-class
    attribute."""

    def __init__(self, logits_a, logits_b):
        super().__init__()
        self.logits_a, self.logits_b = logits_a, logits_b
        self._dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        indices = x.long()
        return self.logits_a[indices], self.logits_b[indices]


def _model_and_dataset():
    torch.manual_seed(0)
    num_examples = 10
    model = _FixedLogitsModel(torch.randn(num_examples, 2) * 3, torch.randn(num_examples, 3) * 3)
    dataset = [dict(rgb=torch.tensor(i), segment_id=f"s{i}") for i in range(num_examples)]
    return model, dataset


def test_offline_fixed_threshold_matches_the_on_the_fly_selection():
    model, dataset = _model_and_dataset()
    result = generate_pseudo_labels(model, dataset, conf_thresh=0.9, batch_size=4, device="cpu")

    expected = get_hard_pseudo_labels((model.logits_a, model.logits_b), conf_thresh=0.9)
    assert result["labels"].tolist() == expected.tolist()
    assert result["segment_ids"].tolist() == [f"s{i}" for i in range(10)]


def test_offline_class_balanced_selection():
    model, dataset = _model_and_dataset()
    result = generate_pseudo_labels(model, dataset, kept_fraction=0.2, batch_size=4,
                                    device="cpu")

    log_odds, predictions = get_log_odds_and_predictions((model.logits_a, model.logits_b))
    mask = select_class_balanced(predictions.numpy(), log_odds.numpy(), 0.2)
    assert result["labels"].tolist() == np.where(mask, predictions.numpy(), -1).tolist()
    assert np.allclose(result["confidences"], torch.sigmoid(log_odds).numpy())


@pytest.mark.parametrize("kwargs", [{}, dict(conf_thresh=0.5, kept_fraction=0.2)])
def test_offline_selection_needs_exactly_one_rule(kwargs):
    model, dataset = _model_and_dataset()
    with pytest.raises(ValueError, match="Exactly one"):
        generate_pseudo_labels(model, dataset, device="cpu", **kwargs)


def _load_pipeline_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[2] / "scripts" / "run_pseudolabel_pipeline.py"
    spec = importlib.util.spec_from_file_location("run_pseudolabel_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_generate_phase(monkeypatch, *cli_args) -> list[str]:
    """The `run.py` command of the generate phase of the pipeline script."""
    pipeline = _load_pipeline_script()
    commands = []
    monkeypatch.setattr(pipeline, "_run", commands.append)
    monkeypatch.setattr(pipeline, "_check_supervised_exists", lambda args: None)
    monkeypatch.setattr("sys.argv", ["run_pseudolabel_pipeline.py", "--phases", "generate",
                                     "--mode", "offline", "--pseudo-labels", "p.npz", *cli_args])
    pipeline.main()
    [command] = commands
    return command


@pytest.mark.parametrize("cli_args, expected_selection", [
    (["--conf-thresh", "0.9"], dict(conf_thresh=0.9)),
    (["--kept-fraction", "0.2"], dict(kept_fraction=0.2))])
def test_pipeline_generate_phase_calls_run_pipeline(monkeypatch, cli_args, expected_selection):
    """The `-m` expression of the generate phase is evaluated by `run.py test`."""
    command = _run_generate_phase(monkeypatch, *cli_args)

    module_name, _, expression = command[command.index("-m") + 1].partition(":")
    calls = []
    eval(expression, {"run_pipeline": lambda e, output, **kwargs: calls.append((output, kwargs)),
                      "e": None})
    assert module_name == "vidlu_irap_gaim.tools.generate_pseudo_labels"
    assert calls == [("p.npz", dict(expected_selection, temperature=1.0))]


def test_pipeline_kept_fraction_needs_offline_mode(monkeypatch):
    pipeline = _load_pipeline_script()
    # "both" includes the offline mode, but also the on-the-fly mode.
    monkeypatch.setattr("sys.argv", ["run_pseudolabel_pipeline.py", "--kept-fraction", "0.2",
                                     "--mode", "both"])
    with pytest.raises(SystemExit, match="--mode offline"):
        pipeline.main()


def test_pipeline_generate_phase_opens_the_teacher_experiment(monkeypatch):
    """`-r best` finds the teacher only with the arguments it was trained with, which are part of
    the experiment ID."""
    command = _run_generate_phase(monkeypatch, "--data-supervised", "TEACHER_DATA",
                                  "--trainer-supervised", "TEACHER_TRAINER", "--name", "x")

    test_index = command.index("test")
    assert command[test_index + 1] == "TEACHER_DATA"
    assert command[test_index + 4] == "TEACHER_TRAINER"
    assert command[command.index("-e") + 1] == "x_supervised"
    assert command[command.index("-r") + 1] == "best"
