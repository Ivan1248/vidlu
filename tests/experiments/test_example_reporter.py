"""Tests for `vidlu.experiments.experiment.ExampleReporter`: which batches are reported, under
which split and step."""

from types import SimpleNamespace

from vidlu.data import BatchTuple, Record
from vidlu.experiments.experiment import ExampleReporter
from vidlu.training.trainers import IterState
from vidlu.utils.logger import Logger


class RecordingTracker:
    def __init__(self):
        self.calls = []

    def log_table(self, name, rows, step, split=None):
        self.calls.append((name, split, step, [r["batch.id"] for r in rows]))


NUM_BATCHES = 10


def make_reporter(eval_epochs=frozenset({1, 3})):
    tracker = RecordingTracker()
    logger = Logger(emit=lambda _: None)
    reporter = ExampleReporter(tracker=tracker, logger=logger, eval_epochs=eval_epochs,
                               split_names={"val"}, max_num_rows=2)
    training_state = IterState()  # the state before training: `batch_count` is None
    reporter.trainer = SimpleNamespace(training=SimpleNamespace(state=training_state))
    return reporter, tracker, logger, training_state


def make_iter_state(**kwargs):
    return IterState(batch=Record(id=["a", "b", "c"]), result=dict(loss=1.0), **kwargs)


def test_training_reports_only_the_first_batch_of_evaluation_epochs():
    reporter, tracker, _, _ = make_reporter()
    for epoch in range(4):
        for iteration in range(3):
            reporter.on_training_iter_completed(make_iter_state(
                epoch=epoch, iteration=iteration, batch_count=NUM_BATCHES))
    assert tracker.calls == [("examples", "train", 1 * NUM_BATCHES, ["a", "b"]),
                             ("examples", "train", 3 * NUM_BATCHES, ["a", "b"])]


def test_evaluation_reports_the_first_batch_of_the_selected_splits_at_the_training_step():
    reporter, tracker, _, training_state = make_reporter()
    training_state.update(epoch=2, iteration=NUM_BATCHES - 1, batch_count=NUM_BATCHES)
    for split_name in ["val", "val_quick", None]:
        for iteration in range(2):
            reporter.on_evaluation_iter_completed(make_iter_state(
                iteration=iteration, split_name=split_name))
    assert tracker.calls == [("examples", "val", 2 * NUM_BATCHES + NUM_BATCHES - 1, ["a", "b"])]


def test_the_initial_evaluation_is_reported_at_step_0():
    reporter, tracker, _, _ = make_reporter()
    reporter.on_evaluation_iter_completed(make_iter_state(iteration=0, split_name="val"))
    assert [step for _, _, step, _ in tracker.calls] == [0]


def test_omitted_columns_are_logged_once_per_split():
    reporter, _, logger, _ = make_reporter(eval_epochs={0, 1})
    for epoch in range(2):
        reporter.on_training_iter_completed(make_iter_state(
            epoch=epoch, iteration=0, batch_count=NUM_BATCHES))
        reporter.on_evaluation_iter_completed(make_iter_state(iteration=0, split_name="val"))
    omission_lines = [text for _, text in logger.records if "omitted" in text]
    assert len(omission_lines) == 2
    assert all("result.loss" in line for line in omission_lines)


def test_a_batch_of_several_datasets_is_not_reported_and_does_not_stop_training():
    """A zip data loader of several training datasets gives a `BatchTuple` of their batches."""
    reporter, tracker, logger, _ = make_reporter(eval_epochs={0, 1})
    for epoch in range(2):
        reporter.on_training_iter_completed(IterState(
            batch=BatchTuple([Record(id=["a", "b"]), Record(id=["c", "d"])]),
            result=dict(loss=1.0), epoch=epoch, iteration=0, batch_count=NUM_BATCHES))
    assert tracker.calls == []
    assert len([text for _, text in logger.records if "not reported" in text]) == 1
