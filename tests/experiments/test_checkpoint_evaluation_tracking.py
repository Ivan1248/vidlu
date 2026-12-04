"""Tests for tracking evaluations of a loaded checkpoint in the training run, as `run.py test`
does with a tracker."""

import contextlib
import dataclasses as dc
import importlib.util
import sys
import types
from argparse import Namespace
from pathlib import Path

import pytest

import vidlu.experiments.experiment as ve
from vidlu.experiments.experiment import make_checkpoint_evaluation_tracker, make_tracker
from vidlu.experiments.tracking import (
    CheckpointEvaluationTracker,
    get_checkpoint_evaluation_split_name,
    get_wandb_run_id_path,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


class RecordingTracker:
    def __init__(self):
        self.calls, self.finish_exit_codes = [], []

    def log_scalars(self, metrics, step, split=None):
        self.calls.append(("scalars", split))

    def log_images(self, images, step, split=None):
        self.calls.append(("images", split))

    def log_table(self, name, rows, step, split=None):
        self.calls.append(("table", split))

    def finish(self, exit_code=0):
        self.finish_exit_codes.append(exit_code)


@pytest.mark.parametrize("checkpoint_resumption, expected",
                         [("best", "test_best"), ("last", "test_last"), (None, "test_init")])
def test_split_name_names_the_checkpoint(checkpoint_resumption, expected):
    assert get_checkpoint_evaluation_split_name("test", checkpoint_resumption) == expected


class TestCheckpointEvaluationTracker:
    def test_splits_are_renamed(self):
        recording = RecordingTracker()
        tracker = CheckpointEvaluationTracker(recording, "last")
        tracker.log_scalars({}, step=0, split="test")
        tracker.log_images({}, step=0, split="val")
        tracker.log_table("examples", [], step=0, split="val")
        tracker.finish(exit_code=1)
        assert recording.calls == [("scalars", "test_last"), ("images", "val_last"),
                                   ("table", "val_last")]
        assert recording.finish_exit_codes == [1]

    def test_logging_without_a_split_raises(self):
        recording = RecordingTracker()
        with pytest.raises(ValueError):
            CheckpointEvaluationTracker(recording, "best").log_scalars({}, step=0)
        assert recording.calls == []


class TestMakeCheckpointEvaluationTracker:
    def test_logs_to_the_training_run(self, training_args, fake_wandb, tmp_path):
        get_wandb_run_id_path(tmp_path).write_text("abc")
        tracker = make_checkpoint_evaluation_tracker(
            dc.replace(training_args, tracker="wandb", resume="best"), tmp_path, "best")
        [kwargs] = fake_wandb.init_calls
        assert (kwargs["id"], kwargs["resume"], kwargs["name"], kwargs["config"]) == (
            "abc", "must", None, None)
        tracker.log_scalars(dict(amF1=0.5), step=0, split="test")
        assert fake_wandb.log_calls == [({"test_best/amF1": 0.5}, fake_wandb.CONTINUED_RUN_STEP)]

    def test_an_experiment_without_a_run_raises(self, training_args, fake_wandb, tmp_path):
        with pytest.raises(FileNotFoundError):
            make_checkpoint_evaluation_tracker(
                dc.replace(training_args, tracker="wandb", resume="best"), tmp_path, "best")
        assert fake_wandb.init_calls == []

    def test_no_tracker_without_a_selected_tracker(self, training_args, tmp_path):
        assert make_checkpoint_evaluation_tracker(training_args, tmp_path, "best") is None


def test_training_tracker_names_and_configures_a_new_run(training_args, fake_wandb, tmp_path):
    make_tracker(dc.replace(training_args, tracker="wandb"), tmp_path)
    [kwargs] = fake_wandb.init_calls
    assert kwargs["id"] is None and kwargs["name"] and kwargs["config"]["data"] == "make_data()"
    assert get_wandb_run_id_path(tmp_path).read_text() == fake_wandb.NEW_RUN_ID


class TestOpenExperiment:
    @pytest.fixture
    def tracker(self, monkeypatch, tmp_path):
        """Returns the tracker that `open_experiment` creates for training, with a stub
        checkpoint manager in `tmp_path` that loads no checkpoint, and a stub
        `TrainingExperiment.from_args`."""
        tracker = RecordingTracker()
        monkeypatch.setattr(ve, "create_checkpoint_manager",
                            lambda training_args, checkpoints_root: Namespace(
                                resuming_required=False, experiment_dir=tmp_path))
        monkeypatch.setattr(ve, "make_tracker", lambda training_args, experiment_dir: tracker)
        monkeypatch.setattr(ve.TrainingExperiment, "from_args", staticmethod(
            lambda training_args, dirs, *, cpman, tracker: Namespace(cpman=cpman, tracker=tracker)))
        return tracker

    def test_the_run_is_finished_when_the_block_ends(self, tracker, training_args, tmp_path):
        with ve.open_experiment(training_args, Namespace(saved_states=tmp_path)) as experiment:
            assert experiment.tracker is tracker and tracker.finish_exit_codes == []
        assert tracker.finish_exit_codes == [0]

    def test_an_exception_in_the_block_finishes_the_run_with_an_error_code(
            self, tracker, training_args, tmp_path):
        with pytest.raises(RuntimeError):
            with ve.open_experiment(training_args, Namespace(saved_states=tmp_path)):
                raise RuntimeError("evaluation")
        assert tracker.finish_exit_codes == [1]

    def test_a_failing_experiment_creation_finishes_the_run_with_an_error_code(
            self, tracker, training_args, tmp_path, monkeypatch):
        def fail_to_create_the_experiment(*args, **kwargs):
            raise RuntimeError("data")

        monkeypatch.setattr(ve.TrainingExperiment, "from_args",
                            staticmethod(fail_to_create_the_experiment))
        with pytest.raises(RuntimeError, match="data"):
            with ve.open_experiment(training_args, Namespace(saved_states=tmp_path)):
                pass
        assert tracker.finish_exit_codes == [1]

    def test_a_checkpoint_evaluation_is_tracked_under_the_loaded_checkpoint(
            self, tracker, training_args, tmp_path, monkeypatch):
        monkeypatch.setattr(ve, "create_checkpoint_manager",
                            lambda training_args, checkpoints_root: Namespace(
                                resuming_required=True, experiment_dir=tmp_path))
        tracker_args = []

        def make_checkpoint_evaluation_tracker(training_args, experiment_dir,
                                               checkpoint_resumption):
            tracker_args.append((experiment_dir, checkpoint_resumption))
            return tracker

        monkeypatch.setattr(ve, "make_checkpoint_evaluation_tracker",
                            make_checkpoint_evaluation_tracker)
        with ve.open_experiment(dc.replace(training_args, resume="best"),
                                Namespace(saved_states=tmp_path),
                                track_checkpoint_evaluation=True) as experiment:
            assert experiment.tracker is tracker
        assert tracker_args == [(tmp_path, "best")]


# `run.py test` ####################################################################################

@pytest.fixture
def run_script(monkeypatch):
    """Imports `scripts/run.py` as a module, with empty `_context` and `dirs` modules, which
    locate the repository and the data directories."""
    monkeypatch.setitem(sys.modules, "_context", types.ModuleType("_context"))
    monkeypatch.setitem(sys.modules, "dirs", types.ModuleType("dirs"))
    spec = importlib.util.spec_from_file_location("run_script", SCRIPTS_DIR / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AttributeDict(dict):
    __getattr__ = dict.__getitem__


class StubTrainer:
    """Logs a metric of each evaluated split, as `ProgressMonitor` does, and raises on the
    evaluation of `failing_split`."""

    def __init__(self, tracker, failing_split=None):
        self.tracker, self.failing_split = tracker, failing_split

    def eval(self, dataset, split_name=None):
        if split_name == self.failing_split:
            raise RuntimeError(f"Evaluation of {split_name!r} failed.")
        self.tracker.log_scalars(dict(amF1=0.5), step=0, split=split_name)


def make_test_command_args(training_args, **kwargs):
    """Returns the command-line arguments of `run.py test` of the best checkpoint of the
    experiment `training_args`, with W&B tracking."""
    return Namespace(**{**vars(dc.replace(training_args, resume="best", tracker="wandb")),
                        "dry_run": False, "module": None, **kwargs})


def set_up_test_command(run_script, monkeypatch, failing_split=None):
    """Makes `open_experiment` of `run.py` give a stub experiment of the best checkpoint.

    Returns:
        The tracker that the experiment's tracker logs to, and a list that gets, for each
        `open_experiment` call, its tracker argument, its keyword arguments, and the exception
        that propagated out of its `with` block, or None.
    """
    recording = RecordingTracker()
    tracker = CheckpointEvaluationTracker(recording, "best")
    experiment = Namespace(tracker=tracker, trainer=StubTrainer(tracker, failing_split),
                           data=AttributeDict(val=[1], test=[1, 2], train=[1, 2, 3]))
    open_experiment_calls = []

    @contextlib.contextmanager
    def open_experiment(training_args, dirs, **kwargs):
        call = [training_args.tracker, kwargs, None]
        open_experiment_calls.append(call)
        try:
            yield experiment
        except BaseException as e:
            call[2] = e
            raise

    monkeypatch.setattr(run_script, "open_experiment", open_experiment)
    return recording, open_experiment_calls


def test_test_command_logs_checkpoint_evaluations(run_script, monkeypatch, training_args):
    recording, open_experiment_calls = set_up_test_command(run_script, monkeypatch)
    run_script.test(make_test_command_args(training_args))
    assert open_experiment_calls == [["wandb", dict(track_checkpoint_evaluation=True), None]]
    assert recording.calls == [("scalars", "test_best"), ("scalars", "train_best")]


def test_test_command_does_not_track_a_dry_run(run_script, monkeypatch, training_args):
    _, open_experiment_calls = set_up_test_command(run_script, monkeypatch)
    run_script.test(make_test_command_args(training_args, dry_run=True))
    [[tracker, _, _]] = open_experiment_calls
    assert tracker is None


def test_test_command_passes_an_exception_to_open_experiment(run_script, monkeypatch,
                                                             training_args):
    """So that `open_experiment` finishes the run with an error code."""
    _, open_experiment_calls = set_up_test_command(run_script, monkeypatch,
                                                   failing_split="train")
    with pytest.raises(RuntimeError):
        run_script.test(make_test_command_args(training_args))
    [[_, _, exception]] = open_experiment_calls
    assert isinstance(exception, RuntimeError)
