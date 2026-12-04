import dataclasses as dc

import pytest

from vidlu.experiments.experiment import get_experiment_id_parts, get_experiment_path, get_run_id


@pytest.mark.parametrize("experiment_suffix,seed,run_id", [
    ("a", 2, "a@2"), (None, 2, "_@2"), ("a", None, "a"), (None, None, "_")])
def test_the_run_id_is_the_suffix_and_the_seed(experiment_suffix, seed, run_id):
    assert get_run_id(experiment_suffix, seed) == run_id


def test_a_suffix_with_the_seed_separator_is_refused():
    with pytest.raises(ValueError):
        get_run_id("a@1", None)


def test_the_run_id_is_the_last_experiment_id_part(training_args):
    assert get_experiment_id_parts(training_args)[-1] == "a@1"


def test_runs_with_different_seeds_have_different_experiment_paths(training_args):
    assert (get_experiment_path(training_args)
            != get_experiment_path(dc.replace(training_args, seed=2)))
