import dataclasses as dc
import re

import pytest

from vidlu.experiments.experiment import get_method_string


def test_the_method_string_is_the_trainer_and_the_model_followed_by_a_hash(training_args):
    assert re.fullmatch(r"trainer_Model,width=2_[0-9a-f]{8}", get_method_string(training_args))


@pytest.mark.parametrize("field,value", [
    ("data", "make_data(x=1)"), ("input_adapter", "id"), ("model", "Model,width=3"),
    ("trainer", "trainer,lr=1"), ("params", "params.pth")])
def test_the_method_string_depends_on_the_training_configuration(training_args, field, value):
    changed = dc.replace(training_args, **{field: value})
    assert get_method_string(changed) != get_method_string(training_args)


@pytest.mark.parametrize("field,value", [
    ("metrics", "f1"), ("main_metrics", "f1"), ("device", "cpu"), ("tracker", "wandb"),
    ("experiment_suffix", "b"), ("seed", 2), ("resume", "best")])
def test_the_method_string_does_not_depend_on_other_arguments(training_args, field, value):
    changed = dc.replace(training_args, **{field: value})
    assert get_method_string(changed) == get_method_string(training_args)
