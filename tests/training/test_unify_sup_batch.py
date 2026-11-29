import pytest
import torch

from vidlu.data import BatchTuple, Record
from vidlu.training.steps import _unify_sup_batch


def test_zipped_batches_are_concatenated_field_by_field():
    batch = BatchTuple([Record(x=torch.zeros(2, 3), y=torch.tensor([0, 1]), id=["a", "b"]),
                        Record(x=torch.ones(1, 3), y=torch.tensor([2]), id=["c"])])
    with pytest.warns(UserWarning, match="consists of 2 batches"):
        unified = _unify_sup_batch(batch)
    assert torch.equal(unified["x"], torch.cat([torch.zeros(2, 3), torch.ones(1, 3)]))
    assert unified["y"].tolist() == [0, 1, 2]
    assert unified["id"] == ["a", "b", "c"]


def test_a_field_of_zipped_batches_that_cannot_be_concatenated_is_rejected():
    batch = BatchTuple([Record(x={"feats": torch.zeros(2, 3)}, y=torch.tensor([0, 1])),
                        Record(x={"feats": torch.ones(1, 3)}, y=torch.tensor([2]))])
    with pytest.warns(UserWarning), pytest.raises(TypeError, match="type dict .* cannot be"):
        _unify_sup_batch(batch)
