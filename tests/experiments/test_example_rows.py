import PIL.Image as pimg
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import vidlu.data.types as dt
from vidlu.data import Record, default_collate
from vidlu.experiments.example_rows import make_example_rows
from vidlu.utils.collections import NameDict


class ImageRecordDataset(Dataset):  # module-level so that worker processes can unpickle it
    def __len__(self):
        return 4

    def __getitem__(self, i):
        return Record(image=dt.Image(torch.rand(3, 4, 5)), prompt=f"p{i}", target=torch.zeros(2))


@pytest.mark.parametrize("num_workers", [0, 2])
def test_collation_keeps_the_image_type_that_rendering_relies_on(num_workers):
    batch = next(iter(DataLoader(ImageRecordDataset(), batch_size=2, num_workers=num_workers,
                                 collate_fn=default_collate)))
    assert isinstance(batch["image"], dt.Image)
    assert batch["prompt"] == ["p0", "p1"]


def make_vlm_like_batch_and_result(batch_size=3):
    batch = Record(image=dt.Image(torch.rand(batch_size, 3, 4, 5)),
                   target=torch.zeros(batch_size, 7, dtype=torch.int64),
                   prompt=["prompt"] * batch_size,
                   response=[f"target {i}" for i in range(batch_size)],
                   segment_id=[f"s{i}" for i in range(batch_size)])
    result = NameDict(out=torch.zeros(batch_size, 20), target=batch["target"], loss=0.5,
                      responses=[f"response {i}" for i in range(batch_size)],
                      thinking_texts=[None] * batch_size,
                      is_truncated_per_row=[False, True, None][:batch_size],
                      response_errors=[None] * batch_size, freq=2.0, mem=100)
    return batch, result


def test_vlm_like_batch_and_result_give_per_example_columns_and_omit_the_rest():
    batch, result = make_vlm_like_batch_and_result()
    rows, omitted = make_example_rows(batch, result, max_num_rows=8)
    assert len(rows) == 3
    assert list(rows[0]) == [
        "batch.image", "batch.prompt", "batch.response", "batch.segment_id",
        "result.responses", "result.thinking_texts", "result.is_truncated_per_row",
        "result.response_errors"]
    assert rows[1]["batch.response"] == "target 1"
    assert rows[1]["result.responses"] == "response 1"
    assert rows[1]["result.is_truncated_per_row"] is True
    image = rows[0]["batch.image"]
    assert isinstance(image, pimg.Image) and image.mode == "RGB" and image.size == (5, 4)
    assert omitted == ["batch.target", "result.out", "result.target", "result.loss",
                       "result.freq", "result.mem"]


def test_none_instead_of_per_example_values_is_omitted():
    batch, result = make_vlm_like_batch_and_result()
    result["responses"] = None
    rows, omitted = make_example_rows(batch, result, max_num_rows=8)
    assert "result.responses" in omitted and "result.responses" not in rows[0]


def test_the_number_of_rows_is_limited():
    batch, result = make_vlm_like_batch_and_result(batch_size=3)
    rows, _ = make_example_rows(batch, result, max_num_rows=2)
    assert [r["batch.segment_id"] for r in rows] == ["s0", "s1"]


def test_image_values_are_clamped_and_scaled_to_uint8():
    image = dt.Image(torch.tensor([-0.5, 0.5, 1.5]).view(1, 3, 1, 1).expand(1, 3, 2, 2))
    rows, _ = make_example_rows(Record(image=image), {}, max_num_rows=1)
    assert rows[0]["batch.image"].getpixel((0, 0)) == (0, 128, 255)


def test_tuple_batch_columns_are_named_by_index():
    batch = (dt.Image(torch.rand(2, 3, 4, 4)), torch.tensor([3, 1]))
    rows, omitted = make_example_rows(batch, dict(out=torch.zeros(2, 5)), max_num_rows=8)
    assert [r["batch.1"] for r in rows] == [3, 1]
    assert omitted == ["result.out"]


def test_a_plain_tensor_image_is_not_rendered_as_an_image():
    rows, omitted = make_example_rows(Record(rgb=torch.rand(2, 3, 4, 4), id=["a", "b"]), {},
                                      max_num_rows=8)
    assert omitted == ["batch.rgb"] and list(rows[0]) == ["batch.id"]
