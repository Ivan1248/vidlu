"""Rendering of a batch and its step result as table rows for an experiment tracker."""

import typing as T

import torch

import vidlu.data.types as dt
from vidlu.experiments.tracking import PlainTableCell, TableCell
from vidlu.transforms.data_preparation import prepared_image_batch_to_pil


class UnsupportedBatchError(Exception):
    """A batch or a step result whose structure `make_example_rows` cannot render, e.g. a
    `vidlu.data.BatchTuple` of the batches of several datasets."""


def _get_items(collection) -> list[tuple[str, T.Any]]:
    if hasattr(type(collection), "items"):  # dict, `Record`, `NameDict`
        return [(str(k), v) for k, v in collection.items()]
    if isinstance(collection, T.Sequence) and not isinstance(collection, (str, bytes)):
        return [(str(i), v) for i, v in enumerate(collection)]
    raise UnsupportedBatchError(f"Unsupported batch or result type {type(collection)}.")


def _get_batch_size(batch_items: T.Sequence[tuple[str, T.Any]]) -> int:
    """Returns the batch size, taken from the first tensor in the batch, or from the first list or
    tuple if there is no tensor. Collation gives every tensor the batch size as its first
    dimension."""
    for _, value in batch_items:
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            return value.shape[0]
    for _, value in batch_items:
        if isinstance(value, (list, tuple)):
            return len(value)
    raise UnsupportedBatchError(f"The batch size cannot be determined from batch entries"
                                f" {[k for k, _ in batch_items]}.")


def _get_column(value, batch_size: int, num_rows: int) -> list[TableCell] | None:
    """Returns the cells of the first `num_rows` examples, or None if `value` is not renderable."""
    if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == batch_size:
        if isinstance(value, dt.Image) and value.ndim == 4:
            return prepared_image_batch_to_pil(value[:num_rows])
        if value.ndim == 1:
            return value[:num_rows].tolist()
        return None
    if (isinstance(value, (list, tuple)) and len(value) == batch_size
            and all(isinstance(x, PlainTableCell) for x in value)):
        return list(value[:num_rows])
    return None


def make_example_rows(batch, result, max_num_rows: int
                      ) -> tuple[list[dict[str, TableCell]], list[str]]:
    """Renders the first examples of a batch and its step result as table rows.

    Columns are named `batch.<key>` and `result.<key>`. An entry is a column if it holds one
    value per example and the value type is renderable:
    - a `vidlu.data.types.Image` batch (N, C, H, W) with values in [0, 1] gives PIL images,
    - a tensor with shape (N,) gives Python scalars,
    - a list or tuple of length N with `vidlu.experiments.tracking.PlainTableCell` elements gives the
      elements.
    Other entries, for example logits, scalars such as the loss, or None, are omitted.

    An entry is recognized as per-example by its length, so a batch-level list or tuple whose
    length equals the batch size would be rendered as if it were per-example.

    Args:
        batch: A collated batch: a mapping-like object (dict, `Record`) or a sequence.
        result: The step result for `batch`: a mapping-like object or a sequence.
        max_num_rows: The maximum number of rows (examples).

    Returns:
        The rows and the names of the omitted columns.

    Raises:
        UnsupportedBatchError: If `batch` or `result` is neither mapping-like nor a sequence, or
            if the batch size cannot be determined from the batch.
    """
    batch_items = _get_items(batch)
    batch_size = _get_batch_size(batch_items)
    num_rows = min(batch_size, max_num_rows)
    named_values = ([(f"batch.{k}", v) for k, v in batch_items]
                    + [(f"result.{k}", v) for k, v in _get_items(result)])
    columns, omitted_column_names = {}, []
    for name, value in named_values:
        column = _get_column(value, batch_size, num_rows)
        if column is None:
            omitted_column_names.append(name)
        else:
            columns[name] = column
    rows = [{name: column[i] for name, column in columns.items()} for i in range(num_rows)]
    return rows, omitted_column_names
