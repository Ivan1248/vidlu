"""The marker of a missing position in the input sequence of a sequential enhancement model.

A position of the smoothing window is missing if its segment is outside the road sequence,
outside the split group of the classified segment, or has no output of the base model. A missing
position holds a missing item of `irap_data.missing_frames`, a row whose values are all NaN, in
every input type, so the input of an example stays one `(S, D)` tensor per input type, which
batching handles like any other, and a model finds the missing positions with
`compute_position_presence`. A model that does not expect missing positions computes NaN outputs
from them or raises an error, rather than reading plausible values.
"""

import typing as T

import numpy as np
import torch
from irap_data import compute_item_presence, insert_missing_items


def gather_rows_with_missing_positions(read_rows: T.Callable[[list[str]], np.ndarray],
                                       context_ids: T.Sequence[str | None]) -> torch.Tensor:
    """Returns the `(S, D)` float32 rows of the segments `context_ids`, all-NaN for each None.

    Args:
        read_rows: Returns the `(N, D)` rows of N segment IDs, in order.
        context_ids: The segment at each position, None at missing positions.

    Raises:
        ValueError: If a row read for a segment has a NaN value, which would make the segment
            indistinguishable from a missing position.
    """
    present_ids = [sid for sid in context_ids if sid is not None]
    rows = torch.from_numpy(np.asarray(read_rows(present_ids), dtype=np.float32))
    try:
        return insert_missing_items(rows, [sid is not None for sid in context_ids])
    except ValueError as e:
        raise ValueError(f"The base-model outputs of the segments {present_ids} are invalid:"
                         f" {e}") from e


def compute_position_presence(name_to_sequence: T.Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Returns whether each position of a batch of input sequences is present, i.e. not missing.

    Args:
        name_to_sequence: Input type -> `(B, S, ...)` input sequences, in which a missing position
            has only NaN values.

    Returns:
        `(B, S)` bool on the CPU, False at the missing positions (see
        `irap_data.compute_item_presence`).

    Raises:
        ValueError: If a position has NaN values but is not missing, or if the input types do
            not have the same missing positions.
    """
    presence, first_name = None, None
    for name, sequence in name_to_sequence.items():
        try:
            is_present = compute_item_presence(sequence, num_item_dims=sequence.dim() - 2)
        except ValueError as e:
            raise ValueError(f"A position of the input {name!r} is invalid: {e}") from e
        if presence is None:
            presence, first_name = is_present, name
        elif not torch.equal(is_present, presence):
            raise ValueError(f"The inputs {first_name!r} and {name!r} do not have the same missing"
                             f" positions.")
    if presence is None:
        raise ValueError("There is no input.")
    return presence
