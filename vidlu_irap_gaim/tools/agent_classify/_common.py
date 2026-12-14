"""Shared helpers for the agent-based iRAP classification tools.

``prepare_agent_tasks`` and ``evaluate_agent_predictions`` must load the dataset
and derive the attribute subset identically, so the prompt the agent receives and
the metrics it is scored against cover exactly the same attributes. This module is
the single place that pairing lives.
"""

import typing as T
from pathlib import Path

from irap_data import ContextWindow, make_irap_data_by_name
from irap_data.attrs import get_attrs_to_include, filter_labeled_attrs


def agent_artifact_paths(output_dir: Path | str, dataset_name: str, split: str) -> dict[str, Path]:
    """Conventional artifact file names for one ``(dataset, split)`` run.

    The single source of truth for the file names shared across the workflow:
    ``prepare`` writes ``tasks`` / ``prompt`` and tells the agent to write
    ``predictions``; ``evaluate`` reads ``predictions`` back. Because the names
    are defined only here, ``prepare`` and ``evaluate`` use the same file names. The ``claude`` runner writes
    ``predictions`` itself, from its log of calls, ``claude_calls``.
    """
    output_dir = Path(output_dir)
    stem = f"{dataset_name}_{split}"
    return {
        "tasks": output_dir / f"agent_tasks_{stem}.json",
        "prompt": output_dir / f"agent_prompt_{stem}.md",
        "predictions": output_dir / f"agent_predictions_{stem}.json",  # agent writes here
        "claude_calls": output_dir / f"claude_calls_{stem}.jsonl",
    }


def select_segment_ids(segment_ids: T.Sequence[str], limit: int | None) -> list[str]:
    """Selects all segment IDs, or ``limit`` of them evenly spaced over the split.

    Every subcommand selects the segments of a ``--limit`` with this function, so that a run and
    its evaluation cover the same segments. Even spacing makes a small pilot cover many roads
    instead of the first one, and a later run without a limit contains the pilot's segments, so
    the ``claude`` runner reuses their calls.
    """
    if limit is None or limit >= len(segment_ids):
        return list(segment_ids)
    step = len(segment_ids) / limit
    return [segment_ids[int(i * step)] for i in range(limit)]


def load_split_and_attrs(dataset_name: str, split: str, context_offsets: T.Sequence[int]):
    """Load an IRAP split and the attribute subset to classify for it.

    The split has every segment with an image and labels, also one whose context frames are
    missing, because its context window requires only the segment itself
    (``ContextWindow.optional_except_zero``). Its ``segment_id_to_context_ids`` has None for a
    missing frame. The window is also the one that prediction files record.

    The subset comes from the dataset's own metadata via ``filter_labeled_attrs``
    — the single source of truth shared with ``get_irap_metrics`` and the VLM data
    factories. It drops attributes with no labeled sample in the split (e.g.
    iRAP-Vietnam's BH-only attributes); a no-op for iRAP-BH.

    Args:
        dataset_name: A key of ``irap_data.IRAP_DATASET_FACTORIES``, e.g. ``"iRAP-BH"``.
        split: Dataset split (``"train"``, ``"val"``, ``"test"``).
        context_offsets: The offsets of the frames that the agent gets, relative to the segment
            along its road in driving order, in their order. They must contain 0.

    Returns:
        Tuple of ``(dataset, attr_to_value_to_class_idx, attrs_to_include)``.

    Raises:
        ValueError: If the offsets do not contain 0 or have duplicates.
    """
    dataset = make_irap_data_by_name(
        dataset_name, context_window=ContextWindow.optional_except_zero(context_offsets))[split]
    attr_to_value_to_class_idx = dataset.info.attr_to_value_to_class_idx
    attrs_to_include = list(
        filter_labeled_attrs(get_attrs_to_include(), dataset.info.attr_to_num_labeled)
    )
    return dataset, attr_to_value_to_class_idx, attrs_to_include
