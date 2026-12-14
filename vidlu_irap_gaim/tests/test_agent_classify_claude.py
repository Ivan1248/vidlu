import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from irap_data import IGNORE_LABEL_INDEX
from irap_data.metadata import index_road_sequences

from vidlu_irap_gaim.tools.agent_classify._common import select_segment_ids
from vidlu_irap_gaim.tools.agent_classify.claude_cli import (
    _CONTEXT_USER_TEXT,
    _USER_TEXT,
    ClaudeUsageLimitError,
    build_claude_command,
    build_output_schema,
    build_segment_blocks,
    build_user_content,
    TransientCallError,
    call_claude,
    call_log_to_predictions,
    call_with_retries,
    check_call_result,
    compute_reset_wait_s,
    compute_schema_keys,
    format_coded_values,
    load_image_blocks,
    make_method_name,
    read_call_log,
    select_example_segment_ids,
)
from vidlu_irap_gaim.tools.agent_classify import claude_cli

IMAGE = {"type": "image", "source": "x"}


def make_road_dataset(segment_id_to_labels, attr_to_value_to_class_idx):
    """A stand-in for an IRAPDataset whose segments are on roads "a" (segments "a0", "a1", ...)
    and "b"."""
    road_to_seq = {}
    for segment_id in segment_id_to_labels:
        road_to_seq.setdefault(segment_id[0], []).append(segment_id)
    return SimpleNamespace(
        segment_ids=list(segment_id_to_labels), segment_id_to_labels=segment_id_to_labels,
        road_to_seq=road_to_seq, seq_index=index_road_sequences(road_to_seq),
        info=SimpleNamespace(attr_to_value_to_class_idx=attr_to_value_to_class_idx))


def test_compute_schema_keys():
    assert compute_schema_keys(["Number of lanes", "Land use - driver-side"]) == {
        "Number of lanes": "number_of_lanes", "Land use - driver-side": "land_use_driver_side"}


def test_compute_schema_keys_rejects_duplicates():
    with pytest.raises(ValueError):
        compute_schema_keys(["Speed limit", "Speed-limit"])


def test_build_output_schema_requires_every_attribute():
    attr_to_key = {"Area type": "area_type"}
    schema = build_output_schema(attr_to_key, {"Area type": {"Urban": 0, "Rural": 1}})
    assert schema["required"] == ["area_type"]
    assert schema["properties"]["area_type"]["enum"] == ["Urban", "Rural"]
    assert schema["additionalProperties"] is False


def test_select_segment_ids_spreads_and_nests():
    ids = [str(i) for i in range(10)]
    assert select_segment_ids(ids, 5) == ["0", "2", "4", "6", "8"]
    assert select_segment_ids(ids, None) == ids
    assert select_segment_ids(ids, 20) == ids


def test_call_log_roundtrip(tmp_path):
    run_config = {"model": "m", "effort": "high", "frame_size": "default", "prompt_sha256": "x"}
    log_file = tmp_path / "calls.jsonl"
    record = {"segment_id": "2", "run_config": run_config,
              "result": {"structured_output": {"area_type": "Urban"}}}
    log_file.write_text(json.dumps(record) + "\n", encoding="utf-8")
    segment_to_record = read_call_log(log_file, run_config)
    predictions = call_log_to_predictions(segment_to_record, {"Area type": "area_type"}, ["1", "2"])
    assert predictions == {"2": {"Area type": "Urban"}}
    with pytest.raises(ValueError):
        read_call_log(log_file, {**run_config, "model": "other"})


def test_make_method_name_distinguishes_runs():
    assert (make_method_name("claude-sonnet-5-5", "default", "medium", (0,), 0)
            == "Claude-Sonnet-5.5-c0-effort(medium)")
    assert (make_method_name("claude-opus-5-5", "full", "high", (0, -1, -4), 0)
            == "Claude-Opus-5.5-c0,-1,-4-fullres-effort(high)")
    assert (make_method_name("claude-sonnet-5-5", "full", "low", (0,), 8)
            == "Claude-Sonnet-5.5-c0-fullres-effort(low)-8shot")
    with pytest.raises(ValueError):
        make_method_name("sonnet", "full", "low", (0,), 0)


def test_load_image_blocks_follows_the_context_ids(monkeypatch):
    monkeypatch.setattr(claude_cli, "encode_segment_image",
                        lambda dataset, segment_id, frame_size: ("image/png", segment_id))
    dataset = SimpleNamespace(segment_id_to_context_ids={"a1": ("a1", "a0", None)})
    blocks = load_image_blocks(dataset, "a1", "default")
    assert [None if b is None else b["source"]["data"] for b in blocks] == ["a1", "a0", None]


def test_call_with_retries_retries_only_transient_failures(monkeypatch):
    monkeypatch.setattr(claude_cli.time, "sleep", lambda s: None)
    outcomes = [TransientCallError("529"), subprocess.TimeoutExpired("claude", 1), "ok"]

    def call():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert call_with_retries(call, "a call", num_attempts=3, first_wait_s=1) == "ok"
    outcomes = [TransientCallError("529")] * 2
    with pytest.raises(TransientCallError):
        call_with_retries(call, "a call", num_attempts=2, first_wait_s=1)
    outcomes = [RuntimeError("invalid response"), "ok"]
    with pytest.raises(RuntimeError):
        call_with_retries(call, "a call", num_attempts=3, first_wait_s=1)


def test_select_example_segment_ids_covers_values_and_avoids_excluded_roads():
    attr_to_value_to_class_idx = {"A": {"x": 0, "y": 1}, "B": {"u": 0, "v": 1, "w": 2}}
    dataset = make_road_dataset({
        "a0": [0, 0], "a1": [1, 2],
        "b0": [0, 0], "b1": [0, 1], "b2": [1, 1], "b3": [IGNORE_LABEL_INDEX, 2],
    }, attr_to_value_to_class_idx)
    # b3 is unlabeled in A and road a is excluded, so b0 comes first (a tie, the earliest), then
    # b2 adds two pairs, (A, y) and (B, v).
    assert select_example_segment_ids(dataset, ["A", "B"], 2, {"a"}) == ["b0", "b2"]
    # Without A, b3 is a candidate, and it adds (B, w).
    assert select_example_segment_ids(dataset, ["B"], 3, {"a"}) == ["b0", "b1", "b3"]
    with pytest.raises(ValueError):
        select_example_segment_ids(dataset, ["A", "B"], 4, {"a"})


def test_format_coded_values_skips_unlabeled_and_excluded_attributes():
    attr_to_value_to_class_idx = {"A": {"x": 0, "y": 1}, "B": {"u": 0}, "C": {"p": 0}}
    assert (format_coded_values([1, IGNORE_LABEL_INDEX, 0], ["A", "B"], attr_to_value_to_class_idx)
            == "Coded values:\nA: y")


def test_user_content_of_one_frame_is_the_image_and_the_request():
    assert (build_user_content(build_segment_blocks([IMAGE], (0,)), [], (0,))
            == [IMAGE, {"type": "text", "text": _USER_TEXT}])


def test_user_content_with_context_frames_and_examples():
    offsets = (-1, 0, 1)
    segment_blocks = build_segment_blocks([None, IMAGE, IMAGE], offsets)
    assert [b.get("text") for b in segment_blocks] == [
        "1 segment back: no image.", "This segment:", None, "1 segment ahead:", None]
    content = build_user_content(segment_blocks, [(segment_blocks, "Coded values:\nA: y")],
                                 offsets)
    texts = [b["text"] for b in content if b["type"] == "text"]
    assert texts[1] == "Example 1:"
    assert texts[5] == "Coded values:\nA: y"
    assert texts[6] == "The road segment to classify:"
    assert texts[-1] == _CONTEXT_USER_TEXT
    assert sum(b["type"] == "image" for b in content) == 4


def test_build_claude_command_passes_effort():
    command = build_claude_command("claude", "claude-sonnet-5-5", Path("p.md"), {}, "high")
    assert command[command.index("--effort") + 1] == "high"


def test_call_claude_removes_effort_environment_variable(monkeypatch, tmp_path):
    captured = {}

    def fake_run(command, **kwargs):
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(command, 0, stdout='{"type": "result"}\n', stderr="")

    monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "low")
    monkeypatch.setattr(subprocess, "run", fake_run)
    call_claude(["claude"], "{}", tmp_path, timeout_s=1)
    assert "CLAUDE_CODE_EFFORT_LEVEL" not in captured["env"]


def test_compute_reset_wait_s():
    now = datetime(2026, 10, 17, 12, 0, tzinfo=timezone.utc)
    assert compute_reset_wait_s(now + timedelta(hours=1), now, margin_s=60) == 3660
    with pytest.raises(ValueError):
        compute_reset_wait_s(None, now, margin_s=60)
    with pytest.raises(ValueError):
        compute_reset_wait_s(now - timedelta(seconds=1), now, margin_s=60)


def test_check_call_result():
    ok = {"is_error": False, "structured_output": {"a": "b"}}
    check_call_result(ok, [{"status": "allowed"}], "1")
    with pytest.raises(ClaudeUsageLimitError) as error_info:
        check_call_result(ok, [{"status": "rejected", "rateLimitType": "five_hour",
                                "resetsAt": 1792152000}], "1")
    assert error_info.value.resets_at == datetime.fromtimestamp(1792152000, timezone.utc)
    with pytest.raises(RuntimeError) as error_info:
        check_call_result({"is_error": True}, [], "1")
    assert not isinstance(error_info.value, TransientCallError)
    with pytest.raises(TransientCallError):
        check_call_result({"is_error": True, "api_error_status": 529}, [], "1")
