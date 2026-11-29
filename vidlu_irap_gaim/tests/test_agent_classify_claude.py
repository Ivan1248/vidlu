import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from vidlu_irap_gaim.tools.agent_classify.claude_cli import (
    ClaudeUsageLimitError,
    build_claude_command,
    build_output_schema,
    call_claude,
    call_log_to_predictions,
    check_call_result,
    compute_reset_wait_s,
    compute_schema_keys,
    make_method_name,
    read_call_log,
    select_segment_ids,
)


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
    assert (make_method_name("claude-sonnet-5-5", "full", "high")
            == "claude-sonnet-5-5_full-frame_effort-high")
    assert (make_method_name("claude-opus-5-5", "default", "low")
            == "claude-opus-5-5_default-frame_effort-low")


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
    with pytest.raises(RuntimeError):
        check_call_result({"is_error": True}, [], "1")
