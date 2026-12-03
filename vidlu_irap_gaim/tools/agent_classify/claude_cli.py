"""
Agent-based iRAP attribute classification with the non-interactive Claude Code CLI, one
``claude -p`` call per segment.

Driven by the ``agent_classify claude`` frontend (see ``__main__.py``). The public entry point
here is :func:`run_claude_classification`. A call sends the segment's frame as an image, the
attribute prompt as the system prompt, and a JSON schema that restricts every attribute to its
valid values. Claude Code's own system prompt, tools, settings files, MCP servers and skills are
disabled, and the call runs in an empty directory, so a call is one exchange with the model. It
uses the login of the ``claude`` executable, e.g. a Claude Team seat.

The image is either the frame the other models get or the full-resolution source image (see
``encode_segment_image``), and the attribute descriptions come from the same ``PromptBuilder`` as
the VLM prompts. Unlike with the VLM response schemes, Claude Code validates the response against the
schema.

Each successful call is appended to ``claude_calls_<dataset>_<split>.jsonl``. Segments already in that
log are skipped, so a run that stopped continues where it stopped. The log is the source of
``agent_predictions_<ds>_<split>.json``, which the run then evaluates as ``agent_classify
evaluate`` does, with a prediction file for a run over the whole split.
"""

import base64
import functools
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import typing as T
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from vidlu_irap_gaim.vlm.prompts import DEFAULT_DETAIL_LEVEL

from .evaluate import AgentEvaluationResult, evaluate_agent_predictions
from vidlu_irap_gaim.vlm.response_scheme import JsonResponseScheme, build_prompt_builder

# Claude Code gives the ``--json-schema`` schema to the model as a tool input schema, whose
# property names must match this pattern.
_SCHEMA_KEY_PATTERN = re.compile(r"[a-zA-Z0-9_.-]{1,64}")

_USER_TEXT = "Classify the road attributes of the road segment in this image."

# Waiting past the reported reset time, so that the first call after the wait is not rejected
# because of clock differences.
_RESET_WAIT_MARGIN_S = 60.0

FrameSize = T.Literal["default", "full"]


class ClaudeUsageLimitError(RuntimeError):
    """The usage limit of the Claude login is reached. The run can continue after the reset.

    Attributes:
        resets_at: When the limit resets, or None if Claude Code did not report it.
    """

    def __init__(self, message: str, resets_at: datetime | None):
        super().__init__(message)
        self.resets_at = resets_at


def compute_reset_wait_s(resets_at: datetime | None, now: datetime, margin_s: float) -> float:
    """Computes the time to wait for a usage limit reset, with a margin after the reset time.

    Raises:
        ValueError: If the reset time is unknown, or already passed, which means that waiting
            for it would not lift the limit.
    """
    if resets_at is None:
        raise ValueError("The usage limit reset time is unknown.")
    if resets_at <= now:
        raise ValueError(f"The usage limit was to reset at {resets_at.isoformat()}, which has "
                         f"passed ({now.isoformat()}), but calls are still rejected.")
    return (resets_at - now).total_seconds() + margin_s


class _StructuredOutputResponseScheme(JsonResponseScheme):
    """The JSON scheme's prompt, with response instructions for the schema-validated output."""

    RESPONSE_INSTRUCTIONS = """\
RESPONSE FORMAT:
- Respond with the structured output only.
- Each of its properties is one attribute from the list above. The property description holds \
the attribute name.
- Give exactly one of the valid values for every attribute."""
    SINGLE_ATTRIBUTE_RESPONSE_INSTRUCTIONS = None


def compute_schema_keys(attrs: T.Sequence[str]) -> dict[str, str]:
    """Maps each attribute name to a JSON schema property name.

    A property name is the lowercased attribute name with each run of other characters than
    letters and digits replaced by ``_``.

    Raises:
        ValueError: If a property name is not valid for Claude Code, or two attributes map to
            the same one.
    """
    attr_to_key = {attr: re.sub(r"[^a-z0-9]+", "_", attr.lower()).strip("_") for attr in attrs}
    for attr, key in attr_to_key.items():
        if not _SCHEMA_KEY_PATTERN.fullmatch(key):
            raise ValueError(f"Attribute {attr!r} gives an invalid schema property name {key!r}.")
    if len(set(attr_to_key.values())) != len(attr_to_key):
        raise ValueError(f"Attributes map to duplicate schema property names: {attr_to_key}")
    return attr_to_key


def build_output_schema(
    attr_to_key: dict[str, str], attr_to_value_to_class_idx: dict[str, dict[str, int]]
) -> dict:
    """Builds the JSON schema of a response: every attribute is required and takes one valid
    value."""
    return {
        "type": "object",
        "properties": {
            key: {"type": "string", "enum": list(attr_to_value_to_class_idx[attr]),
                  "description": attr}
            for attr, key in attr_to_key.items()
        },
        "required": list(attr_to_key.values()),
        "additionalProperties": False,
    }


def select_segment_ids(segment_ids: T.Sequence[str], limit: int | None) -> list[str]:
    """Selects all segment IDs, or ``limit`` of them evenly spaced over the split.

    Even spacing makes a small pilot cover many roads instead of the first one, and a later
    run without a limit contains the pilot's segments, so their calls are reused.
    """
    if limit is None or limit >= len(segment_ids):
        return list(segment_ids)
    step = len(segment_ids) / limit
    return [segment_ids[int(i * step)] for i in range(limit)]


def encode_segment_image(dataset, segment_id: str, frame_size: FrameSize) -> tuple[str, str]:
    """Encodes the image of a segment, as a media type and base64 data.

    Args:
        dataset: An ``IRAPDataset``.
        segment_id: The segment.
        frame_size: ``"default"`` for the frame the other models get
            (``IRAPDataset.load_frame``, by default 384×288), as lossless PNG. ``"full"`` for the
            source image at its full resolution, as JPEG, which keeps a 1920×1080 frame well below
            the request size limit.
    """
    from PIL import Image

    from vidlu_irap_gaim.vlm.image_utils import to_pil_image

    buffer = io.BytesIO()
    if frame_size == "default":
        to_pil_image(dataset.load_frame(segment_id)).save(buffer, format="PNG")
        media_type = "image/png"
    elif frame_size == "full":
        with Image.open(dataset.seg_to_paths[segment_id]["rgb"]) as image:
            image.convert("RGB").save(buffer, format="JPEG", quality=95)
        media_type = "image/jpeg"
    else:
        raise ValueError(f"Unknown frame size {frame_size!r}. Choose from {T.get_args(FrameSize)}.")
    return media_type, base64.b64encode(buffer.getvalue()).decode("ascii")


def build_user_message(media_type: str, image_base64: str) -> str:
    """Builds one ``stream-json`` input line: the segment image and the request."""
    return json.dumps({"type": "user", "message": {"role": "user", "content": [
        {"type": "image",
         "source": {"type": "base64", "media_type": media_type, "data": image_base64}},
        {"type": "text", "text": _USER_TEXT},
    ]}})


def build_claude_command(
    claude_executable: str,
    model: str,
    system_prompt_file: Path,
    schema: dict,
    effort: str,
) -> list[str]:
    """Builds the ``claude -p`` command for one call, which reads the user message from stdin."""
    return [
        claude_executable, "-p",
        "--model", model,
        "--effort", effort,
        "--system-prompt-file", str(system_prompt_file),
        "--json-schema", json.dumps(schema, ensure_ascii=False),
        "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        "--tools", "",
        "--setting-sources", "",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
    ]


def call_claude(
    command: list[str], user_message: str, cwd: Path, timeout_s: float
) -> tuple[dict, list[dict]]:
    """Runs one call.

    Returns:
        The ``result`` event and the ``rate_limit_info`` of each rate limit event.

    Raises:
        RuntimeError: If the output is not one ``result`` event in ``stream-json`` lines.
    """
    # Disables telemetry and the side requests a call would otherwise make with a small model.
    # Removes the effort environment variable, which Claude Code would otherwise apply instead of
    # the run's ``--effort`` (see ``build_claude_command``).
    env = {**{k: v for k, v in os.environ.items() if k != "CLAUDE_CODE_EFFORT_LEVEL"},
           "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
    process = subprocess.run(command, input=user_message + "\n", capture_output=True, text=True,
                             encoding="utf-8", cwd=cwd, env=env, timeout=timeout_s)
    try:
        events = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    except json.JSONDecodeError as e:
        raise RuntimeError(f"claude printed a line that is not JSON (exit code "
                           f"{process.returncode}). stderr:\n{process.stderr}") from e
    results = [e for e in events if e.get("type") == "result"]
    if len(results) != 1:
        raise RuntimeError(f"claude printed {len(results)} result events instead of 1 (exit code "
                           f"{process.returncode}). stderr:\n{process.stderr}")
    rate_limit_infos = [e["rate_limit_info"] for e in events if e.get("type") == "rate_limit_event"]
    return results[0], rate_limit_infos


def check_call_result(result: dict, rate_limit_infos: list[dict], segment_id: str) -> None:
    """Raises if a call did not give a structured output.

    Raises:
        ClaudeUsageLimitError: If a rate limit rejected the call.
        RuntimeError: For any other failed call.
    """
    for info in rate_limit_infos:
        if info.get("status") == "rejected":
            resets_at = (None if info.get("resetsAt") is None
                         else datetime.fromtimestamp(info["resetsAt"], timezone.utc))
            reset_text = "an unknown time" if resets_at is None else resets_at.isoformat()
            raise ClaudeUsageLimitError(
                f"The {info.get('rateLimitType')} usage limit is reached (segment {segment_id}). "
                f"It resets at {reset_text}. Run the same command again after that.", resets_at)
    if result.get("is_error") or result.get("structured_output") is None:
        raise RuntimeError(f"The call for segment {segment_id} failed: "
                           f"{json.dumps(result, ensure_ascii=False)[:4000]}")


def read_call_log(log_file: Path, run_config: dict) -> dict[str, dict]:
    """Reads the logged calls, by segment ID.

    Raises:
        ValueError: If a logged call was made with another run configuration, which would mix
            two runs in one set of predictions.
    """
    if not log_file.exists():
        return {}
    segment_to_record = {}
    with open(log_file, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["run_config"] != run_config:
                raise ValueError(
                    f"{log_file} holds calls made with another configuration "
                    f"({record['run_config']}) than this run ({run_config}). Use another "
                    "output directory.")
            segment_to_record[record["segment_id"]] = record
    return segment_to_record


def call_log_to_predictions(
    segment_to_record: dict[str, dict], attr_to_key: dict[str, str], segment_ids: T.Sequence[str]
) -> dict[str, dict[str, str]]:
    """Converts the call log to agent predictions, ``{segment_id: {attribute name: value}}``, in
    ``segment_ids`` order."""
    key_to_attr = {key: attr for attr, key in attr_to_key.items()}
    predictions = {}
    for segment_id in segment_ids:
        if (record := segment_to_record.get(segment_id)) is None:
            continue
        output = record["result"]["structured_output"]
        if set(output) != set(key_to_attr):
            raise ValueError(f"The logged output of segment {segment_id} has the properties "
                             f"{sorted(output)} instead of {sorted(key_to_attr)}.")
        predictions[segment_id] = {key_to_attr[key]: value for key, value in output.items()}
    return predictions


def get_logged_model_ids(segment_to_record: dict[str, dict]) -> set[str]:
    """Returns the model IDs that the logged calls report, e.g. ``claude-sonnet-5-5`` for
    ``sonnet``."""
    return {model_id for record in segment_to_record.values()
            for model_id in record["result"].get("modelUsage", {})}


def make_method_name(model_id: str, frame_size: FrameSize, effort: str) -> str:
    """Makes the method name of a run in its prediction file, from what distinguishes runs.

    Runs that differ in the model, the frame size or the effort are different methods. With one
    method name, irap-eval would take them for models of one method (see
    ``irap_evaluation.ModelInfo``).
    """
    return f"{model_id}_{frame_size}-frame_effort-{effort}"


def run_claude_classification(
    dataset_name: str,
    split: str,
    output_dir: str | Path,
    model: str,
    frame_size: FrameSize,
    effort: str,
    limit: int | None = None,
    num_workers: int = 4,
    prompt_config: str | None = None,
    timeout_s: float = 600.0,
    wait_for_reset: bool = False,
) -> AgentEvaluationResult:
    """Classifies the segments of a split with ``claude -p``, writes the agent predictions and
    evaluates them (``evaluate_agent_predictions``).

    The evaluation writes the prediction file only when every segment of the split is
    classified. Its method name comes from ``make_method_name``, and its details hold the run
    configuration.

    Args:
        dataset_name: A key of ``irap_data.IRAP_DATASET_FACTORIES``, e.g. ``"iRAP-BH"``.
        split: Dataset split (``"train"``, ``"val"``, ``"test"``).
        output_dir: Directory of the call log and the predictions file.
        model: The ``claude --model`` value. A full model ID keeps a resumed run on one model.
        frame_size: Which image of a segment to send (see ``encode_segment_image``).
        effort: The ``claude --effort`` value. It is required, because Claude Code's default
            depends on the model, the settings and the organization, and is not reported.
        limit: Number of segments, evenly spaced over the split (default: all).
        num_workers: Number of concurrent calls.
        prompt_config: Path to a custom ``attribute_prompts.yaml``.
        timeout_s: Time limit of one call.
        wait_for_reset: Whether to wait when the usage limit is reached, until it resets, and then
            continue, instead of raising ``ClaudeUsageLimitError``.

    Returns:
        The ``AgentEvaluationResult`` of ``evaluate_agent_predictions``.

    Raises:
        ClaudeUsageLimitError: If the usage limit is reached and ``wait_for_reset`` is false.
            Calls that finished are kept, and nothing is evaluated.
        ValueError: If ``wait_for_reset`` is true and the reset time is unknown or has passed (see
            ``compute_reset_wait_s``).
        ValueError: If the logged calls report more than one model.
    """
    from ._common import agent_artifact_paths, load_split_and_attrs

    claude_executable = shutil.which("claude")
    if claude_executable is None:
        raise FileNotFoundError("The claude executable (Claude Code) is not on PATH.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = agent_artifact_paths(output_dir, dataset_name, split)

    dataset, attr_to_value_to_class_idx, attrs_to_include = load_split_and_attrs(
        dataset_name, split)
    attr_to_key = compute_schema_keys(attrs_to_include)
    schema = build_output_schema(attr_to_key, attr_to_value_to_class_idx)
    system_prompt = _StructuredOutputResponseScheme(
        attr_to_value_to_class_idx,
        prompt_builder=build_prompt_builder(attr_to_value_to_class_idx, prompt_config),
    ).build_prompt(attrs_to_include, detail_level=DEFAULT_DETAIL_LEVEL)
    prompt_sha256 = hashlib.sha256(
        (system_prompt + json.dumps(schema, sort_keys=True) + _USER_TEXT).encode()).hexdigest()
    run_config = {"model": model, "effort": effort, "frame_size": frame_size,
                  "prompt_sha256": prompt_sha256}

    segment_ids = select_segment_ids(dataset.segment_ids, limit)
    segment_to_record = read_call_log(paths["claude_calls"], run_config)
    num_already_classified = sum(sid in segment_to_record for sid in segment_ids)
    print(f"{len(segment_ids)} segments, {num_already_classified} already classified, "
          f"{len(segment_ids) - num_already_classified} to classify with {model}.")

    try:
        with tempfile.TemporaryDirectory() as tmp:
            system_prompt_file = Path(tmp) / "system_prompt.md"
            system_prompt_file.write_text(system_prompt, encoding="utf-8")
            cwd = Path(tmp) / "cwd"  # empty, so that no project instructions are loaded
            cwd.mkdir()
            command = build_claude_command(claude_executable, model, system_prompt_file, schema,
                                           effort)
            classify = functools.partial(
                _classify_segment, dataset=dataset, frame_size=frame_size, command=command,
                cwd=cwd, timeout_s=timeout_s, run_config=run_config)
            # A successful `_run_calls` logs every pending segment, which ends the loop.
            while pending := [sid for sid in segment_ids if sid not in segment_to_record]:
                try:
                    _run_calls(pending, classify, num_workers, paths["claude_calls"],
                               segment_to_record)
                except ClaudeUsageLimitError as e:
                    if not wait_for_reset:
                        raise
                    wait_s = compute_reset_wait_s(e.resets_at, datetime.now(timezone.utc),
                                                  _RESET_WAIT_MARGIN_S)
                    print(f"{e}\nWaiting {wait_s / 3600:.2f} h for the reset.")
                    time.sleep(wait_s)
    finally:
        predictions = call_log_to_predictions(segment_to_record, attr_to_key, segment_ids)
        with open(paths["predictions"], "w", encoding="utf-8") as f:
            json.dump(predictions, f, indent=2, ensure_ascii=False)
        print(f"Saved predictions of {len(predictions)}/{len(segment_ids)} segments → "
              f"{paths['predictions']}")

    model_ids = get_logged_model_ids(segment_to_record)
    if len(model_ids) != 1:
        raise ValueError(f"The logged calls report the models {sorted(model_ids)} instead of one, "
                         "so the run has no single method name.")
    (model_id,) = model_ids
    evaluation = evaluate_agent_predictions(
        paths["predictions"], dataset_name, split, output_dir,
        method_name=make_method_name(model_id, frame_size, effort),
        configuration={"claude": {**run_config, "model_id": model_id}})
    print(f"\nModel reported by the calls: {model_id}")
    return evaluation


def _classify_segment(segment_id: str, dataset, frame_size: FrameSize, command: list[str],
                      cwd: Path, timeout_s: float, run_config: dict) -> dict:
    """Runs the call for one segment and returns its call log record."""
    user_message = build_user_message(*encode_segment_image(dataset, segment_id, frame_size))
    result, rate_limit_infos = call_claude(command, user_message, cwd, timeout_s)
    check_call_result(result, rate_limit_infos, segment_id)
    return {"segment_id": segment_id, "run_config": run_config, "result": result}


def _run_calls(
    segment_ids: list[str],
    classify_segment: T.Callable[[str], dict],
    num_workers: int,
    log_file: Path,
    segment_to_record: dict[str, dict],
) -> None:
    """Runs the calls concurrently and logs each finished one, in ``log_file`` and
    ``segment_to_record``.

    After the first failure, the calls that have not started are cancelled. The calls in progress
    finish and are logged, and the first failure is raised.
    """
    from tqdm import tqdm

    first_error = None
    with (ThreadPoolExecutor(num_workers) as pool, open(log_file, "a", encoding="utf-8") as log,
          tqdm(total=len(segment_ids)) as progress):
        futures = [pool.submit(classify_segment, segment_id) for segment_id in segment_ids]
        for future in as_completed(futures):
            if future.cancelled():
                continue
            try:
                record = future.result()
            except Exception as e:
                if first_error is None:
                    first_error = e
                    # The run stops at the first failure, so the calls that have not started
                    # would be wasted.
                    for f in futures:
                        f.cancel()
                continue
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            segment_to_record[record["segment_id"]] = record
            progress.update(1)
    if first_error is not None:
        raise first_error
