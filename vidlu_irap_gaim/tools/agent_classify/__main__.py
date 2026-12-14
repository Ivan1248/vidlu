"""
Single frontend for agent-based iRAP attribute classification.

The workflow has two phases with the agent running externally in between, so this
exposes two subcommands:

    # 1. Build the task list + prompt for the agent.
    python -m vidlu_irap_gaim.tools.agent_classify prepare \\
        --dataset iRAP-BH --split test --output-dir ./agent_run/

    # 2. (the agent reads the prompt, classifies, and writes
    #     agent_predictions_iRAP-BH_test.json into ./agent_run/)

    # 3. Score the agent's predictions against ground truth. `prepare` prints this
    #    exact command, with --predictions pointing at the file the agent wrote.
    python -m vidlu_irap_gaim.tools.agent_classify evaluate \\
        --dataset iRAP-BH --split test \\
        --predictions ./agent_run/agent_predictions_iRAP-BH_test.json

Alternatively, the ``claude`` subcommand runs Claude Code itself, one ``claude -p`` call per
segment (see ``claude_cli.py``), without the ``prepare`` step, and evaluates the predictions. It
writes the prediction file when it has classified the whole split:

    python -m vidlu_irap_gaim.tools.agent_classify claude \\
        --dataset iRAP-Vietnam-2026-11-26 --split val --output-dir ./claude_run/ \\
        --model claude-sonnet-5-5 --frame-size default --effort high --limit 50

Artifact file names are defined once in ``_common.agent_artifact_paths``.
"""

import argparse

from irap_data import BH_DATASET_NAME, IRAP_DATASET_FACTORIES

from .claude_cli import run_claude_classification
from .prepare import prepare_agent_tasks
from .evaluate import evaluate_agent_predictions


def _cmd_prepare(args):
    from ._common import agent_artifact_paths

    result = prepare_agent_tasks(
        dataset_name=args.dataset,
        split=args.split,
        output_dir=args.output_dir,
        limit=args.limit,
        prompt_config=args.prompt_config,
        context_offsets=args.context_offsets,
    )
    predictions = agent_artifact_paths(args.output_dir, args.dataset, args.split)["predictions"]
    # The options that select the scored segments and the context window of the prediction file.
    run_options = "" if args.limit is None else f" --limit {args.limit}"
    run_options += " --context-offsets " + " ".join(map(str, args.context_offsets))
    print(f"\nDone. Files written to {result['tasks_file'].parent}/")
    print(f"  Task list:    {result['tasks_file'].name}")
    print(f"  Agent prompt: {result['prompt_file'].name}")
    print(
        "\nNext: have the agent follow the prompt (it writes "
        f"{predictions.name}), then run:\n"
        f"  python -m vidlu_irap_gaim.tools.agent_classify evaluate "
        f"--dataset {args.dataset} --split {args.split}{run_options} --predictions {predictions}"
    )


def _cmd_claude(args):
    run_claude_classification(
        dataset_name=args.dataset,
        split=args.split,
        output_dir=args.output_dir,
        model=args.model,
        frame_size=args.frame_size,
        limit=args.limit,
        num_workers=args.num_workers,
        effort=args.effort,
        context_offsets=args.context_offsets,
        num_examples=args.num_examples,
        prompt_config=args.prompt_config,
        wait_for_reset=args.wait_for_reset,
    )


def _cmd_evaluate(args):
    evaluate_agent_predictions(
        predictions_file=args.predictions,
        dataset_name=args.dataset,
        split=args.split,
        output_dir=args.output_dir,
        method_name=args.method_name,
        limit=args.limit,
        context_offsets=args.context_offsets,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Agent-based iRAP attribute classification (prepare/evaluate)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Args common to both subcommands, declared once.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", choices=list(IRAP_DATASET_FACTORIES),
                        default=BH_DATASET_NAME, help=f"Dataset (default: {BH_DATASET_NAME})")
    common.add_argument("--split", choices=["train", "val", "test"], default="test",
                        help="Dataset split (default: test)")
    common.add_argument("--output-dir", default="agent_run",
                        help="Shared run directory for the tasks, prompt, agent predictions, "
                             "and evaluation results (default: agent_run)")
    common.add_argument("--limit", type=int, default=None,
                        help="Number of segments, evenly spaced over the split (default: all). "
                             "Evaluate a run with its limit.")
    common.add_argument("--context-offsets", type=int, nargs="+", default=[0],
                        help="Positions along the road, relative to the segment in driving "
                             "order, of the frames that the agent gets, e.g. 0 -1 -4. They must "
                             "contain 0. Evaluate a run with its offsets. (default: 0)")

    # Arguments of the subcommands that build the prompt.
    prompt = argparse.ArgumentParser(add_help=False)
    prompt.add_argument("--prompt-config", default=None,
                        help="Custom attribute_prompts.yaml path "
                             "(default: vlm/attribute_prompts.yaml)")

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_prepare = subparsers.add_parser(
        "prepare", parents=[common, prompt],
        help="Generate the agent task list and prompt")
    p_prepare.set_defaults(func=_cmd_prepare)

    p_claude = subparsers.add_parser(
        "claude", parents=[common, prompt],
        help="Classify with Claude Code (claude -p) and write the agent predictions")
    p_claude.add_argument("--model", required=True,
                          help="claude --model value, preferably a full model ID "
                               "(e.g. claude-sonnet-5-5)")
    p_claude.add_argument("--frame-size", required=True, choices=["default", "full"],
                          help="default: the frame the other models get (by default 384x288). "
                               "full: the source image at full resolution.")
    p_claude.add_argument("--num-workers", type=int, default=4,
                          help="Number of concurrent calls (default: 4)")
    p_claude.add_argument("--effort", required=True,
                          help="claude --effort value, e.g. high (see claude --help)")
    p_claude.add_argument("--num-examples", type=int, default=0,
                          help="Number of labeled examples from the training split, with the "
                               "same frames as the segment to classify (default: 0)")
    p_claude.add_argument("--wait-for-reset", action="store_true",
                          help="When the usage limit is reached, wait until it resets and continue "
                               "(default: stop, and running the command again continues the run)")
    p_claude.set_defaults(func=_cmd_claude)

    p_evaluate = subparsers.add_parser(
        "evaluate", parents=[common],
        help="Score the agent's predictions against ground truth")
    p_evaluate.add_argument("--predictions", required=True,
                            help="Agent predictions JSON (the file the agent wrote; "
                                 "the prepare step prints its path)")
    p_evaluate.add_argument("--method-name", default="agent",
                            help="Method name in the prediction file (default: agent)")
    p_evaluate.set_defaults(func=_cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
