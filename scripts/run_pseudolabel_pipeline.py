#!/usr/bin/env python3
"""Semi-supervised pseudo-label pipeline.

Orchestrates three phases of pseudo-label self-training by calling run.py as
subprocesses. All data/model/trainer strings mirror run.py's positional
argument convention and default to IRAP BH values.

Usage examples:
  # Full pipeline (on-the-fly), IRAP defaults:
  python run_pseudolabel_pipeline.py

  # Only supervised phase:
  python run_pseudolabel_pipeline.py --phases supervised

  # Offline mode with class-balanced pseudo-labels and a custom labeled ratio:
  python run_pseudolabel_pipeline.py \\
    --data-supervised "irap_gaim.make_labeled_subset_data(irap_gaim.make_bh_data(use_ncontext_filter=False),labeled_ratio=0.05)" \\
    --data-offline "irap_gaim.make_pseudo_labeled_data(irap_gaim.make_bh_data(use_ncontext_filter=False),labeled_ratio=0.05,pseudo_labels_path='{pseudo_labels_path}')" \\
    --mode offline --kept-fraction 0.2

  # Generalising to another dataset (provide all four run.py args):
  python run_pseudolabel_pipeline.py \\
    --data-supervised "train,unlabeled,val:MyDataset{train,val}:(*d[0].split(100),d[1])" \\
    --data-semisup "train,train_u,val:MyDataset{train,val}:(*d[0].split(100),d[1])" \\
    --input-adapter id \\
    --model "MyModel" \\
    --trainer-supervised "tc.my_trainer" \\
    --trainer-pseudolabel "tc.my_trainer,train_step=MyPseudoLabelStep(pre_trained_teacher='{teacher_path}')" \\
    --trainer-offline "tc.my_offline_trainer" \\
    --data-offline "MyPseudoLabeledDataset(pseudo_labels_path='{pseudo_labels_path}')" \\
    --params "" --metrics ""
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from vidlu.training.checkpoint_manager import get_file_name_and_interface

SCRIPTS_DIR = Path(__file__).parent
RUN_PY = str(SCRIPTS_DIR / "run.py")

ALL_PHASES = ["supervised", "generate", "train-pseudolabel"]

# ── IRAP BH defaults ─────────────────────────────────────────────────────────
_IRAP_MODEL = (
    "irap_gaim.ImageSequenceClassifier"
    ",class_counts=irap_gaim.get_class_counts()"
    ",attention=False"
    ",sequence_length=3"
    ",encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False)"
)
_IRAP_TRAINER_PSEUDOLABEL = (
    "irap_gaim.irap_pseudo_label_trainer"
    ",train_step=irap_gaim.MultiAttributePseudoLabelStep("
    "pre_trained_teacher='{teacher_path}'"
    ",conf_thresh={conf_thresh}"
    ",temperature={temperature})"
)
# {selection} is `conf_thresh=...` or `kept_fraction=...` (see `_get_selection_argument`).
_IRAP_GENERATE_MODULE = (
    "vidlu_irap_gaim.tools.generate_pseudo_labels"
    ":run_pipeline(e"
    ",output='{pseudo_labels_path}'"
    ",{selection}"
    ",temperature={temperature})"
)


# ── Template substitution ─────────────────────────────────────────────────────

class _PartialDict(dict):
    """dict that returns '{key}' for missing keys, enabling partial str.format_map."""
    def __missing__(self, key):
        return f'{{{key}}}'


def _fill(template: str, **kwargs) -> str:
    """Fill known placeholders in template; leave unknown ones as-is."""
    return template.format_map(_PartialDict(**kwargs))


# ── Checkpoint discovery ──────────────────────────────────────────────────────

# The file that a checkpoint directory stores the model state in. `run.py` saves it separately
# from the rest of the training state (`vidlu.experiments.experiment.create_checkpoint_manager`).
# Derived rather than spelled out, so a change to the naming cannot leave this silently finding
# nothing.
MODEL_STATE_FILE_NAME, _ = get_file_name_and_interface("model_state")


def _ask_run_py_for_a_path(subcommand: str, data: str, input_adapter: str, model: str,
                           trainer: str, exp_suffix: str, params: str, metrics: str,
                           extra_args: tuple[str, ...] = ()) -> Path:
    """Asks run.py for a path belonging to the experiment identified by the arguments.

    run.py owns the experiment-to-directory mapping and the checkpoint naming, so asking it keeps 
    this pipeline from having to reimplement either. Both `get_path` (the experiment directory) and
    `get_checkpoint_path` (one checkpoint in it) print the path as the last line; other 
    initialization code prints to stdout before it.
    """
    cmd = [sys.executable, RUN_PY, subcommand,
           data, input_adapter, model, trainer,
           "-e", exp_suffix]
    if params:
        cmd += ["--params", params]
    if metrics:
        cmd += ["--metrics", metrics]
    cmd += list(extra_args)
    result = subprocess.run(cmd, capture_output=True, text=True, check=True, env=os.environ)
    return Path(result.stdout.strip().splitlines()[-1])


def _run_py_error_message(e: subprocess.CalledProcessError) -> str:
    """The most informative line of a failed run.py call.

    run.py installs a traceback formatter that writes to stdout, so the cause is the last line
    there rather than in stderr, which only holds warnings.
    """
    for stream in (e.stdout, e.stderr):
        if lines := (stream or "").strip().splitlines():
            return lines[-1]
    return str(e)


def _get_experiment_dir(data: str, input_adapter: str, model: str, trainer: str,
                        exp_suffix: str, params: str, metrics: str) -> Path:
    """The directory holding the experiment's checkpoints, e.g. /data/experiments/states/<name>."""
    return _ask_run_py_for_a_path("get_path", data, input_adapter, model, trainer, exp_suffix,
                                  params, metrics)


def _find_best_checkpoint(data: str, input_adapter: str, model: str, trainer: str,
                          exp_suffix: str, params: str, metrics: str) -> Path:
    """The model state file of the experiment's best checkpoint, loadable as a teacher."""
    try:
        checkpoint_dir = _ask_run_py_for_a_path(
            "get_checkpoint_path", data, input_adapter, model, trainer, exp_suffix, params,
            metrics, extra_args=("--which", "best"))
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f'No checkpoint found for the "{exp_suffix}" experiment. Did the "supervised" phase'
            f" complete successfully?\n{_run_py_error_message(e)}")
    return checkpoint_dir / MODEL_STATE_FILE_NAME


# ── Subprocess runner ─────────────────────────────────────────────────────────

def _run(cmd: list[str]) -> None:
    print("\n[pipeline] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=os.environ)


# ── Phase runners ─────────────────────────────────────────────────────────────

def run_supervised(args) -> None:
    cmd = [sys.executable, RUN_PY, "train",
           args.data_supervised, args.input_adapter, args.model, args.trainer_supervised,
           "-d", args.device,
           "-e", f"{args.name}_supervised"]
    if args.params:
        cmd += ["--params", args.params]
    if args.metrics:
        cmd += ["--metrics", args.metrics]
    if args.resume:
        cmd += ["-r", args.resume]
    _run(cmd)


def _get_selection_argument(args) -> str:
    """The argument of `generate_pseudo_labels` that selects the pseudo-labels."""
    if args.kept_fraction is not None:
        return f"kept_fraction={args.kept_fraction}"
    return f"conf_thresh={args.conf_thresh}"


def run_generate(args, pseudo_labels_path: Path) -> None:
    generate_module = _fill(
        args.generate_module,
        pseudo_labels_path=str(pseudo_labels_path),
        selection=_get_selection_argument(args),
        conf_thresh=args.conf_thresh,
        temperature=args.temperature,
    )
    pseudo_labels_path.parent.mkdir(parents=True, exist_ok=True)
    # The teacher's experiment: the data string is part of the experiment ID, so it is the one
    # the teacher was trained with.
    cmd = [sys.executable, RUN_PY, "test",
           args.data_supervised, args.input_adapter, args.model, args.trainer_supervised,
           "-d", args.device,
           "-e", f"{args.name}_supervised",
           "-r", "best",
           "-m", generate_module]
    if args.params:
        cmd += ["--params", args.params]
    _run(cmd)


def run_train_onthefly(args, teacher_path: Path) -> None:
    trainer = _fill(
        args.trainer_pseudolabel,
        teacher_path=str(teacher_path),
        conf_thresh=args.conf_thresh,
        temperature=args.temperature,
    )
    cmd = [sys.executable, RUN_PY, "train",
           args.data_semisup, args.input_adapter, args.model, trainer,
           "-d", args.device,
           "-e", f"{args.name}_train_pseudolabel_onthefly"]
    if args.params:
        cmd += ["--params", args.params]
    if args.metrics:
        cmd += ["--metrics", args.metrics]
    if args.resume:
        cmd += ["-r", args.resume]
    _run(cmd)


def run_train_offline(args, pseudo_labels_path: Path) -> None:
    data_offline = _fill(args.data_offline, pseudo_labels_path=str(pseudo_labels_path))
    cmd = [sys.executable, RUN_PY, "train",
           data_offline, args.input_adapter, args.model, args.trainer_offline,
           "-d", args.device,
           "-e", f"{args.name}_train_pseudolabel_offline"]
    if args.params:
        cmd += ["--params", args.params]
    if args.metrics:
        cmd += ["--metrics", args.metrics]
    if args.resume:
        cmd += ["-r", args.resume]
    _run(cmd)


# ── Pre-flight checks ─────────────────────────────────────────────────────────

def _resolve_pseudo_labels_path(args) -> Path:
    if args.pseudo_labels:
        return Path(args.pseudo_labels)
    # Derive experiments_dir from get_path output
    try:
        exp_dir = _get_experiment_dir(
            args.data_supervised, args.input_adapter, args.model,
            args.trainer_supervised, f"{args.name}_supervised",
            args.params, args.metrics,
        )
        experiments_dir = exp_dir.parent.parent  # strip /<exp_name> and /states
    except Exception:
        experiments_dir = Path(".")
    return experiments_dir / "pseudo_labels" / f"{args.name}.npz"


def _check_supervised_exists(args) -> None:
    try:
        exp_dir = _get_experiment_dir(
            args.data_supervised, args.input_adapter, args.model,
            args.trainer_supervised, f"{args.name}_supervised",
            args.params, args.metrics,
        )
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            "ERROR: Could not resolve supervised experiment directory. "
            "Run the 'supervised' phase first or check your --data-supervised / --model / --trainer-supervised args."
            f"\n{_run_py_error_message(e)}"
        )
    if not exp_dir.exists():
        raise SystemExit(
            f"ERROR: Supervised experiment directory does not exist: {exp_dir}\n"
            "Run --phases supervised first."
        )


def _check_npz_exists(pseudo_labels_path: Path) -> None:
    if not pseudo_labels_path.exists():
        raise SystemExit(
            f"ERROR: Pseudo-labels file not found: {pseudo_labels_path}\n"
            "Run --phases generate first, or pass --pseudo-labels PATH."
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # run.py factory string args
    g = parser.add_argument_group("run.py factory strings (mirror run.py positional args)")
    g.add_argument("--data-supervised",
                   default="irap_gaim.make_labeled_subset_data(irap_gaim.make_bh_data(use_ncontext_filter=False),labeled_ratio=0.1)",
                   help="Data factory for the supervised (teacher) and generate phases:"
                        " make_labeled_subset_data with the arguments of --data-semisup and"
                        " --data-offline, so that the teacher trains only on the labeled split"
                        " and the generate phase labels its 'unlabeled' split")
    g.add_argument("--data-semisup",
                   default="irap_gaim.make_semisup_data(irap_gaim.make_bh_data(use_ncontext_filter=False),labeled_ratio=0.1)",
                   help="Data factory for the on-the-fly train-pseudolabel phase")
    g.add_argument("--data-offline",
                   default="irap_gaim.make_pseudo_labeled_data(irap_gaim.make_bh_data(use_ncontext_filter=False),labeled_ratio=0.1,pseudo_labels_path='{pseudo_labels_path}')",
                   help="Data factory for offline train-pseudolabel phase; {pseudo_labels_path} is filled by the script")
    g.add_argument("--input-adapter", default="standardize",
                   help="Input adapter string (run.py 2nd positional arg)")
    g.add_argument("--model", default=_IRAP_MODEL,
                   help="Model factory string (run.py 3rd positional arg)")
    g.add_argument("--trainer-supervised", default="irap_gaim.irap_local_rec_trainer",
                   help="Trainer for supervised phase")
    g.add_argument("--trainer-pseudolabel", default=_IRAP_TRAINER_PSEUDOLABEL,
                   help="Trainer template for on-the-fly phase; {teacher_path}, {conf_thresh}, {temperature} are filled")
    g.add_argument("--trainer-offline", default="irap_gaim.irap_pseudo_label_offline_trainer",
                   help="Trainer for offline train-pseudolabel phase")
    g.add_argument("--params",
                   default="id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt",
                   help="--params value passed to run.py (empty string to omit)")  # TODO: un-hard-code irap_gaim/vistas.pt
    g.add_argument("--metrics",
                   default="irap_gaim.get_irap_metrics(irap_gaim.make_bh_data(use_ncontext_filter=False)['train'])",
                   help="--metrics value passed to run.py (empty string to omit)")
    g.add_argument("--generate-module", default=_IRAP_GENERATE_MODULE,
                   help="run.py -m value for the generate phase. {pseudo_labels_path},"
                        " {selection} (conf_thresh=... or kept_fraction=...), {conf_thresh} and"
                        " {temperature} are filled")

    # Pipeline control
    p = parser.add_argument_group("pipeline control")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--conf-thresh", type=float, default=0.8,
                           help="Keeps the pseudo-labels whose maximum probability exceeds it."
                                " Filled into {conf_thresh} in template strings (default:"
                                " %(default)s)")
    selection.add_argument("--kept-fraction", type=float, default=None,
                           help="Keeps the most confident fraction of the pseudo-labels of each"
                                " attribute and predicted class (class-balanced, see"
                                " select_class_balanced). Needs --mode offline")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Filled into {temperature} placeholder in template strings (default: 1.0)")
    p.add_argument("--mode", choices=["onthefly", "offline", "both"], default="onthefly",
                   help="Pseudo-label training mode (default: onthefly)")
    p.add_argument("--phases", nargs="+", default=["all"],
                   metavar="PHASE",
                   help="Phases to run: all, or subset of: supervised generate train-pseudolabel")
    p.add_argument("--name", default="pseudolabel",
                   help="Base name prefix for experiment suffixes (default: pseudolabel)")
    p.add_argument("--device", default="cuda",
                   help="PyTorch device string (default: cuda)")
    p.add_argument("--pseudo-labels", default=None, metavar="PATH",
                   help="Path to existing .npz; skips generate if provided")
    p.add_argument("-r", "--resume", default=None,
                   choices=["?", "strict", "best", "restart"],
                   help="Pass -r <value> to supervised and train-pseudolabel subprocesses")

    args = parser.parse_args()

    if args.kept_fraction is not None and args.mode != "offline":
        raise SystemExit("ERROR: --kept-fraction selects the pseudo-labels of the whole unlabeled"
                         " set, which only the offline mode generates. Use --mode offline.")

    # Resolve phases
    if args.phases == ["all"]:
        phases = set(ALL_PHASES)
    else:
        invalid = set(args.phases) - set(ALL_PHASES)
        if invalid:
            raise SystemExit(f"ERROR: Unknown phases: {invalid}. Valid: {ALL_PHASES}")
        phases = set(args.phases)

    # Resolve pseudo-labels path
    pseudo_labels_path = _resolve_pseudo_labels_path(args)

    # Pre-flight checks
    needs_supervised_exp = (
        "generate" in phases
        or ("train-pseudolabel" in phases and args.mode in ("onthefly", "both"))
    )
    if needs_supervised_exp and "supervised" not in phases:
        _check_supervised_exists(args)

    if "train-pseudolabel" in phases and args.mode in ("offline", "both"):
        if "generate" not in phases and not (args.pseudo_labels and Path(args.pseudo_labels).exists()):
            _check_npz_exists(pseudo_labels_path)

    # ── Run phases ────────────────────────────────────────────────────────────

    if "supervised" in phases:
        run_supervised(args)

    if "generate" in phases:
        if args.mode == "onthefly":
            print("[pipeline] Warning: --mode onthefly — skipping generate phase (unused).")
        else:
            if args.pseudo_labels:
                print(f"[pipeline] Warning: --pseudo-labels provided; generate will write to {pseudo_labels_path}")
            run_generate(args, pseudo_labels_path)

    if "train-pseudolabel" in phases:
        if args.mode in ("onthefly", "both"):
            # Discover teacher checkpoint
            teacher_path = _find_best_checkpoint(
                args.data_supervised, args.input_adapter, args.model,
                args.trainer_supervised, f"{args.name}_supervised",
                args.params, args.metrics,
            )
            print(f"[pipeline] Teacher checkpoint: {teacher_path}")
            run_train_onthefly(args, teacher_path)

        if args.mode in ("offline", "both"):
            _check_npz_exists(pseudo_labels_path)
            run_train_offline(args, pseudo_labels_path)


if __name__ == "__main__":
    main()
