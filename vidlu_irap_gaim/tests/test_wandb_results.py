"""The summary items that `tools.wandb_results` makes from base results and sequential
enhancement summaries, without contacting W&B."""

import json

import pytest

from vidlu.experiments.tracking import get_wandb_run_id_path
from vidlu_irap_gaim.seq.pipeline import get_seq_enh_output_dir
from vidlu_irap_gaim.tools import wandb_results

CONFIGURATION_ID = "kacan_paper_3814d891"
BASE_CHECKPOINT_NAME = "4_4_0.590"


def _write_seq_enh_summary(experiment_dir, base_checkpoint_name=BASE_CHECKPOINT_NAME,
                           configuration_id=CONFIGURATION_ID, seq_enh_last=None):
    """Writes a summary, with the averages of the last checkpoints `seq_enh_last` if given."""
    path = (get_seq_enh_output_dir(experiment_dir, base_checkpoint_name)
            / f"{configuration_id}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    last = {} if seq_enh_last is None else dict(seq_enh_last=seq_enh_last)
    path.write_text(json.dumps(dict(averages={
        split: dict(base=dict(amF1=0.5, num_attributes=43), seq_enh=dict(amF1=0.6, aA=0.9),
                    **last)
        for split in ("val", "test")}, not_trained=[])))
    return path


@pytest.fixture
def experiment_dir(tmp_path, monkeypatch):
    """Makes an experiment directory with a W&B run in the project "irap-bih"."""
    monkeypatch.setenv("WANDB_PROJECT", "irap-bih")
    get_wandb_run_id_path(tmp_path).write_text("abc")
    return tmp_path


@pytest.fixture
def summary_updates(monkeypatch):
    """Records the calls of `update_wandb_run_summary` instead of contacting W&B."""
    updates = []
    monkeypatch.setattr(wandb_results, "update_wandb_run_summary",
                        lambda run_path, items, dry_run: updates.append((run_path, items, dry_run)))
    return updates


def test_base_results_and_seq_enh_summaries_become_summary_items(experiment_dir,
                                                                 summary_updates):
    _write_seq_enh_summary(experiment_dir)
    base_results = experiment_dir / "base.json"
    base_results.write_text(json.dumps(dict(best=dict(test=dict(amF1=0.55), val=dict(amF1=0.6)),
                                            last=dict(test=dict(amF1=0.54)))))
    wandb_results.update_wandb_results(experiment_dir, base_results=base_results, dry_run=True)
    [(run_path, items, dry_run)] = summary_updates
    assert run_path == "irap-bih/abc" and dry_run
    prefix = f"seq_enh/{CONFIGURATION_ID}"
    assert items == {
        "test_best/amF1": 0.55, "val_best/amF1": 0.6, "test_last/amF1": 0.54,
        **{key: value for split in ("val", "test") for key, value in {
            f"{prefix}/{split}/amF1": 0.6, f"{prefix}/{split}/aA": 0.9,
            f"{prefix}/base_on_seq_enh_segments/{split}/amF1": 0.5,
            f"{prefix}/base_on_seq_enh_segments/{split}/num_attributes": 43}.items()}}


def test_the_averages_of_the_last_checkpoints_have_keys_of_their_own(experiment_dir,
                                                                     summary_updates):
    _write_seq_enh_summary(experiment_dir, seq_enh_last=dict(amF1=0.58))
    wandb_results.update_wandb_results(experiment_dir, dry_run=True)
    [(_, items, _)] = summary_updates
    assert items[f"seq_enh/{CONFIGURATION_ID}_last/test/amF1"] == 0.58
    assert items[f"seq_enh/{CONFIGURATION_ID}/test/amF1"] == 0.6


def test_an_experiment_without_a_run_raises(tmp_path, summary_updates):
    _write_seq_enh_summary(tmp_path)
    with pytest.raises(FileNotFoundError):
        wandb_results.update_wandb_results(tmp_path)
    assert summary_updates == []


def test_a_base_result_of_an_unknown_checkpoint_raises(experiment_dir, summary_updates):
    base_results = experiment_dir / "base.json"
    base_results.write_text(json.dumps(dict(test_best=dict(amF1=0.55))))
    with pytest.raises(ValueError, match="test_best"):
        wandb_results.update_wandb_results(experiment_dir, base_results=base_results)
    assert summary_updates == []


def test_summaries_of_a_configuration_on_two_base_checkpoints_raise(experiment_dir,
                                                                    summary_updates):
    _write_seq_enh_summary(experiment_dir, base_checkpoint_name="1_1_0.611")
    last_summary_path = _write_seq_enh_summary(experiment_dir)
    with pytest.raises(ValueError, match=CONFIGURATION_ID):
        wandb_results.update_wandb_results(experiment_dir)
    wandb_results.update_wandb_results(experiment_dir, seq_enh_summaries=[last_summary_path])
    assert len(summary_updates) == 1


def test_a_file_that_is_not_a_summary_raises(experiment_dir, summary_updates):
    output_dir = get_seq_enh_output_dir(experiment_dir, BASE_CHECKPOINT_NAME)
    output_dir.mkdir()
    (output_dir / "other.json").write_text("{}")
    with pytest.raises(ValueError, match="other.json"):
        wandb_results.update_wandb_results(experiment_dir)


def test_no_results_raise(experiment_dir, summary_updates):
    with pytest.raises(ValueError):
        wandb_results.update_wandb_results(experiment_dir)
    assert summary_updates == []
