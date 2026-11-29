"""Offline pseudo-label generation for semi-supervised learning.

This module generates hard pseudo-labels for unlabeled data using a frozen pre-trained teacher
model. The pseudo-labels are selected either by a fixed confidence threshold or class-balanced
(see `select_class_balanced`).
"""

import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
import typing as T

from vidlu_irap_gaim.training.semisup import (get_log_odds_and_predictions, select_above_threshold,
                                              select_class_balanced)


def _get_input(sample) -> torch.Tensor:
    x = sample.get('rgb', sample.get('input')) if isinstance(sample, dict) else sample[0]
    return x if isinstance(x, torch.Tensor) else torch.tensor(x)


def generate_pseudo_labels(
    model: torch.nn.Module,
    dataset,
    *,
    conf_thresh: float | None = None,
    kept_fraction: float | None = None,
    temperature: float = 1.0,
    batch_size: int = 32,
    device: str = 'cuda',
) -> dict:
    """Generate hard pseudo-labels for an unlabeled dataset.

    Exactly one of `conf_thresh` and `kept_fraction` selects the pseudo-labels.

    Args:
        model: Pre-trained frozen teacher model. Should accept input and return
               a tuple of (B, K_i) logit tensors (one per attribute).
        dataset: Unlabeled dataset to generate pseudo-labels for.
        conf_thresh: Keeps the predictions whose maximum probability exceeds it.
        kept_fraction: Keeps the most confident fraction of the predictions of each attribute and
            predicted class (see `select_class_balanced`).
        temperature: Temperature for softmax scaling. >1 flattens, <1 sharpens.
        batch_size: Batch size for inference.
        device: Device to run inference on ('cuda' or 'cpu').

    Returns:
        Dictionary with:
        - 'labels': (N, A) int16 array, -1 for predictions that are not kept
        - 'confidences': (N, A) float32 array, max softmax probability per (sample, attr)
        - 'segment_ids': (N,) str array (if dataset provides 'segment_id' field)
    """
    if (conf_thresh is None) == (kept_fraction is None):
        raise ValueError("Exactly one of conf_thresh and kept_fraction must be given.")
    model = model.to(device)
    model.eval()

    N = len(dataset)
    batch_log_odds, batch_predictions = [], []
    segment_ids = []
    has_segment_id = False

    # Run inference on all samples
    with torch.no_grad():
        for batch_start in tqdm(range(0, N, batch_size), desc="Generating pseudo-labels"):
            batch_samples = [dataset[i]
                             for i in range(batch_start, min(batch_start + batch_size, N))]
            out_batch = model(torch.stack([_get_input(s) for s in batch_samples]).to(device))
            if not isinstance(out_batch, (tuple, list)):
                out_batch = (out_batch,)

            log_odds, predictions = get_log_odds_and_predictions(out_batch, temperature)
            batch_log_odds.append(log_odds.cpu())
            batch_predictions.append(predictions.cpu())

            # Collect segment_ids if available
            for sample in batch_samples:
                if isinstance(sample, dict) and 'segment_id' in sample:
                    segment_ids.append(sample['segment_id'])
                    has_segment_id = True

    log_odds = torch.cat(batch_log_odds)
    predictions = torch.cat(batch_predictions).numpy()
    mask = (select_above_threshold(log_odds, conf_thresh).numpy() if kept_fraction is None
            else select_class_balanced(predictions, log_odds.numpy(), kept_fraction))

    result = {
        'labels': np.where(mask, predictions, -1).astype(np.int16),
        'confidences': torch.sigmoid(log_odds).numpy(),
    }

    if has_segment_id:
        # A string array rather than an object array, which `np.load` reads only with pickling.
        result['segment_ids'] = np.array(segment_ids, dtype=str)

    print(f"\nPseudo-label coverage:")
    print(f"  Overall: {mask.mean():.1%} ({mask.sum()} / {mask.size})")
    for i, cov in enumerate(mask.mean(axis=0)):
        print(f"  Attribute {i}: {cov:.1%}")

    return result


def save_pseudo_labels(
    result: dict,
    output_path: T.Union[str, Path],
) -> None:
    """Save pseudo-labels to a compressed .npz file.

    Args:
        result: Dictionary from generate_pseudo_labels().
        output_path: Path to save .npz file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **result)
    print(f"Saved pseudo-labels to {output_path}")


def run_pipeline(e, output: T.Union[str, Path], *, conf_thresh: float | None = None,
                 kept_fraction: float | None = None, temperature: float = 1.0,
                 split: str = "unlabeled") -> None:
    """Run pseudo-label generation pipeline from a TrainingExperiment.

    Intended to be called as a module hook via run.py, with the arguments of the teacher's
    training run, whose data is `make_labeled_subset_data(...)`:
        test -r best -m "vidlu_irap_gaim.tools.generate_pseudo_labels:run_pipeline(e,output='...',kept_fraction=0.2)"

    Args:
        e: TrainingExperiment with model already loaded from best checkpoint.
        output: Path to save the resulting .npz file.
        conf_thresh, kept_fraction: See `generate_pseudo_labels`.
        temperature: Temperature for softmax scaling.
        split: The split of `e.data` to generate pseudo-labels for, by default the `unlabeled`
            split of `make_labeled_subset_data`.
    """
    device = next(e.trainer.model.parameters()).device
    result = generate_pseudo_labels(
        model=e.trainer.model,
        dataset=e.data[split],
        conf_thresh=conf_thresh,
        kept_fraction=kept_fraction,
        temperature=temperature,
        device=str(device),
    )
    save_pseudo_labels(result, output)


if __name__ == '__main__':
    print("Please use this script programmatically by importing generate_pseudo_labels().")
    print("Example:")
    print("  from vidlu_irap_gaim.tools.generate_pseudo_labels import generate_pseudo_labels, save_pseudo_labels")
    print("  result = generate_pseudo_labels(model, dataset, kept_fraction=0.2)")
    print("  save_pseudo_labels(result, 'pseudo_labels.npz')")
