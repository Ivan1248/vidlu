# vidlu_irap_gaim

ViDLU extension for iRAP attribute recognition on road segments. The code is based on https://github.com/mkacan/irap_gaim [1].

The extension is discovered by ViDLU via the `vidlu_` extension naming convention:
- Python package name: `vidlu_irap_gaim`
- Factory namespace name: `irap_gaim`

## Table of contents

- [Installation & requirements](#installation--requirements)
- [Data layout](#data-layout)
- [Package structure](#package-structure)
- [Quickstart (supervised training)](#quickstart-supervised-training)
- [Encoders](#encoders)
- [Metrics & dynamic weighting](#metrics--dynamic-weighting)
- [Semi-supervised learning with pseudo-labels](#semi-supervised-learning-with-pseudo-labels)
- [Joint BH + Vietnam training](#joint-bh--vietnam-training)
- [Multi-scale inference](#multi-scale-inference)
- [VLM integration (zero-shot & fine-tuning)](#vlm-integration-zero-shot--fine-tuning)
- [Inference & visualization](#inference--visualization)
- [Feature export & sequential enhancement](#feature-export--sequential-enhancement)
- [API reference](#api-reference)
- [Troubleshooting](#troubleshooting)

## Installation & requirements

If you run from the repository checkout, make sure the repo root is on `PYTHONPATH` so `vidlu_irap_gaim` is importable. No separate install step is required.

Core dependencies (see `requirements.txt`):

```
numpy, opencv-python, pillow, tqdm
torch>=1.9.0, torchvision>=0.9.0
matplotlib, scikit-learn, streamlit
timm>=1.0.20, huggingface_hub>=0.30   # ViT backbones and their weight downloads
```

For VLM inference (optional):

```
transformers>=5.14, qwen-vl-utils>=0.0.8, pyyaml>=6.0
```

For VLM fine-tuning (optional): `peft`, `bitsandbytes`, `accelerate`. Qwen3.5 additionally benefits from `causal-conv1d` and `flash-linear-attention` (fused Gated-DeltaNet kernels; transformers falls back to a slower pure-torch path without them).

## Data layout

Set `IRAP_HOME` to a directory that contains a directory per dataset, named like the dataset (`irap_data.DATASET_PRESETS`), with the images and the metadata JSONs:
- `iRAP-BH/`
- `iRAP-Vietnam-2026-11-26/`, and other iRAP-Vietnam builds, each named by the date of its metadata. `make_vietnam_data` requires the `dataset_name` of the build, which goes into the headers of prediction files, so that the evaluation server scores them on the same build.

The metadata is expected to include (at minimum):
- `splits.json`
- `segment_id_to_data_paths_rel.json`
- `segment_id_to_road_data.json`
- `attribute_metadata.json`
- `road_id_to_segment_id_sequence.json`

### Training-split sizes

With the default context sequence `(0, -1, -4)`:

| Release | Training examples |
|---|---|
| iRAP-BH, `use_ncontext_filter=False` | 213,755 |
| iRAP-BH, `use_ncontext_filter=True` | 209,459 |
| iRAP-Vietnam | 10,818 |

A natural BH:Vietnam ratio of **19.8:1** (19.4:1 with the N-context filter), which is what the `combined_train_loader_f` mixing ratio should be read against (see [Joint BH + Vietnam training](#joint-bh--vietnam-training)), and which puts the two releases in different regimes for choosing a fine-tuning strategy (see [Encoders](#encoders)). These counts are worth stating explicitly because several configuration choices only make sense relative to them.

### Inspecting the label distribution

Neither of these tools loads an image.

```bash
# Per-split example counts, for iRAP-BH without the N-context filter. Runs as a plain file,
# without importing vidlu.
IRAP_HOME=~/data/datasets python vidlu_irap_gaim/tools/dataset_split_sizes.py

# Class frequencies of every attribute, label coverage, class balance, and rare and missing
# classes, with plots, for the labeled segments and for the reference evaluation set.
# Attributes a release does not annotate are named once and left out.
IRAP_HOME=~/data/datasets irap-dataset-stats report iRAP-Vietnam-2026-11-26 -o reports/vietnam

# Every class of every attribute in one figure, the most skewed attributes first.
IRAP_HOME=~/data/datasets irap-dataset-stats plot iRAP-Vietnam-2026-11-26 --split train \
  --sort-attributes imbalance --sort-classes count -o vietnam_skew.png
```

`irap-dataset-stats` is part of `irap_data`. Its [README](https://github.com/Ivan1248/irap-tools/tree/main/packages/irap_data#dataset-statistics-report) describes the outputs and options. Pass `--context-offsets 0,-1,-4` to also report the segments that a model with these context offsets is trained and evaluated on.

### N-context filtering

`make_bh_data` requires `use_ncontext_filter`. With `False`, it uses all segments that pass the label and context checks, as the evaluation sets of `irap_evaluation` do, and as `make_irap_data_by_name('iRAP-BH')` and `make_vlm_data('iRAP-BH')` do without the argument. The original code also applies an N-context filter: it keeps a segment only if it and its 10 neighbours on each side are in the split's precomputed pickle file:
- `$IRAP_HOME/iRAP-BH/seg_to_res/train.pickle`
- `$IRAP_HOME/iRAP-BH/seg_to_res/val.pickle`
- `$IRAP_HOME/iRAP-BH/seg_to_res/test.pickle`

To reproduce the experiments of Kačan et al. [1], enable the filter:

```bash
python scripts/run.py train \
  "irap_gaim.make_bh_data(use_ncontext_filter=True)" \
  "id" \
  "..." "..."
```

**Experiments with a data string without the argument.** Before irap_data 0.4.0, the filter was on by default, so a data string such as `"irap_gaim.make_bh_data()"` loaded the filtered data. Such a string raises a `TypeError`. The data string is part of the experiment path, but `--pre` is not, so this `--pre` restores the old default for testing, resuming or sequential enhancement of such an experiment, without changing its path:

```bash
--pre "irap_gaim.make_bh_data = irap_gaim.make_bih_data = partial(irap_gaim.make_bh_data, use_ncontext_filter=True)"
```

The VLM data factories `make_vlm_bh_data` and `make_vlm_bih_data` are replaced by `make_vlm_data`. For an experiment with one of them in its data string, this `--pre` defines them, with the filter unless the data string passes `use_ncontext_filter`:

```bash
--pre "irap_gaim.make_vlm_bh_data = irap_gaim.make_vlm_bih_data = partial(irap_gaim.make_vlm_data, 'iRAP-BH', use_ncontext_filter=True)"
```

## Package structure

The datasets and the canonical attribute subset come from [`irap_data`](https://github.com/Ivan1248/irap-tools/tree/main/packages/irap_data), and the offline evaluation of saved predictions from [`irap_evaluation`](https://github.com/Ivan1248/irap-tools/tree/main/packages/irap_evaluation), both in irap-tools (see `requirements.txt`).

```
vidlu_irap_gaim/
├── __init__.py                  # Public API exports
├── class_frequencies.py         # Most common classes (sparse VLM defaults, baselines)
├── losses.py                    # MultiAttributeCrossEntropyLoss
├── metrics.py                   # The iRAP evaluation protocol (get_irap_metrics)
├── peft_utils.py                # LoRA / QLoRA wiring shared by the VLM classifiers and encoders
├── prediction_files.py          # Writes irap_evaluation prediction files
├── frame_features.py            # Frame features computed once, for the linear probe on them
├── models/                      # Neural network models and encoders
│   ├── classification.py        # ImageSequenceClassifier
│   ├── multiscale.py            # MultiScaleSequenceInference
│   ├── pretraining.py           # Vistas pre-training helpers
│   ├── resnet_backbone.py       # Legacy ResNet implementation
│   └── encoders/
│       ├── base.py              # FrameEncoder: the backbone contract
│       ├── resnet.py            # ResNetEncoder (ImageNet / Vistas)
│       ├── vit.py               # ViTEncoder, dinov2_vit_encoder, HF download helpers
│       ├── mae.py               # MAEEncoder, mae_vit_encoder
│       ├── timm_vit.py          # TimmViTEncoder: SigLIP 2, SPAR, DINOv3
│       ├── qwen_vision.py       # Qwen3VLVisionEncoder (LoRA)
│       ├── precomputed.py       # PrecomputedFeatureEncoder: frames that are features
│       └── attention.py         # Attention pooling
├── training/                    # Training infrastructure
│   ├── configs.py               # Trainer configurations (supervised, semi-sup, pseudo-label, VLM)
│   ├── optim.py                 # EncoderOptimizerMaker (trainability + layer-wise LR decay)
│   ├── steps.py                 # MultiScaleSupervisedStep, MultiAttributePseudoLabelStep
│   ├── extensions.py            # FreezeThenFinetune, MultiAttributeScorePrinter, VisualizationExtension
│   ├── dynamic_weights.py       # DynamicBalancedRecallWeights (per-epoch class reweighting)
│   ├── semisup.py               # Semi-supervised splits, pseudo-label selection
│   └── jitter.py                # Color jitter augmentation
├── seq/                         # Sequential enhancement (LSTM smoothing)
│   ├── pipeline.py              # train_seq_enh, extract_seq_enh_outputs, write_seq_enh_predictions
│   ├── configurations.py        # SeqEnhConfiguration, LSTMOptions, the Kačan et al. configurations
│   ├── dataset.py               # SeqEnhDataset, make_seq_enh_data factory
│   ├── missing_positions.py     # The NaN marker of missing window positions
│   ├── models.py                # GeneralLSTMModel for temporal smoothing
│   └── feats.py                 # Output export to .npy files, packing
├── vlm/                         # Vision-Language Model integration
│   ├── models/                  # Zero-shot predictors
│   │   ├── base.py              # BaseVLMPredictor, VLMPredictionResult, VLMSessionResult
│   │   ├── base_hf.py           # Base of the HuggingFace predictors
│   │   ├── base_vllm.py         # Base of the vLLM predictors
│   │   ├── qwen3_vl.py          # Qwen3VLPredictor (HuggingFace)
│   │   ├── qwen3_vl_vllm.py     # Qwen3VLvLLMPredictor (vLLM engine)
│   │   ├── qwen36_vl_vllm.py    # Qwen36VLvLLMPredictor (vLLM engine)
│   │   ├── gemma4_vl.py         # Gemma4VLPredictor (HuggingFace)
│   │   ├── gemma4_vl_vllm.py    # Gemma4VLvLLMPredictor (vLLM engine)
│   │   ├── generation.py        # Generation bookkeeping shared with the fine-tuned classifiers
│   │   ├── thinking.py          # Separating thinking blocks from responses
│   │   └── qwen_utils.py, gemma_utils.py  # Chat message construction
│   ├── prompts.py               # PromptBuilder with configurable detail levels
│   ├── response_scheme.py       # Response format schemes (Standard, JSON, Indexed, Sparse)
│   ├── response_parser.py       # Parse VLM text responses to structured predictions
│   ├── predictions.py           # Parsed predictions to tensors and JSON
│   ├── scoring.py               # Scoring parsed predictions, with two treatments of unusable responses
│   ├── image_utils.py           # Conversion between PIL, NumPy and PyTorch images
│   ├── attribute_prompts.yaml   # YAML prompt configuration
│   └── finetuning/              # LoRA fine-tuning pipeline
│       ├── model.py             # Qwen3VLClassifier / Qwen35Classifier / Gemma4VLClassifier (LoRA wrappers)
│       ├── dataset.py           # VLMIRAPDataset, make_vlm_data
│       ├── loading.py           # load_finetuned_classifier (a checkpoint without an experiment)
│       ├── predictor.py         # VLMClassifierPredictor, run_eval, run_full_eval, run_zero_shot_eval
│       └── steps.py             # VLMTrainStep, VLMEvalStep
├── tools/                       # Utility scripts and visualization
│   ├── vis_utils.py             # Frames with a prediction panel, for the inference tools
│   ├── inference.py             # Evaluation hook for structured predictions
│   ├── inference_visualization.py  # Standalone PNGs from a model state
│   ├── generate_pseudo_labels.py   # Offline pseudo-label generation
│   ├── baseline_random.py       # Random baseline predictor
│   ├── attribute_most_common_report.py  # Attribute frequency analysis
│   ├── dataset_split_sizes.py   # Per-split example counts
│   ├── wandb_results.py         # Existing results into the summary of a W&B run
│   ├── vlm_inference.py         # VLM evaluation pipeline
│   ├── compare_session_modes.py # Comparison of VLM runs with different attrs_per_session
│   ├── vlm_benchmark.py         # VLM benchmarking
│   ├── vlm_prompt.py            # Custom prompts on a fine-tuned checkpoint
│   ├── vlm_chat_app.py          # The same in the browser (Streamlit)
│   ├── dump_module_names.py     # Linear submodules of a VLM, for choosing LoRA targets
│   ├── agent_classify/          # Classification by an external agent: prepare, evaluate
│   └── plot_lr_simple.py, plot_per_attr.py  # Ad-hoc plots
└── tests/                       # pytest tests
```

## Quickstart (supervised training)

**Important**: the dataset returns RGB in \([0,1]\) and **each encoder applies its own normalization**, so the input-adapter positional is **`id` for every backbone**. The statistics a backbone needs are a property of how it was pretrained, so they are read from the checkpoint (timm's `resolve_model_data_config`, or Hugging Face's `preprocessor_config.json`) rather than chosen on the command line. `ResNetEncoder` is the exception, since it is trained here from ImageNet or Vistas initialization rather than carrying its own statistics: it takes `pixel_stats=data.train.info.pixel_stats` explicitly.

### ResNet encoder (Vistas-pretrained backbone)

Deterministic loading and fitting to 384×288 in the dataset (`frame_fit`, see `irap_data.make_irap_data`), photometric jitter in the trainer.

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "irap_gaim.make_bh_data(use_ncontext_filter=False)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.irap_local_rec_trainer" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "irap_gaim.get_irap_metrics(data.train)" \
  -e 1
```

**Where to put `vistas.pt`**: place it at `<VIDLU_PRETRAINED>/irap_gaim/vistas.pt` so `--params "...:irap_gaim/vistas.pt"` resolves correctly.

**Epoch schedule (2 + 8 vs the original 2 + 13)**: `irap_local_rec_trainer` defaults to `epoch_count=10` (2 frozen + 8 finetune), matching the epoch counts of the original repo's `train_local_rec_paper_ep10.sh` variant (but not its per-epoch LR decay; see below). The original *paper* recipe (`train_local_rec.py` argparse defaults and `train_local_rec_paper.sh`) is 2 frozen + **13** finetune = **15** epochs. To reproduce the 15-epoch recipe without any code change, override the trainer's `epoch_count` (and `eval_count`, so the per-epoch validation recall that `DynamicBalancedRecallWeights` consumes is still computed every epoch) in the trainer factory string:

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "irap_gaim.make_bh_data(use_ncontext_filter=True)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.irap_local_rec_trainer,epoch_count=15,eval_count=15" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "irap_gaim.get_irap_metrics(data.train)"
```

`FreezeThenFinetune` unfreezes at epoch 2 regardless of the total, so `epoch_count=15` yields the 2-frozen + 13-finetune schedule. (Note: `scripts/run.py -e` is the experiment-name suffix, *not* an epoch count; the `-e 1` in the smoke-test command above only labels the run.)

**LR decay adapts to the epoch count**: `FreezeThenFinetune` fixes each phase's *total* LR decay at the paper's values (0.8² frozen, 0.88¹³ finetune) and derives the per-epoch multiplicative factor as `total ** (1/phase_length)`. With `epoch_count=15` this is exactly the paper's 0.8/0.88 per epoch; the default `epoch_count=10` compresses the same total decay into 8 finetune epochs (≈0.812/epoch), so it ends at the paper's final LR rather than matching `train_local_rec_paper_ep10.sh`, which keeps 0.88/epoch and therefore ends the shorter run at a higher LR.

### DINOv2 ViT encoder

```bash
IRAP_HOME=/path/to/IRAP_HOME python scripts/run.py train \
  "irap_gaim.make_bh_data(use_ncontext_filter=False)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.dinov2_vit_encoder,variant='dinov2_vitb14',params_dir=dirs.pretrained)" \
  "irap_gaim.irap_local_rec_trainer" \
  --metrics "irap_gaim.get_irap_metrics(data.train)"
```

### MAE ViT encoder (ImageNet-pretrained)

Loads a Hugging Face `ViTMAEModel` (`facebook/vit-mae-base` by default) as a plain ViT feature extractor — MAE random masking is disabled (`mask_ratio=0`). It applies ImageNet normalization, read from the checkpoint's own `preprocessor_config.json`:

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "irap_gaim.make_bh_data(use_ncontext_filter=False)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.mae_vit_encoder,variant='facebook/vit-mae-base',params_dir=dirs.pretrained)" \
  "irap_gaim.irap_local_rec_trainer_nofreeze" \
  --metrics "irap_gaim.get_irap_metrics(data.train)"
```

Use `variant='facebook/vit-mae-large'` / `'-huge'` (or any HF ViT-MAE repo id) for larger models. `irap_local_rec_trainer` (freeze-then-finetune) also works, since the encoder pools by CLS token and so has no `pool_parameters()` (the frozen phase trains heads only).

### Qwen3-VL image encoder (LoRA fine-tuning)

Uses the **vision tower** of `Qwen/Qwen3-VL-8B-Instruct` as the backbone, fine-tuned with LoRA (the base tower stays frozen). This is distinct from `Qwen3VLClassifier`, which fine-tunes the whole generative VLM. The tower is run per frame, so the model's own image processor handles patchification and Qwen normalization — feed raw `[0,1]` inputs with the `id` adapter. Requires `peft` (and `bitsandbytes` for 4-bit):

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "irap_gaim.make_bh_data(use_ncontext_filter=False)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.Qwen3VLVisionEncoder,model_id='Qwen/Qwen3-VL-8B-Instruct',lora_r=16,load_in_4bit=True)" \
  "irap_gaim.irap_vit_lora" \
  --metrics "irap_gaim.get_irap_metrics(data.train)"
```

`irap_vit_lora` puts the encoder in `'lora'` trainability, so the optimizer receives the heads and the adapters only. The encoder rejects `'all'` outright: its base tower is loaded frozen (and optionally 4-bit quantized) and is never checkpointed, so training it would produce weights a resumed run could not restore. Only `attention=False` is supported for now, because the feature map needs a uniform patch grid across the batch and Qwen patchifies at dynamic resolution.

### SigLIP 2, SPAR, and DINOv3 (timm backbones)

These three are the same timm vision transformer with different weights, so one encoder class covers them. Each declares its own normalization and feature width, and frames are encoded at their native 384×288 (an 18×24 patch grid) — `dynamic_img_size=True` resamples the position embeddings, and DINOv3 uses RoPE and is resolution-agnostic by construction.

| Backbone | Factory | timm model | Dim | Normalization |
|---|---|---|---|---|
| SigLIP 2 ViT-B/16 @512 | `siglip2_vit_encoder(variant='base-512')` | `vit_base_patch16_siglip_512.v2_webli` | 768 | mean = std = 0.5 |
| SPAR ALL SigLIP2 ViT-B/16 | `siglip2_vit_encoder(variant='base-512', spar_params_path=...)` | same module | 768 | mean = std = 0.5 |
| DINOv3 ViT-L/16 | `dinov3_vit_encoder(variant='large')` | `vit_large_patch16_dinov3.lvd1689m` | 1024 | ImageNet |

Three fine-tuning regimes, one trainer config each — all backbone-agnostic, so only the model string changes between them:

| Trainer | Regime | Optimizer |
|---|---|---|
| `irap_linear_probe` | heads only, backbone frozen and in evaluation mode, its pooling included | AdamW, lr 1e-3, cosine |
| `irap_vit_linear_probe` | heads and a parametric pooling head, backbone frozen but in training mode | AdamW, lr 1e-3, cosine |
| `irap_vit_partial_finetune` | last `num_trainable_blocks` blocks + output norm + pooling head | AdamW, lr 1e-4, wd 0.05, `layer_decay` 0.75, heads ×10 |
| `irap_vit_finetune_llrd` | full fine-tune, **ViT-B** | AdamW, lr 1e-4, wd 0.05, `layer_decay` 0.65, heads ×10, warmup + cosine |
| `irap_vitl_finetune_llrd` | full fine-tune, **ViT-L** | same but `layer_decay` 0.75 |
| `irap_vit_lora` | LoRA adapters only (needs `lora_r=` on the encoder) | AdamW, lr 1e-4, cosine, **batch 4** |

**The linear probes.** `irap_linear_probe` trains only the heads, for any encoder: the backbone is a fixed feature extractor (`trainable='none'`), and `FrameEncoder` keeps it in evaluation mode, so that its batch normalization uses and keeps its running statistics. `irap_vit_linear_probe` (`trainable='pool'`) also trains the encoder's pooling parameters and leaves the backbone in training mode. For DINOv3 with `pooling='cls+avg'`, which has no pooling parameters, the two train the same parameters and give the same features, since the ViT has no batch normalization, and its dropout and drop path rates are timm's default 0. For ResNet-18 they differ: `'pool'` trains its SPP, five BN-ReLU-conv blocks pretrained on Vistas, and the batch normalization of the frozen backbone adapts to the batches. So the ResNet-18 linear probe is `irap_linear_probe`. `irap_frame_feature_linear_probe` is the probe on features computed once, see [Linear probe on frame features computed once](#linear-probe-on-frame-features-computed-once). The learning rate of the probes is a trainer-string argument, e.g. `"irap_gaim.irap_linear_probe,epoch_count=5,optimizer_f=ot(lr=1e-2)"`.

All of these use `batch_size=12`, the same as the ResNet recipe, so switching backbones changes one thing rather than two. A 3-frame example is 3 backbone images, so that is 36 images per step: roughly 4 GB for a ViT-B full fine-tune and 12 GB for ViT-L, or ~6 GB with `grad_checkpointing=True` on the encoder. `irap_vit_lora` is the exception at batch 4, because its original user is the 8B Qwen3-VL tower; a timm ViT under LoRA can override it to 12.

Batch size and learning rate are coupled — MAE states its rate as `base_lr * batch/256` — while the rates above are absolute, so scale the rate if you override `batch_size`.

`layer_decay` differs by depth because it compounds over blocks: the values are MAE's (`--layer_decay 0.65` for ViT-B, `0.75` for ViT-L/H, `--weight_decay 0.05`; He et al., [arXiv:2111.06377](https://arxiv.org/abs/2111.06377), and the reference implementation's [FINETUNE.md](https://github.com/facebookresearch/mae/blob/main/FINETUNE.md)). At 0.65 a 24-block ViT-L would train its first block at ~3e-5 of the base rate. Each config has a `*_nodyn` variant without `DynamicBalancedRecallWeights`.

#### Which regime to start with — measured on Vietnam (2026-09-02)

MAE's values come from ImageNet-1k fine-tuning (1.28M images), and iRAP-Vietnam's 10,818 training examples are ~0.8% of that, which argues for probing or partially fine-tuning a 300M-parameter ViT-L. **That argument does not survive contact with the data.** DINOv3 ViT-L, iRAP-Vietnam, `val/amF1` over the 34 attributes that were scoreable on Vietnam with the earlier 41-attribute canonical subset (the current subset has 35; all numbers in this section are on the 34):

| Regime | Epochs | amF1 | Runs |
|---|---|---|---|
| `irap_vit_linear_probe` | 56 | 0.4189 | 1 |
| `irap_vit_partial_finetune` | 56 | 0.4334 | 2 (mean) |
| `irap_vitl_finetune_llrd` | 5–20 | 0.4542 | 8 (mean) |

Full fine-tuning wins monotonically, and it does so while the two cheaper regimes get the *longer* schedule. For reference, the ResNet-18/Vistas recipe (`irap_local_rec_trainer`) reaches 0.4022 on the same split, so DINOv3 ViT-L full fine-tuning is **+0.052 over the pre-ViT baseline**.

**The noise floor is ~0.007 amF1.** Four configurations were run twice under different experiment tags; the replicate spreads were 0.0072, 0.0064, 0.0063 and 0.0091. Treat any difference below ~0.01 as unmeasured. In particular:

- The full-fine-tuning cluster (0.449–0.458 across `epoch_count` 5/10/20 and `attention` on/off) is **one result, not a ranking**.
- `attention=True` is indistinguishable from `attention=False` — 0.4576 vs 0.4574 and 0.4512 vs 0.4502 in the two matched pairs — while costing parameters and compute. Leave it off.

`epoch_count` is the one axis worth reading closely, because the three metrics disagree. From 5 to 20 epochs, amF1 is flat, `val/acc` rises slightly (0.806 → 0.813–0.823), and `val/loss` is far worse for every longer run (1.52 at 5 epochs against 2.22–3.19 at 10 and 2.85 at 20). Longer training buys a little majority-class accuracy, no macro-F1, and much worse calibration. So prefer **`epoch_count=5`**: cheaper, and the only sane choice if the confidences are consumed downstream (thresholded pseudo-labels — see [semisup.md](semisup.md)).

Backbones at a matched regime (`irap_vit_partial_finetune`, 56 epochs, Vietnam):

| Backbone | amF1 |
|---|---|
| DINOv3 ViT-L | 0.4334 |
| DINOv3 ViT-B | 0.4305 |
| SigLIP 2 ViT-B | 0.4055 |
| SPAR ALL SigLIP 2 ViT-B | 0.3997 |

DINOv3 beats SigLIP 2 by ~0.028, comfortably above the noise floor; SPAR's distillation does not help on this task; and **ViT-L is indistinguishable from ViT-B under partial fine-tuning**. The extra capacity only pays under a full fine-tune, where DINOv3 ViT-L reaches 0.4542 against SPAR-SigLIP 2 ViT-B's 0.4304 (and SPAR degrades to 0.4066 when its schedule is stretched to 20 epochs, so it overfits faster than DINOv3 does).

**DINOv3 ViT-B under `irap_vit_finetune_llrd` has not been run**, and is the obvious missing cell: if it matches ViT-L it is the same result at roughly a third of the compute and without `grad_checkpointing`.

Qwen3-VL-8B's vision tower under 4-bit LoRA reaches 0.4316 over 40 epochs — level with partially fine-tuned DINOv3, below full fine-tuning, at 8B parameters. Not a promising direction on this data. (Those runs used `irap_local_rec_trainer_qwen_nodyn`, a Qwen-specific unweighted variant that is **not in this checkout**; reproducing them needs that config committed first.)

**On BH none of this is measured.** The only BH ViT run so far is a SigLIP 2 linear probe (0.5425 over the earlier 41-attribute subset, not comparable to any Vietnam number). The a priori argument that full fine-tuning is at least as safe on 209,459 examples still stands, and the Vietnam result now supports it rather than opposing it.

Run `irap_vit_linear_probe` once per backbone regardless, though for a different reason: it is the clean measurement of *backbone quality*, which is what the SPAR-vs-SigLIP 2 and DINOv3 comparisons are actually asking. A full fine-tune on 209k examples can relearn enough to wash out the differences between backbones.

Do the backbone comparison on **Vietnam first**: it is 19x smaller, it is the primary target, and it is the setting where pretrained feature quality matters most. Confirm the winner on BH rather than sweeping there.

Note that heavy class imbalance is **not** an argument for freezing the backbone: the trunk is shared across all attributes and is trained by every example, so its effective sample size is the whole split. Rare classes are a head-and-loss problem — that is what `DynamicBalancedRecallWeights` addresses — and freezing the backbone does nothing for them.

Linear probing on SigLIP 2, on BH:

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "irap_gaim.make_bh_data(use_ncontext_filter=False)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.siglip2_vit_encoder,variant='base-512')" \
  "irap_gaim.irap_vit_linear_probe" \
  --metrics "irap_gaim.get_irap_metrics(data.train)"
```

DINOv3 ViT-L on Vietnam, probing the frozen backbone — the regime DINOv3 is designed and evaluated for:

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-11-26')" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.dinov3_vit_encoder,variant='large')" \
  "irap_gaim.irap_vit_linear_probe" \
  --metrics "irap_gaim.get_irap_metrics(data.train)"
```

For partial or full fine-tuning, swap in `irap_vit_partial_finetune` or `irap_vitl_finetune_llrd` and add `grad_checkpointing=True` to the encoder — it trades compute for activation memory, which is what makes three frames of a 24-block ViT-L fit.

DINOv3 weights are gated behind Meta's [DINOv3 licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license): accept it on the model page and export `HF_TOKEN`, or the download fails with HTTP 401.

#### DINOv3 specifics

- **It is meant to be frozen — but on iRAP it should not be.** The paper's claim is that "a single frozen SSL backbone can serve as a universal visual encoder that achieves state-of-the-art performance on challenging downstream tasks" ([arXiv:2508.10104](https://arxiv.org/abs/2508.10104)), and every downstream result in it uses a frozen backbone. It publishes **no full-fine-tuning recipe**, so `irap_vitl_finetune_llrd`'s values are MAE's, not DINOv3's. Transplanted recipe notwithstanding, full fine-tuning beats the frozen probe by 0.035 amF1 on Vietnam — ~5x the run-to-run spread — so the frozen-backbone claim does not transfer to iRAP attribute classification (see the regime table above).
- **Pooling.** `dinov3_vit_encoder` defaults to `pooling='cls+avg'` — the class token concatenated with the average patch token, giving a 2048-d feature. That is what DINOv3's own linear evaluation classifies (`dinov3/eval/linear.py`, `use_avgpool`). timm's default head averages the patch tokens alone and discards the class token, which is *not* the evaluated protocol; pass `pooling='default'` to get it back.
- **The probe learning rate wants sweeping.** DINOv3's linear evaluation does not fix one: it sweeps `1e-5 … 1e-1` (SGD, momentum 0.9, weight decay 0, batch 128, 10 epochs, cosine) and reports the best. `irap_vit_linear_probe`'s single `lr=1e-3` is the least-justified number in these configs. This is also the main caveat on the regime table above: the probe rung is a single run at a single unswept LR, so 0.4189 is a lower bound on what probing can do. The full-vs-probe gap (0.035, ~5x the noise floor) is large enough that it is unlikely to close entirely, but the margin is not established until the sweep runs.
- **Resolution.** DINOv3 ViTs use RoPE and have no position-embedding table, so 288×384 is handled natively with no interpolation.
- Register tokens: ViT-L/16 has a class token plus 4 registers; both are excluded from the spatial feature map.

#### Linear probe on frame features computed once

As DINOv3's linear evaluation does, the backbone computes the features of each frame once, without augmentation, and only the heads are trained on them, with the balanced loss and the metrics of the normal training. The heads, the learned features of missing frames and the optimizer are those of `irap_linear_probe` on the model with the backbone. So the two probes differ in the colour jitter, and in that the training step of `irap_linear_probe` runs the backbone under mixed precision, while the cached features are computed in float32, as in evaluation. Two steps:

1. `extract_frame_features` caches the pooled features of every frame that the windows of the data read, also those of the `unlabeled_*` splits, computed by the model's frame encoder in evaluation mode. The cache directory is keyed by the experiment and its loaded checkpoint, if any, and printed and returned. The features of a frame are the same in every window, so each frame is encoded once, e.g. DINOv3's 2048-d class and mean patch token:

   ```sh
   python scripts/run.py test "d=irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-12-13',context_window=irap_gaim.ContextWindow.optional_except_zero((0,-1,-4))); data=dict(d, val_quick=d.val)" id "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,sequence_length=3,allow_missing_frames=data.train.info.context_window.has_optional_offsets,encoder_f=partial(irap_gaim.dinov3_vit_encoder,variant='large')" irap_gaim.irap_linear_probe --metrics "irap_gaim.get_irap_metrics(data.val)" -s 0 -m "irap_gaim:extract_frame_features(e)"
   ```

2. `make_frame_feature_data` turns the iRAP datasets into datasets whose input is the `(3, D)` stack of the cached features of the frames of each window, with a missing frame (all NaN) where the window has one. An `ImageSequenceClassifier` with a `PrecomputedFeatureEncoder` reads it, and its heads and missing-frame features are trained by `irap_frame_feature_linear_probe`. The images are not loaded. Training, evaluation, checkpoints and prediction files are those of any experiment:

   ```sh
   python scripts/run.py train "d=irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-12-13',context_window=irap_gaim.ContextWindow.optional_except_zero((0,-1,-4))); f=irap_gaim.make_frame_feature_data(d,feature_dir='<directory of step 1>'); data=dict(f, val_quick=f['val'])" id "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,sequence_length=3,allow_missing_frames=data.train.info.context_window.has_optional_offsets,encoder_f=irap_gaim.PrecomputedFeatureEncoder" "irap_gaim.irap_frame_feature_linear_probe,epoch_count=5,optimizer_f=ot(lr=1e-3)" --metrics "irap_gaim.get_irap_metrics(data.val)" -s 0
   ```

   Prediction files: the same arguments, then `-r -m "irap_gaim.tools.inference:run(e,split='val',save_images=False,save_predictions=True,method_name=...,other_training_datasets=['LVD-1689M'])"`. `save_images=False` is needed, since the inputs are not images.

The learning rate in the trainer string makes a sweep a set of experiments with their own names. One extraction serves every seed and learning rate. `make_frame_feature_data` reports the frames of its windows that the cache lacks, e.g. if its data have other splits than those of the extraction.

#### SPAR

[SPAR](https://github.com/naomikombol/SPAR) (*Single-Pass Any-Resolution ViT for Open-vocabulary Segmentation*, Kombol, Martinović, Šegvić & Tolias, CVPR 2026, [arXiv:2604.02252](https://arxiv.org/abs/2604.02252)) distils a finely-strided sliding-window teacher into a single-pass student, which makes the backbone much better behaved away from its native resolution — the regime here, since frames are 384×288 and the tower was pretrained at 512×512. **"ALL" means all parameters were trained** (SPAR's default unfreezes only the last two blocks), distilled on 25k SA-1B images. The architecture is unchanged, so it is a drop-in weight swap against stock SigLIP 2, which makes the two a clean A/B.

The weights are published as Google Drive files rather than on a hub, so download the "SPAR ALL SigLIP2" checkpoint from the SPAR README into `dirs.pretrained` and pass its path. Only the ViT trunk is used; the open_clip wrapper and text tower are stripped, and loading is strict, so a wrong extraction fails instead of leaving the backbone partly random:

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-11-26')" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.siglip2_vit_encoder,variant='base-512',spar_params_path=dirs.pretrained/'SPAR_ALL_ViT-B-16-SigLIP2-512.pt')" \
  "irap_gaim.irap_vit_finetune_llrd" \
  --metrics "irap_gaim.get_irap_metrics(data.train)"
```

Note that SPAR's own published hyperparameters (AdamW 2e-5, constant LR, 10 epochs, batch 1, MSE) are a *distillation* recipe and say nothing about classification fine-tuning; the recipes above come from MAE/DINOv3 instead.

### iRAP-Vietnam

iRAP-Vietnam shares the attribute schema (`attribute_metadata.json`) with iRAP-BH, but does not annotate 8 of the 43 canonical attributes (the flow attributes, Upgrade cost, Roadworks, Bicycle facility); those columns are the ignore label `-1` in every Vietnam target, so the loss skips them per example and the metrics report `n=0` for them.

```bash
CUDA_VISIBLE_DEVICES=0 IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-11-26')" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.irap_local_rec_trainer" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "irap_gaim.get_irap_metrics(data.train)"
```

`get_irap_metrics` takes the dataset whose attributes it evaluates, usually the loaded training split, `data.train`.

#### Missing context frames

The data factories take a `context_window` (`irap_gaim.ContextWindow`, see the `irap_data` README): the offsets of the frames of an example, and the contiguous range of offsets whose segments must exist and have an image. Frames outside that range are optional. The default, `ContextWindow.required((0, -1, -4))`, leaves out the segments whose context frames are not all available: in iRAP-Vietnam the first labeled segments of every road sequence and the short sequences, 1,715 of 13,663 train segments and 149 of 1,563 val segments (2026-11-11 metadata). With `ContextWindow.optional_except_zero((0, -1, -4))`, which requires only the segment's own frame, at offset 0, they are kept, with missing frames, whose values are all NaN, and the model has to accept them with `allow_missing_frames`:

```bash
python scripts/run.py train \
  "irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-11-26',context_window=irap_gaim.ContextWindow.optional_except_zero((0,-1,-4)))" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,allow_missing_frames=data.train.info.context_window.has_optional_offsets,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.irap_local_rec_trainer" \
  --metrics "irap_gaim.get_irap_metrics(data.train)"
```

- **Model.** `ImageSequenceClassifier` encodes only the present frames. For a missing frame, the heads get learned features of its position in the sequence (`MissingFrameEmbedding`) in place of its pooled features and attention outputs. They start as zeros and are trained with the heads: at the heads' learning rate and without weight decay in `EncoderOptimizerMaker`, and like every other parameter in the trainers with one parameter group, e.g. `irap_local_rec_trainer`. A model without `allow_missing_frames` has no such parameters and raises an error on missing frames, on the first call already, so that a model and data that do not match do not train on NaN.
- **Training-time scores** are on all segments with an image and labels, the full set of `irap_evaluation`, rather than only on the segments that have all context frames. To compare such a run with others, use the scores of `irap-eval` on its reference set.
- **Prediction files** have the context offsets `[0]`, so `irap-eval` scores them on the reference set and the full set, which is their model-compatible set. The optional offsets are in the model details under `optional_context_offsets`.
- **Sequential enhancement** on such a base model covers the same segments with `with_missing_positions` (see [Feature export & sequential enhancement](#feature-export--sequential-enhancement)).
- **Semi-supervised perturbations** keep missing frames missing. The color-jitter perturbation (`ColorJitterAttack`) leaves them as they are. `ph20_attack` and `ph3_attack` perturb each frame as an image, with its own parameters, so a missing frame stays all-NaN and the other frames of its example stay finite.

## Encoders

Every encoder implements `FrameEncoder` (`models/encoders/base.py`):

```python
forward(frames: (B, 3, H, W) in [0, 1]) -> (feature_map: (B, C, gh, gw), pooled: (B, D))
                               # widths are resolution-independent; the classifier's heads
                               # are sized from the output of its first call
pixel_stats                    # the normalization applied, from the checkpoint
set_trainable('none' | 'pool' | 'lora' | 'all')  # 'none' keeps it in evaluation mode
param_groups(lr=, weight_decay=, layer_decay=)
```

| Encoder | Factory | Pretrained weights | `'pool'` trains | Notes |
|---------|---------|-------------------|-----------------|-------|
| ResNet-18 | `ResNetEncoder(pretrained=True, pixel_stats=...)` | ImageNet (torchvision) | SPP | Good baseline; takes the dataset's statistics |
| ResNet-18 + Vistas | `ResNetEncoder(pretrained=False, pixel_stats=...)` + `--params` | Vistas `.pt` file | SPP | Best for road scenes; load via `--params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt"` |
| DINOv2 ViT-B/14 | `dinov2_vit_encoder(variant='dinov2_vitb14')` | Auto-downloaded | — (CLS) | Self-supervised; no `--params` needed |
| MAE ViT-B/16 | `mae_vit_encoder(variant='facebook/vit-mae-base')` | Auto-downloaded (HF) | — (CLS) | Masking disabled |
| SigLIP 2 ViT-B/16 | `siglip2_vit_encoder(variant='base-512')` | Auto-downloaded (timm) | attention pooling | 768-d; mean = std = 0.5 |
| SPAR ALL SigLIP2 | `siglip2_vit_encoder(variant='base-512', spar_params_path=...)` | Manual (Google Drive) | attention pooling | Resolution-robust SigLIP 2; see [SPAR](#spar) |
| DINOv3 ViT-L/16 | `dinov3_vit_encoder(variant='large')` | Auto-downloaded (HF, **gated**) | — (CLS ⊕ average) | 2048-d pooled; needs `HF_TOKEN` |
| Qwen3-VL vision tower | `Qwen3VLVisionEncoder(model_id='Qwen/Qwen3-VL-8B-Instruct',lora_r=16)` | Auto-downloaded (HF) | — | LoRA only; use `irap_vit_lora`; needs `peft` |
| Precomputed features | `PrecomputedFeatureEncoder` | – | – | Its frames are `(D,)` features computed beforehand, e.g. those of `make_frame_feature_data`, and it has no parameters |

## Metrics & dynamic weighting

### Metrics

`irap_gaim.get_irap_metrics(...)` builds one `vidlu.metrics.MultiAttributeClassificationMetrics` over the canonical 43-attribute subset: per attribute an `AttributeSpec(index, class_count)`, with the index taken from the schema order of `dataset.info.attr_to_value_to_class_idx`. Attributes the release does not annotate (via `info.attr_to_num_labeled`) are dropped, since they would otherwise score NaN from an empty confusion matrix. The metric itself is generic: any dataset with several categorical properties of one input can use it directly, e.g. `MultiAttributeClassificationMetrics({"gender": (0, 2), "age": (1, 5)}, metrics=("amF1", "aA", "_F1"))`. Accuracy is reported as `aA`, the mean over attributes of the per-attribute accuracies, which is the original `train_local_rec.py` definition (`accuracy_score` per attribute, then `np.mean` over the attributes). An accuracy pooled over all labeled (segment, attribute) pairs agrees with `aA` on BH, where every segment is labeled for every attribute, and differs on IRAP-Vietnam, whose attributes have different label counts.

```bash
--metrics "irap_gaim.get_irap_metrics(data.train)"
```

### Support-restricted metrics (`_suppN`)

`amF₁` is the mean over attributes of each attribute's macro-F₁, so on a small split it averages over many classes with single-digit support, whose F₁ is close to a coin flip. A metric name may therefore carry a `_suppN` suffix — **restricted to classes with at least `N` ground-truth examples in the evaluated split**.

The suffix is spelled out rather than borrowing the `@N` of Precision@k / AP@0.5, where `@` denotes a cutoff on the *predictions* (rank, IoU) and would invite exactly the wrong reading; `supp` rather than `sup` because `sup` reads as a supremum. The nearest established convention is the many-/medium-/few-shot split of long-tailed recognition, which buckets by *training* frequency; this thresholds on evaluation-split support instead, for the reason in the first bullet below.

| Name | Meaning |
|---|---|
| `amF1_suppN` | `amF₁` over classes with support ≥ `N` (scalar, shown on the console) |
| `mF1_suppN` | the same per attribute (a dict: a `MultiAttributeScorePrinter` column, not on the log line) |
| `nc_suppN` | how many classes entered that attribute's mean |

Thresholds default to `IRAP_CLASS_SUPPORT_THRESHOLDS = (5, 10)`; pass `get_irap_metrics(data.val, min_class_supports=(5, 20))` to change them, or `()` for the unrestricted metrics only. `_suppN` applies to the means over classes (`mP`, `mR`, `mF1`, `mIoU`); `A_supp10` raises rather than being silently ignored.

Three things worth knowing:

- **Support is the confusion matrix's row sums — ground truth only, independent of the predictions.** The restricted class set is therefore identical for every model evaluated on a split, which is what makes `_suppN` values comparable across models. It *does* differ between splits, so do not compare `amF1_supp10` on validation against `amF1_supp10` on test.
- **`amF1` vs `amF1_supp1` isolates the absent-class penalty.** `IRAP_IGNORE_MISSING_CLASSES` masks with `actual + fp > 0`, so a class with no ground-truth example is re-admitted with F₁ = 0 as soon as the model predicts it once. `_supp1` uses ground-truth support only, so the difference between the two is exactly what those false positives cost. This matters because `DynamicBalancedRecallWeights` (below) actively pushes the model toward predicting rare classes.
- **An attribute with no qualifying class is dropped, not counted as zero.** It contributes NaN per attribute, and the average skips it; `nc_suppN = 0` marks it. If no attribute qualifies, `amF1_suppN` is NaN.

Always read `amF1_suppN` next to `nc_suppN`: a higher restricted mean over fewer classes is not by itself an improvement.

The `_suppN` names are understood by every `ClassificationMetrics` and `ProbabilisticClassificationMetrics`, not only by the multi-attribute wrapper, so `ClassificationMetrics(class_count, metrics=("mIoU", "mIoU_supp100", "nc_supp100"))` works for plain semantic segmentation too. `get_irap_attribute_metrics` (sequential enhancement) does not request them.

**What `_suppN` is and is not.** It is a variance-reduction device, not an imbalance metric: it removes exactly the rare classes that imbalance work cares about, and because it thresholds on evaluation-split support the class set is not the one any other paper reports. Read it as a diagnostic beside `amF1`, never instead of it. The standard imbalance-aware summaries are `amF1` (macro F₁) and `amR` (macro recall = balanced accuracy), both already reported, plus the chance-corrected and probabilistic metrics below. The principled replacement, if `_suppN` is ever retired, is the long-tailed-recognition convention of few/medium/many-shot buckets defined by *training-split* frequency, which keeps the class set fixed across splits; the principled remedy for low support itself is a confidence interval, not exclusion.

### Probability and chance-corrected metrics (NLL, Brier, MCC)

Confusion-matrix metrics see only the arg-max. `get_irap_metrics` therefore also reports, per attribute and averaged over attributes:

| Name | Meaning | Range |
|---|---|---|
| `aNLL` / `NLL` | negative log-likelihood `-log p[target]`, mean over examples; the value the training loss optimizes, dominated by the tail | [0, ∞) |
| `aBrier` / `Brier` | multi-class Brier score `Σ_k (p_k - 1[k = target])²` (Brier 1950; the sum form, not sklearn's binary one) | [0, 2] |
| `aMCC` / `MCC` | multi-class Matthews correlation coefficient (Gorodkin's R_k): one chance-corrected scalar per attribute, robust to skew | [-1, 1] |

Class means of NLL (`amNLL`, `mNLL`) are left out, as in the iRAP protocol of irap_evaluation: they reward probabilities fitted to equally frequent classes, which penalizes a model whose probabilities are right for the evaluation set. Cohen's kappa is available by name (`akappa`, `kappa`) but not in the default set. `MCC` is **NaN, not 0**, when every ground-truth or every predicted label is one class (`kappa` when both are): sklearn's 0 there is indistinguishable from chance level. A NaN attribute is dropped from the attribute average, which is NaN only if no attribute has a defined value; the same rule makes `get_irap_metrics` report NaN rather than `0.0` when no attribute contributed.

`NLL`/`Brier` need predicted distributions, and what an eval step puts in `out` differs, so `get_irap_metrics` takes `output_kind`:

| `output_kind` | Produced by | Effect |
|---|---|---|
| `'logits'` (default) | `SupervisedStep` and every trainer built on it | log-softmax is applied |
| `'probs'` | `MultiScaleSupervisedStep` (`irap_local_rec_trainer_multiscale`) | the log is taken directly |
| `'hard'` | VLM text parsing (`vlm_inference`, `agent_classify`, VLM fine-tuning evaluation), `baseline_random` | `NLL`/`Brier`/`MRP90` are left out, and requesting them raises an error |

Metrics come from `--metrics`, not from the trainer, so a mismatch cannot be detected: `'logits'` on probabilities is silently wrong, and `'logits'` on one-hot outputs gives finite nonsense. Zero probability on the true class is reported as an infinite `NLL` rather than clamped away. `NLL` cannot be a `--main_metrics` choice yet because the checkpoint manager maximizes.

### Manual review proportion (MRP90)

For probabilistic outputs, `get_irap_metrics` also reports the manual review proportion: `MRP90` per attribute and `aMRP90` averaged over attributes. It is the smallest proportion of the labeled segments that has to be reviewed, the least confident predictions first, for the mF1 of the attribute to reach 0.9. A reviewed segment counts as predicted correctly. The confidence of a prediction is its highest predicted probability. `MRP90` is 0 if mF1 already reaches 0.9, and lower is better.

The values are computed by [`irap_evaluation`](https://github.com/Ivan1248/irap-tools/blob/main/packages/irap_evaluation/docs/evaluation.md#manual-review-proportion), so they are those that `irap-eval` reports for a prediction file of the same outputs. The other metrics are sums over batches. `ManualReviewMetrics` instead keeps the targets and predicted distributions of all examples until the metrics are computed, because the simulated review needs the order of all confidences.

Like `NLL`, `MRP90` needs `output_kind` `'logits'` or `'probs'` and cannot be a `--main_metrics` choice yet.

### Dynamic balanced recall weights

`DynamicBalancedRecallWeights` is a trainer extension that recomputes per-attribute class weights after each validation epoch. The weighting formula balances inverse class frequency with observed recall:

```
w = inv_freq * (1 - recall) + sqrt(inv_freq) * recall
```

This is configured automatically in the standard trainers. It requires a metric exposing `get_confusion_matrices()` (`MultiAttributeClassificationMetrics`) among the split's metrics; the per-class recalls are read from those matrices.

Which data each term comes from:

- **`inv_freq`** — class occurrence counts pooled over **every** `train*` split, so joint training gets the priors of the union rather than of whichever split comes first. The ignore label is excluded, not counted as a class. Attributes with no labelled training example (iRAP-Vietnam's eight BH-only ones) are left unweighted rather than given meaningless weights. The splits used are logged at startup.
- **`recall`** — the previous epoch's per-class validation recall, read from the metric belonging to the split that was just evaluated. By default only the **first** `val*` split drives the update; pass `recall_split_names=["val_vn", "val_bh"]` to pool several splits' confusion matrices instead.

Because the priors must describe the data the loss actually sees, a training split whose `info` does not match it is rejected — see the note under [Joint BH + Vietnam training](#joint-bh--vietnam-training).

## Semi-supervised learning with pseudo-labels

This extension supports FixMatch-style pseudo-label self-training for leveraging unlabeled data. A frozen pre-trained teacher generates hard argmax pseudo-labels, selected by confidence (see [Pseudo-label selection](#pseudo-label-selection)), with temperature scaling.

### Source of the unlabeled set

`make_semisup_data` chooses the unlabeled pool in this order (default `prefer_real_unlabeled=True`):

1. **Real `unlabeled_train` split** from `splits.json` when present (e.g. iRAP-Vietnam after running the prep pipeline). The full labeled `train` split is kept; `labeled_ratio` is ignored.
2. **Synthetic split** of the labeled `train` set by `labeled_ratio` / `labeled_size` – the historical iRAP-BH behaviour, still used when no `unlabeled_train` key exists.

Pass `prefer_real_unlabeled=False` to force the synthetic path even on metadata that has a real unlabeled split.

The synthetic split builds `train` and `train_u` with `IRAPDataset.restrict_to_segments`, so the `info` of each describes its own examples. The semi-supervised and pseudo-label trainers take the class priors of `DynamicBalancedRecallWeights` from `train` only, so the hidden labels of `train_u` do not enter them.

### On-the-fly pseudo-labeling (teacher runs each batch)

```bash
IRAP_HOME=/path/to/IRAP_HOME python scripts/run.py train \
  "irap_gaim.make_semisup_data(irap_gaim.make_bh_data(use_ncontext_filter=False), labeled_ratio=0.1)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.irap_pseudo_label_trainer,train_step=irap_gaim.MultiAttributePseudoLabelStep(pre_trained_teacher='/path/to/checkpoint.pth',conf_thresh=0.8,temperature=1.0)" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "irap_gaim.get_irap_metrics(data.train)" \
  -e 1
```

### Offline pseudo-label generation (one-time preprocessing)

Train a teacher on the labeled part, generate pseudo-labels for the unlabeled part, then train on the combined labeled + pseudo-labeled data. `scripts/run_pseudolabel_pipeline.py --mode offline` runs these three steps.

The teacher's data is `make_labeled_subset_data`, whose `train` is the labeled part and whose `unlabeled` is the `train_u` of `make_pseudo_labeled_data` with the same arguments. `run.py train` trains on every `train*` split, so with `make_semisup_data` the teacher would also learn the labels of `train_u`.

```bash
# Teacher
python scripts/run.py train \
  "irap_gaim.make_labeled_subset_data(irap_gaim.make_bh_data(use_ncontext_filter=False), labeled_ratio=0.1)" "id" \
  "irap_gaim.ImageSequenceClassifier,..." \
  "irap_gaim.irap_local_rec_trainer" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "irap_gaim.get_irap_metrics(data.train)" -e 1

# Pseudo-labels of the teacher's `unlabeled` split, with the teacher's arguments
python scripts/run.py test \
  "irap_gaim.make_labeled_subset_data(irap_gaim.make_bh_data(use_ncontext_filter=False), labeled_ratio=0.1)" "id" \
  "irap_gaim.ImageSequenceClassifier,..." \
  "irap_gaim.irap_local_rec_trainer" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" -e 1 -r best \
  -m "irap_gaim.tools.generate_pseudo_labels:run_pipeline(e, output='pseudo_labels_balanced.npz', kept_fraction=0.2)"

# Train on labeled + offline pseudo-labels
python scripts/run.py train \
  "irap_gaim.make_pseudo_labeled_data(irap_gaim.make_bh_data(use_ncontext_filter=False), labeled_ratio=0.1, pseudo_labels_path='pseudo_labels_balanced.npz')" "id" \
  "irap_gaim.ImageSequenceClassifier,..." \
  "irap_gaim.irap_pseudo_label_offline_trainer" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "irap_gaim.get_irap_metrics(data.train)" -e 1
```

### Pseudo-label selection

| Strategy | Argument | Where | Description |
|----------|----------|-------|-------------|
| Fixed threshold | `conf_thresh=0.8` | on the fly and offline | Keeps the predictions whose maximum probability exceeds the threshold, for all attributes. Keeps mostly the classes the teacher is most confident about, usually the frequent ones. |
| Class-balanced | `kept_fraction=0.2` | offline | Keeps the most confident 20 % of the predictions of each attribute and predicted class (rounded up), as in class-balanced self-training (CBST, Zou et al., ECCV 2018). For class imbalance. |

`scripts/run_pseudolabel_pipeline.py` takes `--conf-thresh` (default 0.8) or `--kept-fraction` (with `--mode offline`). `make_pseudo_labeled_data` checks that the segment IDs stored with the pseudo-labels are those of its `train_u`, in the same order, so a file generated on another split (another `labeled_ratio`, `seed` or `use_all_as_unlabeled`) is rejected.

Class-balanced selection ranks the predictions of the whole unlabeled set, which the offline generator sees at once. The teacher is frozen and sees clean inputs, so on-the-fly pseudo-labels would be the same as offline ones. A moving-average threshold, as in MC-PanDA++, is only needed with a teacher that changes during training.

### Temperature scaling

| `temperature` | Effect |
|---------------|--------|
| `1.0` | Standard softmax (no scaling) |
| `< 1.0` (e.g. `0.8`) | Sharpened confidence – more selective, fewer pseudo-labels |
| `> 1.0` (e.g. `1.2`) | Softened confidence – less selective, more pseudo-labels |

## Joint BH + Vietnam training

Because both releases load the 43 canonical attributes in the same order (the default `attributes` of `make_bh_data` and `make_vietnam_data`, irap_data 0.9.0), their per-attribute class indexing and `class_counts` are identical, also with the FPZ build of iRAP-BH, whose `attribute_metadata.json` lists only these 43 (the original build and iRAP-Vietnam list 52), and each emits one target per canonical attribute, with unlabeled attributes set to `-1`. So the two datasets are directly concatenable onto one model with a head per attribute: the loss uses whichever attributes each example labels (BH examples label every attribute; of the canonical ones, Vietnam examples label the 35 shared attributes). No changes to the model or loss are needed — only how the data string composes the splits.

The data string is evaluated as Python (a mapping-returning expression, or multiple statements assigning `data`). Bind each release once and reuse its splits. `Dataset.join(other, info=...)` concatenates and lets you choose which `info` the joined split carries. **Prefer Vietnam's `info`** for the joined training split: the 35 shared attributes are what matter in these combined-dataset experiments. The model has a head per schema attribute either way, since `class_counts` is the full schema in both infos.

**Joining is incompatible with `DynamicBalancedRecallWeights`.** The joined split keeps only one release's `info`, so `info.segment_ids` describes one part of the data while the loss runs on both; class priors read from it would cover the wrong half. The extension detects this (`len(info.segment_ids) != len(dataset)`) and raises rather than training on silently wrong weights, so the concatenated recipe below wraps its trainer in `without_dynamic_weights`. The balanced-loader recipe passes the splits separately and needs no such workaround — the extension pools their counts.

Evaluation metrics are chosen **per split** (see [Per-split evaluation metrics](#per-split-evaluation-metrics)): pass a `dict(split_name=..., ...)` to `--metrics` to score `val_vn` on the 35 shared attributes (NaN-free) and `val_bh` on all 43. The first `val*` split in the `data` dict drives checkpoint selection, so list the Vietnam split first.

### Supervised, concatenated (proportions ∝ split sizes)

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "b = irap_gaim.make_bh_data(use_ncontext_filter=False); v = irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-11-26'); data = dict(train=b.train.join(v.train, info=v.train.info), val_vn=v.val, val_bh=b.val)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.without_dynamic_weights(irap_gaim.irap_local_rec_trainer)" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "dict(val_vn=irap_gaim.get_irap_metrics(data.val_vn), val_bh=irap_gaim.get_irap_metrics(data.val_bh))"
```

### Supervised, constant per-batch proportions

Keep the two datasets as separate `train*` splits and use `combined_train_loader_f`, which draws a fixed count from each per batch (`batch_size=[bh, vietnam]`, matched to the split order in the dict). An epoch covers the larger dataset once while the smaller repeats in full shuffled passes, so no example is revisited before the rest of its dataset's pass.

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "b = irap_gaim.make_bh_data(use_ncontext_filter=False); v = irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-11-26'); data = dict(train_bh=b.train, train_vn=v.train, val_vn=v.val, val_bh=b.val)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train_vn.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train_vn.info.pixel_stats)" \
  "irap_gaim.irap_local_rec_trainer,data_loader_f=irap_gaim.combined_train_loader_f,batch_size=[8,4]" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "dict(val_vn=irap_gaim.get_irap_metrics(data.val_vn), val_bh=irap_gaim.get_irap_metrics(data.val_bh))"
```

### Semi-supervised (other release as the unlabeled pool)

Put the second release under `train_u` and use a semi-supervised trainer (`irap_semisup_trainer`, `irap_pseudo_label_trainer`, ...); the consistency / pseudo-label step consumes `train_u` without its labels. These trainers take the class priors of `DynamicBalancedRecallWeights` from `train` only (`labeled_dynamic_weights_f`), so the labels of `train_u` do not enter them either.

TODO: all available labels should be used, and additional unlabeled Vietnam splits should be used for the unlabeled data pool. The below command only uses the labeled Vietnam split as the unlabeled pool, which is not good.

```bash
IRAP_HOME=~/data/datasets/ python scripts/run.py train \
  "b = irap_gaim.make_bh_data(use_ncontext_filter=False); v = irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-11-26'); data = dict(train=b.train, train_u=v.train, val_vn=v.val, val_bh=b.val)" \
  "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.irap_semisup_trainer" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "dict(val_vn=irap_gaim.get_irap_metrics(data.val_vn), val_bh=irap_gaim.get_irap_metrics(data.val_bh))"
```

### Per-split evaluation metrics

`get_irap_metrics(dataset)` scores exactly the attributes that have at least one labeled example in `dataset` — it computes `filter_labeled_attrs(get_attrs_to_include(), dataset.info.attr_to_num_labeled)`. Because both releases share the schema, `class_counts` and the attribute→index map are identical; the **only** thing the argument changes is this attribute set:

- A **Vietnam** split (`data.val_vn`) → the **35** shared attributes. All 35 are labeled in both releases, so the split is NaN-free and its aggregate `amF1`/`amP`/`amR` (used for checkpoint selection) stays finite.
- A **BH** split (`data.val_bh`) → all **43** canonical attributes. On a *Vietnam* split this would reintroduce NaN (the 8 BH-only attributes have no labeled Vietnam example), but on `val_bh` itself every attribute is labeled, so all 43 are valid.

To score each split with the attribute set that suits it, pass `--metrics` a **mapping** from split name to metrics instead of a single list:

```bash
--metrics "dict(val_vn=irap_gaim.get_irap_metrics(data.val_vn), val_bh=irap_gaim.get_irap_metrics(data.val_bh))"
```

Each listed split is evaluated with its own metrics (`val_vn`: 35 attributes, `val_bh`: 43). A split not named in the mapping — and the training-progress display — falls back to the **first** entry's metrics (here `val_vn`), so list the split whose metrics should also apply to training first. The single-list form (`--metrics "irap_gaim.get_irap_metrics(data.val_vn)"`) still works and applies the same metrics to every split.

**Checkpoint selection** uses the first `val*` split in the `data` dict (its `amF1`, see `vidlu.experiments.experiment.get_checkpoint_val_data_key`). List the Vietnam split first (`data = dict(..., val_vn=v.val, val_bh=b.val)`) to checkpoint on Vietnam.

## Multi-scale inference

`MultiScaleSequenceInference` wraps an `ImageSequenceClassifier` and applies it at multiple scales (default: 1.0, 0.75, 1/0.75), averaging probabilities across scales for each attribute.

```python
from vidlu_irap_gaim import MultiScaleSequenceInference

ms_model = MultiScaleSequenceInference(base_model, scales=(1.0, 0.75, 1/0.75))
probs = ms_model(x)  # x: (B, S, C, H, W) -> tuple of (B, K_i) probability tensors
```

For multi-scale training and evaluation, use the `irap_local_rec_trainer_multiscale` trainer. Its `train_step` is a `MultiScaleSupervisedStep` and its `eval_step` is `None`, so the trainer derives the evaluation step from the training one by copying it with `eval=True` (`Trainer._get_eval_step`); the two therefore average over the same scales by construction. `eval` selects the role exactly as in `SupervisedStep`: evaluation runs without gradients and takes no optimization step.

The step puts the scale-averaged *probabilities* in `out`, so pass `--metrics "irap_gaim.get_irap_metrics(data.train, output_kind='probs')"`; with the default `'logits'` the `NLL`/`Brier` values would be silently wrong (see [Probability and chance-corrected metrics](#probability-and-chance-corrected-metrics-nll-brier-mnll-mcc)).

Training this way backpropagates through one forward pass per scale, so a step costs about `len(scales)` times a single-scale one in time and activation memory. The config keeps `batch_size=12`; lower it if the run does not fit.

## VLM integration (zero-shot & fine-tuning)

The `vlm/` subpackage integrates vision-language models (such as Qwen3-VL) for zero-shot and fine-tuned road attribute classification.

### Zero-shot inference

Each model family has a predictor per backend: HuggingFace Transformers for single-GPU, small-scale runs, and vLLM for batched inference with prefix caching.

| Model family | HuggingFace | vLLM |
|-----------|---------|----------|
| Qwen3-VL | `Qwen3VLPredictor` | `Qwen3VLvLLMPredictor` |
| Qwen3.6-VL | — | `Qwen36VLvLLMPredictor` |
| Gemma 4 | `Gemma4VLPredictor` | `Gemma4VLvLLMPredictor` |

```python
from vidlu_irap_gaim.vlm import Qwen3VLPredictor

predictor = Qwen3VLPredictor(model_id="Qwen/Qwen3-VL-8B-Instruct", device="cuda")
result = predictor.predict(image, attribute_names, attr_to_value_to_class_idx)
# result.predictions: dict[str, AttributePrediction]
# result.sessions:    list[VLMSessionResult] — one per (image, prompt) exchange
```

### Attributes per session

A *session* is one independent (image, prompt) -> response exchange. `attrs_per_session` decides how the attributes are divided among them, and is the one knob that separates the two evaluation regimes:

| `attrs_per_session` | Prompt | Sessions per image |
|---|---|---|
| `None` (default) | lists every attribute; the model classifies all of them at once | 1 |
| `1` | asks about one attribute | one per attribute |
| `n` | asks about `n` attributes | `ceil(A / n)` |

Fine-tuning always trains with all labeled attributes in one prompt, so it corresponds to `None`. `VLMIRAPDataset` leaves the attributes that are unlabeled in a segment out of its prompt, because a model trained on responses that don't answer the whole prompt learns to leave attributes out. Evaluation asks for every attribute, labeled or not. Evaluating with `1` deliberately puts a fine-tuned model off its training distribution — that is the effect being measured, and `tools/compare_session_modes.py` reports the format-error rates that separate it from a genuine change in classification skill.

Two things adapt to the session size rather than being fixed:

- **The response instructions.** At one attribute a scheme returns its `SINGLE_ATTRIBUTE_RESPONSE_INSTRUCTIONS`: the same `N: VALUE` syntax and the same parser, but the wording stops describing a list and drops the example citing attribute numbers the prompt does not contain.
- **The response-token budget.** `max_response_tokens=None` derives it per session from `ResponseScheme.compute_max_response_tokens`, so it scales with how many attributes the session asks about. `response_token_margin` (default 32) is added on top: the bound exists to catch gross non-compliance, and a budget that *binds* in one arm of a comparison manufactures a difference between the arms. Always check the reported `truncation_rate` is ~0 before comparing.

**Batching.** Generation batches along the axis that holds the prompt fixed and varies the image. The chat layout is text-then-image, so a fixed prompt is a shared prefix (which vLLM's prefix caching reuses), every row of the batch comes out the same length so no padding is needed, and no image is encoded twice. Batching over *attributes* instead would re-encode one image once per attribute and produce ragged rows. `batch_size` defaults to being sized from `batch_tokens` (16384), because prefill saturates at a roughly constant token count — a fixed image count would saturate the one-attribute arm and starve the all-attribute one, or vice versa.

Batching is verified in `tests/test_vlm_batched_generation.py`. Two of those tests need real weights and are opt-in:

```bash
VLM_TEST_MODEL_ID=Qwen/Qwen3-VL-8B-Instruct python -m pytest \
  vidlu_irap_gaim/tests/test_vlm_batched_generation.py -v
```

They check that a *padded* batch gives each row the same next-token logits as running that row alone (Qwen3-VL derives M-RoPE position ids from the attention mask, so wrong padding degrades rows silently rather than raising), and that batched and single-row generation parse to the same class index on a constrained prompt. Note what is deliberately *not* asserted: byte-identical free-form text. Batched matmuls reduce in a different order, so logits differ in their last bits and an open-ended continuation can diverge at a near-tied token — that is floating-point noise, not a defect, and the quantity the metrics actually consume is the parsed class.

### Prompt configuration

`PromptBuilder` supports multiple detail levels for prompt construction:

| Detail level | Content |
|-------------|---------|
| `attr_desc_vals` | Attribute description + valid values + default (most verbose, default) |
| `attr_vals` | Attribute name + valid values + default |
| `attr` | Attribute names only |
| `none` | Empty preamble |

Prompts can be configured via `attribute_prompts.yaml` without code changes.

### Response schemes

Response parsing supports multiple formats via `ResponseScheme` subclasses:

- `StandardResponseScheme` – plain text attribute-value pairs
- `JsonResponseScheme` – structured JSON output
- `IndexedResponseScheme` – numbered attribute-value pairs
- `SparseStandardResponseScheme` / `SparseIndexedResponseScheme` – only non-default values

### Fine-tuning with LoRA

`Qwen3VLClassifier` wraps Qwen3-VL with LoRA adapters for Vidlu training integration:

```bash
python scripts/run.py train "irap_gaim.make_vlm_data('iRAP-BH', detail_level='attr_desc_vals', response_scheme='standard')" "id" "irap_gaim.Qwen3VLClassifier,model_id='Qwen/Qwen3-VL-8B-Instruct',lora_r=64" "irap_gaim.vlm_finetune_trainer"
```

Key design: adapter-only state dict (~100MB vs ~16GB full model), eager loading for optimizer compatibility, 4-bit quantization support.

The VLM classifiers ignore the input adapter: images go to the model's own processor, which normalizes them. Pass `id`; any other adapter gives a warning. The adapter string is part of the experiment path, so the `test` commands of a run must repeat the one it was trained with.

`Qwen35Classifier` fine-tunes `Qwen/Qwen3.5-9B`. Qwen3.5 shares Qwen3-VL's processor (`AutoProcessor` resolves both to `Qwen3VLProcessor`), so it subclasses `Qwen3VLClassifier` and inherits its tokenization and generation path; it only overrides the load class (`AutoModelForMultimodalLM`), the attention preference (SDPA — `head_dim=256` trips many flash-attn builds at forward), the LoRA targets, and thinking mode.

```bash
python scripts/run.py train "irap_gaim.make_vlm_data('iRAP-BH')" "id" "irap_gaim.Qwen35Classifier,lora_r=64" "irap_gaim.qwen35_vlm_finetune_trainer" --metrics "irap_gaim.get_irap_metrics(data.train, output_kind='hard')"
```

Two things are specific to this architecture:

- **Thinking mode is on by default** in the checkpoint's chat template. The class sets `_DEFAULT_ENABLE_THINKING = False`; without it the generation prompt ends on an open `<think>` block and the model emits a stray `</think>` ahead of the response, which makes response parsing fail silently (the eval step swallows parse errors into empty predictions, so metrics collapse to ~0 with only a warning).
- **LoRA targets cover three module families.** Only 8 of the 32 text layers are Gated-Attention (`q/k/v/o_proj`); the other 24 are Gated-DeltaNet (`linear_attn.in_proj_{qkv,z,b,a}`, `out_proj` — note PEFT's suffix matching means `o_proj` does *not* match `out_proj`), and every layer has a dense `mlp` FFN. The checkpoint is dense, not MoE, so 4-bit QLoRA works normally.

Requires transformers ≥ 5.x. `causal-conv1d` and `flash-linear-attention` are optional; without them the Gated-DeltaNet layers fall back to a correct but slower pure-torch path.

### Fine-tuning on several GPUs

Data-parallel training starts one process per GPU with `torchrun` and needs `--distributed`, e.g. Qwen3.8-27B (the Qwen3.5 architecture) on 2 GPUs:

```bash
torchrun --standalone --nproc_per_node 2 scripts/run.py train "irap_gaim.make_vlm_data('iRAP-Vietnam-2026-11-26')" "id" "irap_gaim.Qwen35Classifier,model_id='Qwen/Qwen3.8-27B'" "irap_gaim.qwen35_vlm_finetune_trainer" --metrics "irap_gaim.get_irap_metrics(data.train, output_kind='hard')" --distributed
```

- **Batch size:** the trainer's `batch_size` is that of all processes together and must be a multiple of their number. Each process accumulates the gradients of `gradient_accumulation_steps` batches, and the gradients are averaged over the processes once, before the optimizer step. So the effective batch is `batch_size × gradient_accumulation_steps` whatever the number of GPUs. Qwen3.8-27B fits only 1 example per GPU, so 4 GPUs need `"irap_gaim.qwen35_vlm_finetune_trainer,batch_size=4"`.
- **Model copies:** every process loads the base model on its GPU. Only the LoRA weights are broadcast from the first process and averaged.
- **Evaluation:** every process evaluates the whole split, so the metrics are those of the whole split, as on one GPU, and evaluation takes as long as on one GPU.
- **Checkpoints:** only the first process writes them, and they are the same as those of training on one GPU, so either kind loads into the other.
- **Communication:** the processes communicate through NCCL. `VIDLU_DIST_INIT` selects another backend.

### Custom prompts on a fine-tuned checkpoint

Training saves adapter-only checkpoints under the experiment directory. Both are printed by `run.py`, given the same four positional argument strings the training command used (`--metrics`, `-r` and the like do not affect the path):

```bash
python scripts/run.py get_checkpoint_path <data> <input_adapter> <model> <trainer> [--which best|last]
python scripts/run.py get_path <data> <input_adapter> <model> <trainer>   # the experiment directory
```

`get_checkpoint_path` prints one checkpoint directory (by default the best-performing one), which is what the loader and the tools below take. Other initialization output precedes it, so pipe through `tail -1` when capturing it:

```bash
CKPT=$(python scripts/run.py get_checkpoint_path <data> <input_adapter> <model> <trainer> | tail -1)
```

`load_finetuned_classifier` reconstructs the classifier from a checkpoint alone – the base model, the LoRA configuration and the classifier class are stored in it, so the arguments of the training command do not have to be repeated, and no dataset, trainer or metrics are built:

```python
from vidlu_irap_gaim import load_finetuned_classifier

model = load_finetuned_classifier(experiment_dir, which="best")  # or which="last"
response, thinking, is_truncated = model.generate_for_eval(image=pil_image, prompt="...")
```

The same thing from the command line, either once or as a prompt loop that keeps the model loaded (loading a 4-bit Qwen3-VL takes minutes, so the loop is worth it for exploration):

```bash
python -m vidlu_irap_gaim.tools.vlm_prompt --checkpoint <experiment-dir>     --image frame.jpg --prompt "Describe the roadside hazards."
python -m vidlu_irap_gaim.tools.vlm_prompt --checkpoint <experiment-dir> --image frame.jpg
```

And in the browser (Streamlit ≥ 1.43):

```bash
streamlit run vidlu_irap_gaim/tools/vlm_chat_app.py -- --checkpoint <checkpoint-dir>
```

The page is served on port 8501. [`scripts/podman.sh`](../scripts/podman.sh) runs the container with `--network=host`, so the page is reachable at `localhost:8501` on the host directly; with plain docker/podman, pass `-p 8501:8501` (or `--network=host`):

```bash
bash scripts/podman.sh streamlit run vidlu_irap_gaim/tools/vlm_chat_app.py -- --checkpoint <checkpoint-dir>
```

From another machine, add `ssh -L 8501:localhost:8501 <host>`.

The same tools run the **pretrained model without the fine-tuning**, for comparison. No adapter is attached at all, and the prompting, image preprocessing and generation are identical, so the runs differ only in the fine-tuning:

```python
from vidlu_irap_gaim import load_base_classifier

model = load_base_classifier()  # or load_base_classifier("Qwen/Qwen3-VL-8B-Instruct")
```

```bash
python -m vidlu_irap_gaim.tools.vlm_prompt --base-model --image frame.jpg --prompt "..."
streamlit run vidlu_irap_gaim/tools/vlm_chat_app.py -- --base-model
```

The base weights are 4-bit quantized by default, as they were during QLoRA training; `--no-load-in-4bit` loads them unquantized. In the browser, the sidebar switches between the two sources without restarting.

Responses are capped at 512 tokens by default, and a cut-off response is reported as such. To let one run to its natural end, tick "No response-token limit" in the sidebar, pass `--no-response-limit` to the command-line tool, or type `:tokens none` in its prompt loop; the response is then bounded only by the model's context window.

Checkpoints written before the classifier class was recorded in the checkpoint are identified by their base model instead, which covers every run that left `model_id` to the class. Only a run that predates the recording *and* overrode `model_id` needs `--classifier-class` (`classifier_class=` in Python).

Two caveats apply to all three:

- **Every question gets its own request.** `generate_for_eval` builds a single-turn conversation (one image, one question), so the transcript in the chat page is history for the reader, not context for the model.
- **The responses are free-form text.** They are not parsed into attribute predictions; for that, use `tools/vlm_inference.py`, which runs the response scheme's parser over dataset splits. A fine-tuned model is also not a general-purpose assistant – it saw one fixed prompt during training, so responses to unrelated prompts drift towards the trained response format.

### VLM tools

- **`tools/vlm_inference.py`** – the evaluation pipeline: sessions, batched generation, parsing, metrics, and per-(segment, attribute) records
- **`tools/compare_session_modes.py`** – compare runs that differ in `attrs_per_session`
- **`tools/vlm_benchmark.py`** – benchmarking script (prefix caching, throughput)
- **`tools/vlm_prompt.py`** – custom prompts on a fine-tuned checkpoint (single-shot or interactive)
- **`tools/vlm_chat_app.py`** – the same in the browser (Streamlit)

#### Comparing session granularities

Four runs: the pretrained model and the fine-tuned one, each evaluated with all attributes in one session and with one session per attribute. Everything else is held constant — same datasets, same prompt YAML, same `detail_level`, same response scheme, greedy decoding, same metrics — and both are the experiment's model, `run_zero_shot_eval` with its LoRA adapter bypassed (`without_adapter`), so they share a backend, quantization and generation path and differ only in the adapter. The base model is loaded once, which matters for the larger VLMs: two 4-bit copies of Qwen3.8-27B do not leave room for generation on a 48 GiB GPU. `-r best` finds the checkpoint only if `DATA`, `MODEL` and `TRAINER` are the strings the model was trained with, since they determine the experiment directory.

```bash
DATA="irap_gaim.make_vlm_data('iRAP-BH', detail_level='attr_desc_vals', response_scheme='standard')"
MODEL="irap_gaim.Qwen3VLClassifier,lora_r=64"
TRAINER="irap_gaim.vlm_finetune_trainer,batch_size=2,eval_batch_size=4"
PRED=vidlu_irap_gaim.vlm.finetuning.predictor

# Pretrained (no -r: the adapter is bypassed, so there is no checkpoint to load)
python scripts/run.py test "$DATA" id "$MODEL" "$TRAINER" \
  -m "$PRED:run_zero_shot_eval(e,attrs_per_session=None,output_subdir='sess/zs_all')"
python scripts/run.py test "$DATA" id "$MODEL" "$TRAINER" \
  -m "$PRED:run_zero_shot_eval(e,attrs_per_session=1,output_subdir='sess/zs_per')"

# Fine-tuned (-r best loads the checkpoint)
python scripts/run.py test "$DATA" id "$MODEL" "$TRAINER" -r best \
  -m "$PRED:run_full_eval(e,attrs_per_session=None,output_subdir='sess/ft_all',other_training_datasets=None)"
python scripts/run.py test "$DATA" id "$MODEL" "$TRAINER" -r best \
  -m "$PRED:run_full_eval(e,attrs_per_session=1,output_subdir='sess/ft_per',other_training_datasets=None)"
```

`run_full_eval` requires `other_training_datasets`. None here, since the training data of the base VLM is not published.

```sh
python -m vidlu_irap_gaim.tools.compare_session_modes \
  zs_all=<exp>/sess/zs_all/test/records.jsonl zs_per=<exp>/sess/zs_per/test/records.jsonl \
  ft_all=<exp>/sess/ft_all/test/records.jsonl ft_per=<exp>/sess/ft_per/test/records.jsonl \
  --baseline zs_all --output report.md
```

Each run writes `records.jsonl` (one row per segment and attribute: target, prediction, validity, the response, the reasoning that preceded it when thinking is on (`thinking`, None otherwise), the response's line count and token count, truncation) alongside `predictions.json` and `summary.json`. The comparison is paired over segments — a bootstrap CI on ΔamF1 resampling segments, and per-attribute McNemar tests with Benjamini-Hochberg correction — plus the diagnostics that say *why* a number moved: invalid rate, truncation rate, multi-line-response rate (a model asked about one attribute that emits several lines is using the other format), and the slope of correctness on the attribute's position in a multi-attribute prompt.

Every evaluation reports two scorings of an unusable response, as `metrics` and `metrics_excluding_invalid` in `summary.json`: `class0` (matching the training-time eval, but generous, since class 0 is often the majority value) and `ignore` (excluded, measuring skill conditional on a format-compliant response). Neither subsumes the other, so there is nothing to choose between -- both are always computed, and both are to be read together with the invalid rate. The agent evaluator (`agent_classify evaluate`) reports the same pair, so its runs and VLM runs compare directly.

## Inference & visualization

### Evaluation on standard splits

```bash
IRAP_HOME=/path/to/IRAP_HOME python scripts/run.py test \
  "irap_gaim.make_bh_data(use_ncontext_filter=False)" "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.irap_local_rec_trainer" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  --metrics "irap_gaim.get_irap_metrics(data.train)" \
  -r best \
  -m "irap_gaim.tools.inference"
```

Writes `predictions.json` and a PNG image per sample to `output_dir`, by default `inference_output_best` in the experiment directory with `-r best`, and `inference_output` with `-r`.

### Test results on W&B

Training evaluates only the `val*` splits. With `--tracker wandb`, `run.py test` logs its evaluations to the W&B run of the training, whose ID is in `wandb_run_id.txt` in the experiment directory. Give the arguments of the training (also `--params`, `-e` and `-s`), so that the experiment directory is the same, and `-r best` or `-r`:

```bash
WANDB_PROJECT=irap-bih python scripts/run.py test <training arguments> -s 0 -r best --tracker wandb
```

- **Keys.** The evaluation of a split is logged as `<split>_best/<metric>` with `-r best`, `<split>_last/<metric>` with `-r`, and `<split>_init/<metric>` without a checkpoint (`vidlu.experiments.tracking.get_checkpoint_evaluation_split_name`), e.g. `test_best/amF1`, so that it does not mix with the per-epoch `val/...` history. Without `-m`, `test` also evaluates the `train` split, as `train_best/...`. Something logged without a split name is an error.
- **Run.** The name and the configuration of the run are not changed. The metrics are logged at the next step of the run, and the summary has their values. It is an error if the experiment has no `wandb_run_id.txt` or if the run is not in the project of `WANDB_PROJECT` (and `WANDB_ENTITY`). An evaluation that fails marks the run as failed, until an evaluation succeeds.
- **One at a time.** Do not run two evaluations of one training run at once, e.g. of `-r best` and `-r`, since both processes would continue the same W&B run.

Results that are already computed are copied into the summary of the run, without logging a step, by `tools/wandb_results.py`:

```bash
python -m vidlu_irap_gaim.tools.wandb_results <experiment directory> --base_results base.json --dry_run
```

- `--base_results`: the evaluations of the base model, as JSON `{"best": {"test": {"amF1": 0.61, ...}, "val": {...}}, "last": {...}}`, under the keys above.
- `--seq_enh_summaries`: summary files of `train_seq_enh` (default: all in `<experiment directory>/seq_enh_*/`). The averages of each are written under `seq_enh/<configuration ID>/<split>/<metric>`, those with the last checkpoints of the LSTMs under `seq_enh/<configuration ID>_last/<split>/<metric>`, and those of the base model on the same segments under `seq_enh/<configuration ID>/base_on_seq_enh_segments/<split>/<metric>`. The keys do not name the base checkpoint, so summaries of one configuration on two base checkpoints are an error.
- `--dry_run` prints the run and the items and checks that the run exists and has ended, without writing. Only a run that has ended is updated, since the process of a running run replaces the summary. `run.py get_path <training arguments>` prints the experiment directory.

### Saving predictions for offline evaluation

`save_predictions=True` also writes the full predicted distributions as an [`irap_evaluation`](https://github.com/Ivan1248/irap-tools/tree/main/packages/irap_evaluation) prediction file, which `irap-eval` scores (with bootstrap intervals), ensembles and exports as iRAP coding tables without the model. The file is written in `output_dir` and named `<method>[_seed<seed>].<split>.predictions.parquet` (`irap_evaluation.make_prediction_file_name`). A method name that would make the file name longer than 255 bytes is cut and followed by a hash. The full name stays in the file:

```bash
python scripts/run.py test ... -r best \
  -m "irap_gaim.tools.inference:run(e,split='test',save_images=False,save_predictions=True,method_name='convnext',other_training_datasets=['ImageNet-1k'],output_dir='predictions/convnext')"
irap-eval evaluate $IRAP_HOME/iRAP-Vietnam-2026-11-26 predictions/convnext/convnext.test.predictions.parquet --out results/ --bootstrap 1000
```

Without `method_name`, the method name is `<trainer>_<model>_<hash>` (`vidlu.experiments.experiment.get_method_string`). `<hash>` is a short hash of the method arguments (`get_method_args`): the data, input adapter, model, trainer and `--params` arguments. The method name does not depend on evaluation arguments or on the run ID (`-e` and `-s`), which separates runs of one method, so `-e` should not encode method differences. The method name ends with `_best` with `-r best` and with `_init` without `-r`, so that the initial parameters and the best and the last checkpoint of a run get differently named files. The arguments behind the hash are in the file's model details under `training_config`. With `method_name`, give the best and the last checkpoint different names: `irap-eval` rejects a method whose models have different training or early stopping splits. The file also records the splits the model was trained on (the `train*` data entries) and, with `-r best`, the validation split that selected the checkpoint. Both come from the experiment (`prediction_files.make_model_info_from_experiment`). Without `-r`, no split was used for training, or, with `--params`, the training splits are unknown. `irap-eval` notes the scores on such splits. Only the splits of the predicted dataset are recorded, so a model trained on iRAP-BH has no training splits on iRAP-Vietnam. The splits of another iRAP-Vietnam build count as those of the same names.

Pass the other datasets that the model or its initial parameters were trained on with `other_training_datasets`, e.g. `["LVD-1689M", "iRAP-BH"]` for a Vietnam model fine-tuned from a BH checkpoint that started from DINOv3. The argument is required with `save_predictions=True`, because the experiment does not know those of its initial parameters. Pass `None` if they are unknown. They must include every other dataset that the checkpoint was trained or selected on. They can also be set on the Method page of the evaluation server, and later uploads adopt them.

The seed of the model is the training seed (`run.py -s`), unless `seed` is given. The seed is part of the experiment directory (`<suffix>@<seed>`, see `vidlu.experiments.experiment.get_run_id`), so `run.py test` loads the run trained with the given `-s`, or with seed 0 without `-s`. Without `-r`, the model has no seed. For several trained models of a method, with the same method name and different seeds, `irap-eval` reports the mean over the models, and its intervals and comparisons include the spread of the models:

```bash
python scripts/run.py test ... -s 1 -r best \
  -m "irap_gaim.tools.inference:run(e,split='test',save_images=False,save_predictions=True,method_name='convnext',other_training_datasets=['ImageNet-1k'],output_dir='predictions/convnext_seed1')"
irap-eval compare $IRAP_HOME/iRAP-Vietnam-2026-11-26 predictions/*/convnext_seed*.test.predictions.parquet predictions/*/vit_seed*.test.predictions.parquet --a convnext --b vit
```

`tools/vlm_inference.py` and `agent_classify evaluate` also write a prediction file named this way in their output directory (e.g. `Qwen_Qwen3-VL-8B-Instruct.test.predictions.parquet`, with the `/` of a model ID replaced by `_`), with an unusable response as an invalid prediction. The VLM file records no training splits for a pretrained model (`vlm_inference --training-splits`), and `vlm.finetuning.predictor.run_full_eval` derives them from the experiment for a fine-tuned one. `save_predictions` does not accept a VLM evaluation step, whose one-hot outputs score an unusable response as class 0.

### Inference on a custom image folder (unlabeled)

```bash
python scripts/run.py test \
  "irap_gaim.make_bh_data(use_ncontext_filter=False)" "id" \
  "irap_gaim.ImageSequenceClassifier,..." \
  "irap_gaim.irap_local_rec_trainer" \
  -r best \
  -m "irap_gaim.tools.inference:run(e,dataset=irap_gaim.InferenceImageDataset.from_folder('/path/to/images',reference_dataset=e.data.test,context_window=e.data.test.info.context_window))"
```

`InferenceImageDataset.from_folder` detects unlabeled images and skips loss/metrics computation. Use `reference_dataset` to copy attribute metadata and pixel normalization stats.

### Standalone visualization tool

Generate per-segment PNGs with the predicted attribute values of an `ImageSequenceClassifier` loaded from a model state, without a vidlu experiment. The colored probability bars and the ground truth comparison are drawn by the evaluation hook above (`tools/inference.py`):

```bash
python vidlu_irap_gaim/tools/inference_visualization.py \
  --split val \
  --context_offsets "0,-1,-4" \
  --checkpoint_dir "/path/to/checkpoint" \
  --output_dir visualization_output \
  --limit 50 --verbose
```

### Dataset viewer (Streamlit)

```bash
IRAP_HOME=/path/to/IRAP_HOME irap-dataset-viewer  # needs irap-data[viewer]
```

## Feature export & sequential enhancement

### Single-command pipeline

`irap_gaim.train_seq_enh` runs the whole sequential-enhancement stage in one command on top of a trained base experiment:

1. It extracts and caches the per-segment outputs of the base model (features and logits) and the targets.
2. It trains one `GeneralLSTMModel` per attribute as a regular vidlu experiment, and evaluates the checkpoint with the best validation `mF1` and the checkpoint of the last epoch on the validation and test splits.
3. It scores the base model from its cached logits on the same segments.
4. It prints the averages over attributes of both (`amF1`, `amP`, `amR`, `aMCC`, `aA`, `aMRP90`) and writes them to a summary file.

Use the data, model and trainer strings, the `-e` suffix and the `-s` seed of the base training, with `test`, a `-r` restore, and `-m` with a configuration:

```bash
python scripts/run.py test \
  "irap_gaim.make_bh_data(use_ncontext_filter=True)" id \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.irap_local_rec_trainer,epoch_count=15,eval_count=15" \
  --params "id[backbone]->frame_encoder.resnet:irap_gaim/vistas.pt" \
  -s 0 -r best \
  -m "irap_gaim:train_seq_enh(e, KACAN_CODE_SEQ_ENH, output_data='irap_gaim.make_bh_data(use_ncontext_filter=False)')"
```

`-r best` restores the best checkpoint of the base model, and `-r` the last one. A restore is required, because outputs of untrained weights are useless.

**Configurations.** A `SeqEnhConfiguration` names the attributes that get a model, the inputs and the size of each model (`LSTMOptions`), the window and the trainer. Three are defined, all with a window of 10 segments on each side and batches of 32:

| | `KACAN_CODE_SEQ_ENH` (`kacan_code_43`) | `KACAN_CODE_41_SEQ_ENH` (`kacan_code`) | `KACAN_PAPER_SEQ_ENH` (`kacan_paper`) |
|---|---|---|---|
| Source | `seq_enh.py` of the original code [1], extended to the 43 attributes of the paper | `seq_enh.py` of the original code [1] | the paper [1] |
| Attributes | the 43 of the paper | the 41 of the original code (without "Carriageway label" and "Motorcycle observed flow") | those evaluated for the base model |
| LSTM (hidden size, layers) | per attribute: (128, 4), (64, 3) or (16, 2); (128, 4) for the 2 added attributes | per attribute: (128, 4), (64, 3) or (16, 2) | (128, 4) |
| Inputs | logits and predicted class, and features for 38 attributes | logits and predicted class, and features for 36 attributes | logits and predicted class |
| Class weights | inverse frequency | inverse frequency | balanced recall, as for the base model |
| Trainer | `seq_enh_lstm_kacan_code_trainer`: Adam, 6e-4, 31 epochs | the same | `seq_enh_lstm_kacan_paper_trainer`: Adam, 5e-4, weight decay 1e-4, 10 epochs |

The two attributes that the original code lacks get its most common model: (128, 4), as 26 of its 41 attributes have, with the features, as 36 have. The other 41 have the models of `KACAN_CODE_41_SEQ_ENH`. The experiment of an attribute's LSTM does not depend on the configuration, so the two code configurations share the trained LSTMs of these 41 attributes: after one of them, the other trains only the attributes it adds. Each configuration writes its own summary, named after it.

The original code reports the test score of the epoch with the best test `mF1`. Here the epoch is selected on the validation split for both splits. The summary also has the test averages with the original's selection, as a diagnostic for comparing with the published numbers (see Results).

**Output cache.** One forward pass writes the outputs of a segment under `dirs.cache/seq_enh_outputs/<key>/` (`<key>` identifies the base experiment, the checkpoint and `output_data`, see `provenance.json` there): the features to `feats/` (float16 by default), the logits of all attributes to `logits/` (float32), with `attribute_slices.json` recording which columns belong to which attribute, and the targets to `labels/`. `attributes.json` records the names of these attributes, those of the base data (see Attributes). A rerun skips a segment only if it has all three. Each directory is then packed into `_packed_feats.npy` and `_packed_feats_index.json` and read from there (memory-mapped). The per-segment `.npy` files remain the unit of extraction, and a pack is rebuilt when it no longer covers them. `extract_seq_enh_outputs(e, output_data=...)` runs only this step.

**Segments.** The sequence carries only outputs of the base model. Ground truth is used only as the target of the classified segment, and comes from the cache, so it is the label that the base model was evaluated with. A window reads only segments of the split group of the classified segment (`irap_data.get_split_group`: its split and the unlabeled split of it, e.g. `val` and `unlabeled_val`, which in iRAP-Vietnam holds the frames between the labeled segments), so a val or test segment is not refined with the base model's predictions on its training neighbours. A segment is an example if every segment in the span of its window is in the split group and has outputs. `output_data` names the data that outputs are extracted for. Without it, they are extracted for the splits of the base experiment, and with the N-context filter of iRAP-BH that leaves 5,264 of the 5,509 val segments as examples. With the unfiltered data, as in the command above, 5,475 remain. A split of the split group of a split without any outputs is an error, already before the extraction, as its segments would otherwise silently make the windows incomplete. Each dataset prints its number of examples and the dropped segments per reason.

**Missing positions (all labeled segments).** `irap_gaim.with_missing_positions(<configuration>)` (`SeqEnhConfiguration.allow_missing_positions`, configuration name `<name>_missing_positions`) keeps every segment with outputs as an example. A position of its window that is outside the road, outside the split group or without outputs is a missing position, whose inputs are all NaN (`seq/missing_positions.py`, as the missing frames of `irap_data`). `GeneralLSTMModel(allow_missing_positions=True)` sets the encoded inputs of a missing position to zeros and gives every position an extra input that is 1 if it is missing. Its weights are a learned bias of the LSTM gates at missing positions, which a learned substitute input vector could only produce within the span of the input weights, of the input width, e.g. about 7 for the logits and the predicted class of a 3-class attribute (as in GRU-D, Che et al. 2018; Lipton et al. 2016 found zeros with missingness indicators best for LSTMs when missingness is informative, as at road ends). A complete window gives the same output as without the option. Each dataset also prints the missing positions of its examples per reason. With a base model with `ContextWindow.optional_except_zero` (see [Missing context frames](#missing-context-frames)), the examples of a split are then all its labeled segments with an image, the full set of `irap_evaluation`:

```bash
python scripts/run.py test \
  "irap_gaim.make_vietnam_data(dataset_name='iRAP-Vietnam-2026-11-26',context_window=irap_gaim.ContextWindow.optional_except_zero((0,-1,-4)))" "id" \
  "<base model with allow_missing_frames=data.train.info.context_window.has_optional_offsets>" "<base trainer>" -r best \
  -m "irap_gaim:train_seq_enh(e, irap_gaim.with_missing_positions(irap_gaim.KACAN_PAPER_SEQ_ENH))"
```

`train_seq_enh` prints for each attribute and split on how many of the labeled segments of the base split the LSTM is evaluated. With a base model whose context frames are required, they are its model-compatible set, not the full set. On iRAP-Vietnam the windows also read the `unlabeled_*` splits, which `make_vietnam_data` builds, so their outputs are extracted without `output_data`.

**Attributes.** The attributes are those of the base data (`info["attr_to_value_to_class_idx"]`), which are the heads of the base model, not all those of the `attribute_metadata.json` of the build, which lists 52 for the original iRAP-BH build and iRAP-Vietnam. The output cache records them in `attributes.json` (`write_output_attributes`), and `make_seq_enh_data` reads them from there, so `attribute=<index>` is an index of the heads. `extract_seq_enh_outputs` (and so `train_seq_enh` and `write_seq_enh_predictions`) and `export_feats` record them after the extraction. On every later run, the recorded names must equal those of the base data, and the numbers of classes those of the extracted heads. So restore a base experiment with the attributes it was trained with, e.g. one trained on all 52 attributes before irap_data 0.9.0 with `attributes=None` in its data string.

**Results.** The summary is written to `<base experiment directory>/seq_enh_<base checkpoint>/<configuration name>_<hash>.json`, with the metrics of the base model and of sequential enhancement for each attribute and split, and their averages. The result is sequential enhancement with the best checkpoint of each LSTM (`seq_enh`). Next to it are the metrics with the last checkpoints (`seq_enh_last`, the checkpoints under `lstm_last_checkpoint`), for comparing the selection on the validation split with training for a fixed number of epochs. It also has the base model scored from the cache on its own val and test splits, over the attributes it is evaluated on. These numbers must equal those of the base model's own evaluation. A difference means that the cached targets or logits are not those of the base model.

**Per-epoch evaluation.** An LSTM experiment keeps the checkpoint of every epoch until training ends, then evaluates each on the val and test splits, writes the results to `per_epoch_metrics.json` in its experiment directory, and deletes all but the best and the last checkpoint. The metrics of the best and the last checkpoint are taken from this file, and an experiment without it evaluates the two checkpoints. The summary has these learning curves for each attribute (`per_epoch`), and under `seq_enh_epoch_selected_on_test` the test averages with the epoch of each attribute chosen by its test `mF1`, as the original code chooses it. That number is optimistic and only for comparison. Experiments trained before 2026-11-22 kept only two checkpoints, so they have no per-epoch evaluation. The summary lists them, and `lstm_resume='restart'` retrains them.

Other keyword arguments: `attributes=['Lane width']` trains only some attributes of the configuration, and then no summary file is written. `lstm_tracker='wandb'` tracks the LSTM runs, and `lstm_resume='restart'` trains finished LSTM experiments again. To spread the attributes over GPUs, extract first, run `train_seq_enh` with disjoint `attributes` in parallel, and run it once more without `attributes`: it finds every experiment finished, only evaluates, and writes the summary.

Each per-attribute LSTM experiment is seeded with the seed of the base run and is reproducible with the `run.py train` command printed when it starts.

**Prediction files.** `write_seq_enh_predictions` writes `irap_evaluation` prediction files of the trained sequential enhancement, one per split, for `irap-eval`. It takes the arguments of the `train_seq_enh` run, to find its LSTM experiments, and loads the best checkpoint of each without training, or with `lstm_checkpoint='last'` the last one:

```sh
python scripts/run.py test <base data> <input_adapter> <model> <trainer> -e _ -r best \
  -m "irap_gaim:write_seq_enh_predictions(e, KACAN_CODE_SEQ_ENH, output_data=<as for train_seq_enh>, prediction_output_data='d=irap_gaim.make_bh_data(use_ncontext_filter=False, allow_missing_attributes=True); data=dict(val=d.val, test=d.test)', other_training_datasets=['ImageNet-1k', 'Mapillary Vistas'])"
```

`other_training_datasets` is required: those of the base model, here Kačan's ResNet-18 (see `make_model_info_from_experiment`).

- **Segments.** Each LSTM predicts every segment of the split whose window is complete (see Segments above), or with missing positions every segment with outputs, also those without a label of its attribute. The outputs come from `prediction_output_data`, which is extracted into a cache of its own. With `allow_missing_attributes=True`, the windows may also contain segments that lack a label of some attribute, which the iRAP-BH training data leaves out. irap-eval expects predictions for them, since context segments need no labels. With missing positions, give `output_data` and `prediction_output_data` the same filters (e.g. both `allow_missing_attributes=True`), so that a neighbour is not present in one cache and missing in the other, which would make the scores of the summary and of irap-eval differ on the same segments.
- **Header.** The header describes the context window of sequential enhancement (`make_seq_enh_context_window`). `context_offsets` are the relative positions of the frames that the base model needs around each segment of the smoothing window of the LSTM, −14…10 for the frames (0, −1, −4) and the window −10…10. `in_split_offsets` are the offsets in the span of the smoothing window, a subrange of `context_offsets`, whose segments must lie in the same split. For a smoothing window with gaps, e.g. (−4, −1, 0), the whole span −4…0 is in-split. These are the offsets of the iRAP-BH reference set of irap_evaluation 0.3.0, so the files cover it. The optional offsets of the base model's context window stay optional outside the span of the smoothing window, and are in the model details under `optional_context_offsets`. With missing positions, only the base model's required frames around the classified segment are required, and nothing is in-split, so the model-compatible set is that of the base model, the full set for a base model with `ContextWindow.optional_except_zero`. The other offsets are optional.
- **Method.** `method_name` names the method in the grammar of the paper, e.g. `method_name='ViT-L-DINOv3-supBH-supVN-c0,-1,-4-SE(paper)'`. Without it, the method is `<base method>+<configuration ID>`, with the default method name of the base model. The configuration ID is `<configuration name>_<hash>`, with `_last` for `lstm_checkpoint='last'`, and is in the model details under `seq_enh` either way. The model is trained on the training splits of both stages, with `val` for early stopping, and with `lstm_checkpoint='last'` the LSTMs have no early-stopping split. In the default names, the checkpoint of the base model is marked in the base method by `_best` for the best and nothing for the last (`get_checkpoint_name_suffix`), and that of the LSTMs the other way, by nothing for the best and `_last` for the last (`get_lstm_checkpoint_suffix`), which keeps the names of the files of the best LSTMs. The files go to the directory of the summary.

### Manual output export

Export the outputs and targets of a single split (the pipeline above does this automatically). Note the explicit `e` argument:

```bash
python scripts/run.py test \
  "irap_gaim.make_bh_data(use_ncontext_filter=False)" "id" \
  "irap_gaim.ImageSequenceClassifier,class_counts=data.train.info.class_counts,attention=False,sequence_length=3,encoder_f=partial(irap_gaim.ResNetEncoder,pretrained=False,pixel_stats=data.train.info.pixel_stats)" \
  "irap_gaim.irap_local_rec_trainer" \
  -r best \
  -m "irap_gaim:export_feats(e,split='val',output_dir='OUTPUTS')"
```

The model must support `forward(..., return_features=True)` (the provided `ImageSequenceClassifier` does). Segments that have all outputs in `output_dir` are not recomputed.

### Manual sequential enhancement (LSTM smoothing)

`irap_gaim.make_seq_enh_data(...)` builds a per-attribute sequence dataset from the exported outputs and exposes `class_count`, `feat_dim`, `classified_index`, `segment_ids` and `targets` on `info`. `irap_gaim.GeneralLSTMModel` expects `input_encoders`, not a raw `input_dim`, and reads its local context at `classified_index`. Pass `info.classified_index` rather than relying on the sequence-midpoint default, which is the classified segment only for a symmetric window:

```bash
python scripts/run.py train \
  "irap_gaim.make_seq_enh_data(output_dir='OUTPUTS',attribute=0)" \
  "id" \
  "irap_gaim.GeneralLSTMModel,n_classes=data.train.info.class_count,classified_index=data.train.info.classified_index,input_encoders=dict(feats=irap_gaim.IdentityEncoder(input_dim=data.train.info.feat_dim))" \
  "irap_gaim.seq_enh_lstm_trainer"
```

To use the base model's predictions as well, pass `input_types=('feats','logits','labels')`, adding `logits=irap_gaim.IdentityEncoder(input_dim=data.train.info.class_count)` and `labels=irap_gaim.LabelEmbeddingEncoder(num_embeddings=data.train.info.class_count)` to `input_encoders`. More than one input type makes each example's `data` a mapping keyed by input type instead of a bare tensor.

For numbers comparable to a multi-attribute run, add the iRAP metrics and select checkpoints the same way:
`--metrics "irap_gaim.get_irap_attribute_metrics(data.train.info.class_count)" --main_metrics mF1`.

For datasets other than iRAP-BH, whose default is `$IRAP_HOME/iRAP-BH`, pass `metadata_dir=...` to `make_seq_enh_data`.

## API reference

The names are attributes of `vidlu_irap_gaim` (`irap_gaim` in factory strings), unless they have a module prefix.

### Data

| Symbol | Description |
|--------|-------------|
| `make_irap_data(dataset_dir=, metadata_dir=, ...)` | Generic IRAP loader for any release |
| `make_bh_data(use_ncontext_filter, ...)` | Load IRAP-BH (preset over `make_irap_data`). `use_ncontext_filter` is required. `True` selects the segments of the original code. `make_bih_data` is an alias for the commands of earlier runs |
| `make_vietnam_data(dataset_name, ...)` | Load an IRAP-Vietnam build, e.g. `"iRAP-Vietnam-2026-11-26"` (preset over `make_irap_data`) |
| `make_irap_data_by_name(name, ...)` | Build a dataset by name, a key of `IRAP_DATASET_FACTORIES` such as `"iRAP-BH"` (registry dispatch; `"iRAP-BH"` is without the N-context filter) |
| `irap_data.IRAPDataset(...)` | Dataset class (`info.class_counts`, `info.pixel_stats`, `info.attribute_names`) |
| `InferenceImageDataset.from_folder(...)` | Inference on unlabeled image folders |
| `irap_data.get_class_counts(...)` | Class count tuple for model construction |
| `make_seq_enh_data(output_dir, attribute, input_types=)` | Sequential enhancement dataset over the base model's cached per-segment outputs and targets |
| `train_seq_enh(exp, configuration, output_data=, ...)` | Single-command sequential-enhancement pipeline (output caching, per-attribute LSTM training, scoring of the base model on the same segments, summary) |
| `extract_seq_enh_outputs(exp, output_data=)` | The output caching step of the pipeline alone |
| `write_seq_enh_predictions(exp, configuration, prediction_output_data=, other_training_datasets=, output_data=, method_name=, ...)` | `irap_evaluation` prediction files of a trained sequential enhancement |
| `extract_frame_features(exp, feat_dtype=)` | Caches the pooled features of every frame of the windows of the experiment's data, for the linear probe on them |
| `make_frame_feature_data(data, feature_dir=)` | Datasets whose input is the stack of the cached features of the frames of each window (`FrameFeatureDataset`) |
| `SeqEnhConfiguration`, `LSTMOptions`, `KACAN_CODE_SEQ_ENH`, `KACAN_CODE_41_SEQ_ENH`, `KACAN_PAPER_SEQ_ENH` | A sequential-enhancement configuration, the model of an attribute, and the configurations of Kačan et al.: their code on the 43 attributes of the paper and on its own 41, and their paper |
| `seq.pack_features(feat_dir)` | Packs per-segment `.npy` files into one memory-mapped array and an index |

### Models

| Symbol | Description |
|--------|-------------|
| `ImageSequenceClassifier(class_counts, sequence_length, attention, encoder_f)` | Temporal sequence classifier; `set_encoder_trainable(mode)` selects the fine-tuning regime |
| `FrameEncoder` | The backbone contract: `(feature_map, pooled)`, declared dims, own normalization, `set_trainable`, `param_groups` |
| `ResNetEncoder(pixel_stats, pretrained=True\|False)` | ResNet-18 backbone with SPP; takes the dataset's pixel statistics |
| `dinov2_vit_encoder(variant, params_dir)` | DINOv2 ViT encoder factory |
| `mae_vit_encoder(variant, params_dir)` | MAE ViT encoder factory (masking disabled) |
| `TimmViTEncoder(model_name, pretrained, params_path, input_size, grad_checkpointing, lora_r)` | Any timm ViT as a backbone; supports layer-wise LR decay |
| `siglip2_vit_encoder(variant, spar_params_path)` | SigLIP 2 vision tower, optionally with SPAR weights |
| `dinov3_vit_encoder(variant)` | DINOv3 vision transformer (gated weights; needs `HF_TOKEN`) |
| `load_spar_trunk_state_dict(path)` | Extract the timm ViT trunk from a SPAR checkpoint |
| `Qwen3VLVisionEncoder(model_id, lora_r, load_in_4bit, ...)` | Qwen3-VL vision tower backbone with LoRA |
| `MultiScaleSequenceInference(base_model, scales)` | Multi-scale probability averaging wrapper |
| `GeneralLSTMModel(n_classes, input_encoders)` | Per-attribute LSTM for temporal smoothing |
| `Qwen3VLClassifier(model_id, lora_r, ...)` | Qwen3-VL with LoRA for fine-tuning |
| `Qwen35Classifier(model_id, lora_r, ...)` | Qwen3.5-9B with LoRA for fine-tuning (subclasses `Qwen3VLClassifier`) |
| `Gemma4VLClassifier(model_id, lora_r, ...)` | Gemma 4 multimodal (MoE) with LoRA for fine-tuning |

### Training

| Symbol | Description |
|--------|-------------|
| `irap_local_rec_trainer` | Supervised trainer (2 frozen + 8 finetune epochs, color jitter, dynamic weights) |
| `irap_local_rec_trainer_multiscale` | Supervised trainer averaging predictions over scales, in training and evaluation alike |
| `irap_linear_probe` | Trains the heads, with the backbone frozen and in evaluation mode, its pooling included |
| `irap_vit_linear_probe` | Frozen backbone; trains the heads and any parametric pooling head |
| `irap_frame_feature_linear_probe` | `irap_linear_probe` for the data of `make_frame_feature_data`, without colour jitter |
| `irap_vit_partial_finetune` | Trains the last `num_trainable_blocks` blocks, the output norm and the pooling head |
| `irap_vit_finetune_llrd` | Full fine-tuning of a **ViT-B** backbone with layer-wise LR decay 0.65 |
| `irap_vitl_finetune_llrd` | Full fine-tuning of a **ViT-L** backbone with layer-wise LR decay 0.75 |
| `irap_vit_lora` | Trains injected LoRA adapters only (`Qwen3VLVisionEncoder`, or `TimmViTEncoder(lora_r=...)`) |
| `without_dynamic_weights(config)` | Derive a `*_nodyn` variant, dropping `DynamicBalancedRecallWeights` |
| `EncoderOptimizerMaker(optimizer_f, trainable, lr, layer_decay, head_lr_multiplier)` | Sets the encoder's trainability and builds its parameter groups |
| `irap_semisup_trainer` | Semi-supervised consistency regularization trainer |
| `irap_pseudo_label_trainer` | On-the-fly pseudo-label trainer |
| `irap_pseudo_label_offline_trainer` | Offline pseudo-label trainer |
| `combined_train_loader_f` | Training `data_loader_f` mixing separate `train*` splits at constant per-batch proportions (per-dataset `batch_size`) |
| `vlm_finetune_trainer` | VLM LoRA fine-tuning trainer |
| `gemma4_vlm_finetune_trainer` | VLM LoRA trainer tuned for Gemma 4 26B-A4B (bf16, naive MP across 4 GPUs) |
| `qwen35_vlm_finetune_trainer` | VLM LoRA trainer for Qwen3.5-9B (4-bit on one GPU, larger eval batch) |
| `FreezeThenFinetune` | Extension managing the two-phase freezing schedule; the phases' trainability is configurable (`frozen_trainability`, `finetune_trainability`) |
| `MultiScaleSupervisedStep` | Multi-scale train step |
| `MultiAttributePseudoLabelStep(pre_trained_teacher, conf_thresh, temperature)` | Pseudo-label train step |

### Metrics & Loss

| Symbol | Description |
|--------|-------------|
| `get_irap_metrics(dataset, class_counts, attrs_to_include, min_class_supports, output_kind)` | Canonical metric factory: one `MultiAttributeClassificationMetrics` requesting `get_irap_metric_names(...)` (`amF1`, `amP`, `amR`, `aA`, `aMCC`, plus `amF1_suppN` / `mF1_suppN` / `nc_suppN` per threshold; with `output_kind` `'logits'`/`'probs'` also `aNLL`, `aBrier`, `aMRP90`) |
| `get_irap_metric_names(min_class_supports, output_kind)` | The requested metric names: attribute averages (scalars), then the per-attribute metrics (`mF1`, `n`, ...), whose values are dicts. `vidlu.experiments.experiment.report_metrics` decides by value type what appears on the console line (Mappings are left to the tracker and `MultiAttributeScorePrinter`), so the metrics carry no reporting information. |
| `ManualReviewMetrics(class_count, output_kind, ...)`, `MANUAL_REVIEW_METRIC_KIND` | The manual review proportion (`MRP90`) of one attribute, computed by `irap_evaluation`, and the `DistributionMetricKind` through which `get_irap_metrics` adds it to `MultiAttributeClassificationMetrics` |
| `get_irap_attribute_metrics(class_count, output_kind)`, `get_irap_attribute_metric_names(output_kind)`, `compute_irap_attribute_metrics(targets, outputs, class_count, output_kind)` | The same protocol for one attribute: the metric objects (`mF1`, `mP`, `mR`, `MCC`, `A`, `n`, and `MRP90` for predicted distributions), the names whose averages over attributes `get_irap_metrics` reports, and the values for given outputs. No `_suppN` or scoring-rule variants |
| `IRAP_ATTRIBUTE_METRIC_NAMES`, `IRAP_MAIN_METRIC` | The metric set and the checkpoint-selection metric, defined once for both |
| `IRAP_CLASS_SUPPORT_THRESHOLDS` | Default support thresholds `(5, 10)` for the `_suppN` variants |
| `vidlu.metrics.MultiAttributeClassificationMetrics(attributes, metrics, output_kind, ...)` | The generic metric: `attributes` maps a key to `AttributeSpec(index, class_count)`; per attribute a `ClassificationMetrics` (accuracy, P/R/F1/IoU, MCC, kappa) and, when requested, a `ProbabilisticClassificationMetrics` (NLL, Brier, class-balanced means) and a metric of each of `extra_distribution_metric_kinds` (`DistributionMetricKind(base_names, metric_f)`); `get_confusion_matrices()` feeds `DynamicBalancedRecallWeights` |
| `vidlu.metrics.parse_metric_name`, `macro_over_supported`, `select_metrics` | The `[_][a]<base>[_suppN]` name grammar and the support-restricted mean, shared by all metric classes |
| `MultiAttributeCrossEntropyLoss` | Per-attribute CE loss with optional class weighting |
| `DynamicBalancedRecallWeights` | Trainer extension for per-epoch class weight recomputation |
| `ClassWeightedCrossEntropyLoss` | CE loss of one attribute with settable class weights |
| `training.dynamic_weights.SingleAttributeClassWeights(weighting)` | Trainer extension that weights the classes of one attribute by inverse frequency, or by balanced recall after each validation |

### Semi-supervised

| Symbol | Description |
|--------|-------------|
| `make_semisup_data(base_data, labeled_ratio, ...)` | Create labeled/unlabeled splits over a base dataset dict |
| `make_labeled_subset_data(base_data, labeled_ratio, ...)` | The labeled `train` of `make_semisup_data`, with the rest under `unlabeled`, which training ignores; for a pseudo-label teacher |
| `multi_attribute_kl_div_ll()` | KL divergence across attribute tuples |

### VLM

| Symbol | Description |
|--------|-------------|
| `vlm.Qwen3VLPredictor`, `vlm.Gemma4VLPredictor` | Zero-shot predictors (HuggingFace) |
| `vlm.Qwen3VLvLLMPredictor`, `vlm.Qwen36VLvLLMPredictor`, `vlm.Gemma4VLvLLMPredictor` | Zero-shot predictors (vLLM) |
| `vlm.PromptBuilder` | Prompt builder with configurable detail levels |
| `vlm.make_response_scheme(name)` | Response scheme factory |
| `make_vlm_data(dataset_name, ...)` | VLM fine-tuning datasets of a dataset by its name, a key of `IRAP_DATASET_FACTORIES` such as `"iRAP-BH"` |
| `VLMClassifierPredictor` | Evaluation of a loaded classifier, pretrained or fine-tuned |
| `load_finetuned_classifier(checkpoint, which=)` | Load a fine-tuned classifier from a checkpoint file, a checkpoint directory or an experiment directory, without building an experiment |
| `load_base_classifier(model_id)` | Load the pretrained model without an adapter, for comparison |

### Utilities

| Symbol | Description |
|--------|-------------|
| `export_feats(exp, split, output_dir)` | Export the model's features, logits and targets of a split as `.npy` |
| `vistas_params_spec(...)` | Construct `--params` translation string for Vistas weights |
| `irap_data.attrs.get_attrs_to_include()` | Canonical 43-attribute subset of Kačan et al. (their code uses 41) |
| `irap_data.attrs.map_attr_names_to_indices(...)` | Map attribute names to dataset indices |

## Troubleshooting

- **`vistas.pt` not found**: Put it at `<VIDLU_PRETRAINED>/irap_gaim/vistas.pt`, or use an absolute path in the `--params` string.

- **VLM out of memory**: Use `load_in_4bit=True` (default) for `Qwen3VLClassifier`, or switch to `Qwen3VLvLLMPredictor` with vLLM's memory-efficient batching.

- **VLM response parsing failures**: Try a different `ResponseScheme` (e.g., `JsonResponseScheme` for more structured output) or increase the `detail_level` to give the model more context about valid values.


## References

[1] M. Kačan, M. Ševrović and S. Šegvić, "Dynamic Loss Balancing and Sequential Enhancement for Road-Safety Assessment and Traffic Scene Classification," in IEEE Transactions on Intelligent Transportation Systems, vol. 25, no. 11, pp. 15628-15640, Nov. 2024, doi: 10.1109/TITS.2024.3456214.