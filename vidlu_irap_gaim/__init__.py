try:
    import irap_data as _irap_data  # noqa: F401
except ModuleNotFoundError as _e:
    if _e.name != "irap_data":
        raise
    raise ModuleNotFoundError(
        "vidlu_irap_gaim needs the irap-data package from irap-tools"
        " (https://github.com/Ivan1248/irap-tools/tree/main/packages/irap_data). Install it with"
        " `uv pip install -e <irap-tools>/packages/irap_data[torch]`, or see requirements.txt."
    ) from _e

# Data factories and their arguments (re-exported so they resolve in factory expressions,
# e.g. "irap_gaim.get_irap_metrics(irap_gaim.make_irap_data_by_name('iRAP-BH')['train'])")
from irap_data import (
    ContextWindow,
    InferenceImageDataset,
    make_bh_data,
    make_irap_data,
    make_irap_data_by_name,
    make_vietnam_data,
)

# Losses & Metrics
from .losses import (
    ClassWeightedCrossEntropyLoss,
    MultiAttributeCrossEntropyLoss,
    multi_attribute_cross_entropy,
)
from vidlu.metrics import MultiAttributeClassificationMetrics, OutputKind
from .metrics import (
    IRAP_ATTRIBUTE_METRIC_NAMES,
    IRAP_MAIN_METRIC,
    IRAP_CLASS_SUPPORT_THRESHOLDS,
    MANUAL_REVIEW_METRIC_KIND,
    ManualReviewMetrics,
    compute_irap_attribute_metrics,
    get_irap_attribute_metric_names,
    get_irap_attribute_metrics,
    get_irap_metric_names,
    get_irap_metrics,
)

# Models
from .models import (
    FrameEncoder,
    ImageSequenceClassifier,
    MAEEncoder,
    MultiScaleSequenceInference,
    PixelStats,
    PrecomputedFeatureEncoder,
    Qwen3VLVisionEncoder,
    ResNetEncoder,
    TimmViTEncoder,
    ViTEncoder,
    dinov2_vit_encoder,
    dinov3_vit_encoder,
    load_spar_trunk_state_dict,
    mae_vit_encoder,
    siglip2_vit_encoder,
)
from .models.pretraining import vistas_params_spec

# Sequential enhancement
from .seq import (
    KACAN_CODE_41_SEQ_ENH,
    KACAN_CODE_SEQ_ENH,
    KACAN_PAPER_SEQ_ENH,
    GeneralLSTMModel,
    IdentityEncoder,
    LabelEmbeddingEncoder,
    LSTMOptions,
    SeqEnhConfiguration,
    export_feats,
    extract_features,
    extract_seq_enh_outputs,
    make_seq_enh_data,
    train_seq_enh,
    with_missing_positions,
    write_seq_enh_predictions,
)
# Linear probe on frame features computed once
from .frame_features import FrameFeatureDataset, extract_frame_features, make_frame_feature_data

from .training import (
    DynamicBalancedRecallWeights,
    EncoderOptimizerMaker,
    FreezeThenFinetune,
    MultiAttributePseudoLabelStep,
    MultiScaleSupervisedStep,
    make_labeled_subset_data,
    make_pseudo_labeled_data,
    make_semisup_data,
    multi_attribute_kl_div_ll,
)

# Training
# Trainer configs are re-exported via .training.configs.__all__ so new configs
# don't need to be added here manually.
from .training.configs import *

# VLM fine-tuning
from .vlm.finetuning import (
    Gemma4VLClassifier,
    Qwen3VLClassifier,
    Qwen35Classifier,
    VLMClassifierPredictor,
    VLMEvalStep,
    VLMIRAPDataset,
    VLMTrainStep,
    load_base_classifier,
    load_finetuned_classifier,
    make_vlm_data,
)

# Former name of the iRAP-BH factory. Experiment paths contain the data factory expression, so
# this keeps the run.py commands of earlier runs valid for resuming and evaluation.
make_bih_data = make_bh_data
