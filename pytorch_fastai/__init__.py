"""
PyTorch FastAI - Pure PyTorch implementations of fastai functionality

This package provides PyTorch equivalents of fastai's high-level APIs,
allowing you to use fastai-style patterns without the fastai dependency.

Modules:
    - core: Learner, lr_find, freeze/unfreeze utilities
    - vision: Image classification, segmentation, object detection
    - text: Text classification, language models
    - tabular: Tabular data preprocessing and models
    - collab: Collaborative filtering
    - callbacks: Training callbacks
    - data: Data loading utilities
    - losses: Custom loss functions
    - metrics: Evaluation metrics
    - optimizers: Custom optimizers and schedulers
"""

__version__ = '0.1.0'

# Core
from .core import (
    Learner,
    lr_find,
    freeze,
    unfreeze,
    freeze_to,
    fine_tune,
    discriminative_lr,
    get_layer_groups,
    GradualUnfreezing
)

# Vision
from .vision import (
    cnn_learner,
    ImageDataset,
    UNet,
    SegmentationDataset,
    get_detection_model,
    get_train_transforms,
    get_valid_transforms,
    MixUp,
    CutMix,
    get_image_files,
    parent_label,
    predict_image,
    predict_batch
)

# Text
from .text import (
    Vocabulary,
    TextClassificationDataset,
    LanguageModelDataset,
    TextClassifier,
    LanguageModel,
    SimpleLSTMClassifier,
    AWDLSTMEncoder,
    text_collate_fn,
    train_text_classifier
)

# Tabular
from .tabular import (
    TabularPreprocessor,
    TabularDataset,
    TabularModel,
    TabularResidualModel,
    tabular_learner,
    create_tabular_dataloaders,
    train_tabular
)

# Collaborative Filtering
from .collab import (
    CollabDataset,
    DotProductBias,
    NeuralCollabFilter,
    HybridCollabFilter,
    collab_learner,
    create_collab_dataloaders,
    train_collab,
    get_recommendations,
    get_similar_items
)

# Callbacks
from .callbacks import (
    Callback,
    CallbackHandler,
    Trainer,
    ProgressCallback,
    EarlyStoppingCallback,
    ModelCheckpointCallback,
    GradientClipCallback,
    LRRecorderCallback,
    MixedPrecisionCallback,
    ReduceLROnPlateauCallback,
    CSVLoggerCallback,
    FreezingCallback,
    CancelFitException,
    CancelEpochException,
    CancelBatchException
)

# Data
from .data import (
    FlexibleDataset,
    DataBlock,
    DataLoaders,
    RandomSplitter,
    IndexSplitter,
    FolderSplitter,
    GrandparentSplitter,
    SortedSampler,
    SortishSampler,
    BalancedSampler,
    get_files,
    create_dataloaders,
    Pipeline,
    Transform,
    Normalize,
    Categorize,
    LabelEncoder
)

# Losses
from .losses import (
    LabelSmoothingCrossEntropy,
    FocalLoss,
    FocalLossMultiLabel,
    DiceLoss,
    IoULoss,
    TverskyLoss,
    FocalTverskyLoss,
    DiceBCELoss,
    HuberLoss,
    LogCoshLoss,
    QuantileLoss,
    ContrastiveLoss,
    TripletLoss,
    NTXentLoss,
    CombinedLoss,
    MixupLoss,
    mixup_criterion
)

# Metrics
from .metrics import (
    Metric,
    MetricCollection,
    Accuracy,
    TopKAccuracy,
    ErrorRate,
    Precision,
    Recall,
    F1Score,
    MatthewsCorrCoef,
    AUROC,
    MSE,
    RMSE,
    MAE,
    R2Score,
    MAPE,
    DiceCoeff,
    IoU,
    accuracy,
    error_rate,
    top_k_accuracy,
    mse,
    mae,
    rmse,
    dice,
    iou
)

# Optimizers
from .optimizers import (
    LARS,
    LAMB,
    Lookahead,
    RAdam,
    OneCycleLR,
    FlatCosAnnealScheduler,
    WarmupScheduler,
    CosineAnnealingWithWarmRestarts,
    get_optimizer,
    split_params,
    set_bn_eval,
    freeze_bn
)


__all__ = [
    # Core
    'Learner', 'lr_find', 'freeze', 'unfreeze', 'freeze_to', 'fine_tune',
    'discriminative_lr', 'get_layer_groups', 'GradualUnfreezing',

    # Vision
    'cnn_learner', 'ImageDataset', 'UNet', 'SegmentationDataset',
    'get_detection_model', 'get_train_transforms', 'get_valid_transforms',
    'MixUp', 'CutMix', 'get_image_files', 'parent_label',
    'predict_image', 'predict_batch',

    # Text
    'Vocabulary', 'TextClassificationDataset', 'LanguageModelDataset',
    'TextClassifier', 'LanguageModel', 'SimpleLSTMClassifier',
    'AWDLSTMEncoder', 'text_collate_fn', 'train_text_classifier',

    # Tabular
    'TabularPreprocessor', 'TabularDataset', 'TabularModel',
    'TabularResidualModel', 'tabular_learner', 'create_tabular_dataloaders',
    'train_tabular',

    # Collab
    'CollabDataset', 'DotProductBias', 'NeuralCollabFilter',
    'HybridCollabFilter', 'collab_learner', 'create_collab_dataloaders',
    'train_collab', 'get_recommendations', 'get_similar_items',

    # Callbacks
    'Callback', 'CallbackHandler', 'Trainer', 'ProgressCallback',
    'EarlyStoppingCallback', 'ModelCheckpointCallback', 'GradientClipCallback',
    'LRRecorderCallback', 'MixedPrecisionCallback', 'ReduceLROnPlateauCallback',
    'CSVLoggerCallback', 'FreezingCallback',
    'CancelFitException', 'CancelEpochException', 'CancelBatchException',

    # Data
    'FlexibleDataset', 'DataBlock', 'DataLoaders', 'RandomSplitter',
    'IndexSplitter', 'FolderSplitter', 'GrandparentSplitter',
    'SortedSampler', 'SortishSampler', 'BalancedSampler',
    'get_files', 'create_dataloaders', 'Pipeline', 'Transform',
    'Normalize', 'Categorize', 'LabelEncoder',

    # Losses
    'LabelSmoothingCrossEntropy', 'FocalLoss', 'FocalLossMultiLabel',
    'DiceLoss', 'IoULoss', 'TverskyLoss', 'FocalTverskyLoss', 'DiceBCELoss',
    'HuberLoss', 'LogCoshLoss', 'QuantileLoss',
    'ContrastiveLoss', 'TripletLoss', 'NTXentLoss',
    'CombinedLoss', 'MixupLoss', 'mixup_criterion',

    # Metrics
    'Metric', 'MetricCollection', 'Accuracy', 'TopKAccuracy', 'ErrorRate',
    'Precision', 'Recall', 'F1Score', 'MatthewsCorrCoef', 'AUROC',
    'MSE', 'RMSE', 'MAE', 'R2Score', 'MAPE', 'DiceCoeff', 'IoU',
    'accuracy', 'error_rate', 'top_k_accuracy', 'mse', 'mae', 'rmse', 'dice', 'iou',

    # Optimizers
    'LARS', 'LAMB', 'Lookahead', 'RAdam',
    'OneCycleLR', 'FlatCosAnnealScheduler', 'WarmupScheduler',
    'CosineAnnealingWithWarmRestarts',
    'get_optimizer', 'split_params', 'set_bn_eval', 'freeze_bn',
]
