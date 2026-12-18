"""
Configuration for detector training pipeline.
"""
import os
from dataclasses import dataclass, field
from typing import List, Tuple

# Project root (two levels up from this file)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Data paths
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "african-sp", "image_annotation")
SPLITS_DIR = os.path.join(DATA_ROOT, "splits")
TRAIN_JSON = os.path.join(SPLITS_DIR, "train.json")
VAL_JSON = os.path.join(SPLITS_DIR, "val.json")
TEST_JSON = os.path.join(SPLITS_DIR, "test.json")

# Results
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "detector-results")

# Label mapping (0 is reserved for background in Faster R-CNN)
# "placenta" is excluded: only 2 annotated examples across all splits (1 train, 0 val, 1 test),
# far too few to learn from - it was dragging per-class/mAP scores to 0 for that class.
LABEL_TO_IDX = {
    "abdomen": 1,
    "head": 2,
    "femur": 3,
    "chest": 4,
}
IDX_TO_LABEL = {v: k for k, v in LABEL_TO_IDX.items()}
NUM_CLASSES = len(LABEL_TO_IDX) + 1  # +1 for background


@dataclass
class TrainConfig:
    """Training hyperparameters."""
    # Model choice: "faster_rcnn" or "yolo_elwnet"
    model_name: str = "faster_rcnn"

    # Training
    num_epochs: int = 100
    batch_size: int = 8
    # LR for the RPN + ROI heads (freshly initialized, needs to learn from
    # scratch). The still-trainable backbone tail (see freeze_backbone_until
    # in models/faster_rcnn.py) uses head_lr * backbone_lr_ratio instead -
    # lower, since those blocks are pretrained and only need gentle fine-tuning.
    head_lr: float = 1e-3
    backbone_lr_ratio: float = 0.1
    weight_decay: float = 1e-4
    momentum: float = 0.9

    # LR schedule: short linear warmup (heads start from random init) then
    # cosine decay to min_lr over the rest of training.
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # Validation frequency
    val_every_n_epochs: int = 10

    # Minimum detection confidence counted toward precision/recall/F1 at test time.
    # (AP still uses the full ranked detection list; this only affects the
    # "operating point" precision/recall/F1, which otherwise include the many
    # low-confidence boxes torchvision keeps by default for a full PR curve.)
    eval_score_threshold: float = 0.5

    # Early stopping
    patience: int = 20  # epochs without improvement before stopping

    # Image
    image_size: Tuple[int, int] = (512, 512)

    # Data
    num_workers: int = 4

    # Paths
    results_dir: str = RESULTS_DIR

    # Device
    device: str = "cuda"

    # Reproducibility (seeds random/numpy/torch and forces deterministic
    # cudnn - see trainer.set_seed)
    seed: int = 42

    def __post_init__(self):
        os.makedirs(self.results_dir, exist_ok=True)
