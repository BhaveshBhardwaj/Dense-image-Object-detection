"""Configuration and hyperparameters for VL-GTR."""

from dataclasses import dataclass, field
import os
import torch


@dataclass
class Config:
    """Centralized configuration for training and inference."""

    # Data paths (override via CLI or VL_GTR_DATASET_ROOT env var)
    dataset_root: str = field(
        default_factory=lambda: os.environ.get("VL_GTR_DATASET_ROOT", "./data")
    )
    image_subdir: str = os.path.join("flickr30k", "flickr30k_images")
    annotations_subdir: str = os.path.join("annotations", "Annotations")
    sentences_subdir: str = os.path.join("annotations", "Sentences")

    # Model & training hyperparameters
    device: str = field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu"
    )
    batch_size: int = 32
    epochs: int = 5
    stage1_epochs: int = 3
    stage2_epochs: int = 5
    learning_rate: float = 1e-4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 0.1
    use_amp: bool = True
    seed: int = 42

    # Vision backbone
    vision_model_name: str = "vit_small_patch14_reg4_dinov2.lvd142m"
    img_size: int = 518

    # Text backbone
    text_model_name: str = "roberta-base"
    max_text_len: int = 40

    # Transformer
    hidden_dim: int = 256
    num_queries: int = 10

    # Loss weights
    bbox_loss_coef: float = 5.0
    giou_loss_coef: float = 2.0
    eos_coef: float = 0.1

    # Run settings
    num_samples_to_use: int | None = 50000
    train_split: float = 0.9
    num_workers: int = 2
    model_save_path: str = "vl_gtr_best_model.pth"
    checkpoint_path: str = "vl_gtr_checkpoint.pth"

    @property
    def image_dir(self) -> str:
        return os.path.join(self.dataset_root, self.image_subdir)

    @property
    def annotations_dir(self) -> str:
        return os.path.join(self.dataset_root, self.annotations_subdir)

    @property
    def sentences_dir(self) -> str:
        return os.path.join(self.dataset_root, self.sentences_subdir)
