"""Training, two-stage unfreezing, AMP, checkpointing, and evaluation."""

from typing import Any
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from tqdm import tqdm

from vl_gtr.config import Config
from vl_gtr.metrics import compute_grounding_metrics
from vl_gtr.utils import box_cxcywh_to_xyxy


def configure_stage_1(model: nn.Module, cfg: Config) -> optim.Optimizer:
    """Freeze vision and text backbones; train only transformer and heads."""
    for name, param in model.named_parameters():
        is_backbone = name.startswith("vision_backbone") or name.startswith("text_model")
        param.requires_grad = not is_backbone

    trainable = [p for p in model.parameters() if p.requires_grad]
    return optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def configure_stage_2(model: nn.Module, cfg: Config) -> optim.Optimizer:
    """Unfreeze vision backbone with differential learning rates."""
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if name.startswith("text_model"):
            param.requires_grad = False
            continue
        param.requires_grad = True
        if name.startswith("vision_backbone"):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {"params": head_params, "lr": cfg.learning_rate},
        {"params": backbone_params, "lr": cfg.lr_backbone},
    ]
    return optim.AdamW(param_groups, weight_decay=cfg.weight_decay)


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    stage: int,
    epoch: int,
    best_acc: float,
) -> None:
    """Save full training state for resumable training."""
    state: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "stage": stage,
        "epoch": epoch,
        "best_acc": best_acc,
    }
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: optim.Optimizer | None = None,
    scheduler: optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Load training state from a checkpoint file."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: str,
    cfg: Config,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Run one training epoch with optional AMP and gradient clipping."""
    model.train()
    total_loss = 0.0
    use_amp = cfg.use_amp and device.startswith("cuda")
    amp_device = "cuda" if device.startswith("cuda") else "cpu"
    progress_bar = tqdm(loader, desc="Training", unit="batch")
    weight_dict = {
        "loss_ce": 1.0,
        "loss_bbox": cfg.bbox_loss_coef,
        "loss_giou": cfg.giou_loss_coef,
    }

    for batch in progress_bar:
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in batch["target"]]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
            outputs = model(images, input_ids, attention_mask)
            loss_dict = loss_fn(outputs, targets)
            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict)

        if scaler is not None and use_amp:
            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()

        total_loss += losses.item()
        progress_bar.set_postfix(loss=f"{losses.item():.4f}")

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    """Evaluate model on validation loader and return detailed grounding metrics."""
    model.eval()
    all_ious: list[torch.Tensor] = []
    all_gt_boxes: list[torch.Tensor] = []

    for batch in tqdm(loader, desc="Evaluating", unit="batch"):
        images = batch["image"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in batch["target"]]

        outputs = model(images, input_ids, attention_mask)
        pred_scores = outputs["pred_logits"].softmax(-1)[:, :, 1]
        best_indices = pred_scores.argmax(-1)

        pred_boxes = torch.stack(
            [outputs["pred_boxes"][i, best_indices[i], :] for i in range(images.shape[0])]
        )
        gt_boxes = torch.stack([t["boxes"][0] for t in targets])

        iou = box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(gt_boxes))
        all_ious.append(torch.diag(iou).cpu())
        all_gt_boxes.append(gt_boxes.cpu())

    if not all_ious:
        return compute_grounding_metrics(torch.empty(0), torch.empty((0, 4)))

    return compute_grounding_metrics(
        torch.cat(all_ious, dim=0),
        torch.cat(all_gt_boxes, dim=0),
    )
