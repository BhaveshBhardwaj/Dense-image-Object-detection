"""Training and evaluation loops for VL-GTR."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from tqdm import tqdm

from vl_gtr.config import Config
from vl_gtr.utils import box_cxcywh_to_xyxy


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: str,
    cfg: Config,
) -> float:
    """Run one training epoch and return mean weighted loss."""
    model.train()
    total_loss = 0.0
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

        optimizer.zero_grad()
        outputs = model(images, input_ids, attention_mask)
        loss_dict = loss_fn(outputs, targets)
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict)

        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        progress_bar.set_postfix(loss=f"{losses.item():.4f}")

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> tuple[float, float]:
    """Evaluate model on validation loader and return (mean_iou, acc@0.5)."""
    model.eval()
    total_iou = 0.0
    correct_at_0_5 = 0
    total_samples = 0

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
        batch_iou = torch.diag(iou)
        total_iou += batch_iou.sum().item()
        correct_at_0_5 += (batch_iou > 0.5).sum().item()
        total_samples += len(images)

    mean_iou = total_iou / total_samples if total_samples > 0 else 0.0
    accuracy_at_0_5 = correct_at_0_5 / total_samples if total_samples > 0 else 0.0
    return mean_iou, accuracy_at_0_5
