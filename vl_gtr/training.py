"""Loss, metrics and the two-stage training loop."""

from collections.abc import Callable, Iterable
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.ops import box_convert, box_iou, generalized_box_iou_loss

from .model import GroundingTransformer, ModelConfig, build_model

BOX_WEIGHT, GIOU_WEIGHT, NO_OBJECT_WEIGHT = 5.0, 2.0, 0.1


def corners(boxes: torch.Tensor) -> torch.Tensor:
    return box_convert(boxes, "cxcywh", "xyxy")


def grounding_loss(logits: torch.Tensor, boxes: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match the best query to the one target box, and teach the others to say "no object".

    With a single target per phrase, DETR's Hungarian matching reduces to taking the minimum.
    """
    expanded = target[:, None].expand_as(boxes)
    distance = (boxes - expanded).abs().sum(-1)
    overlap = generalized_box_iou_loss(corners(boxes), corners(expanded), reduction="none")
    with torch.no_grad():
        cost = BOX_WEIGHT * distance + GIOU_WEIGHT * overlap - logits.softmax(-1)[..., 1]
        best = cost.argmin(dim=1)
    rows = torch.arange(len(boxes), device=boxes.device)
    labels = torch.zeros(logits.shape[:2], dtype=torch.long, device=logits.device)
    labels[rows, best] = 1
    weight = logits.new_tensor([NO_OBJECT_WEIGHT, 1.0])
    classification = F.cross_entropy(logits.transpose(1, 2), labels, weight)
    box_loss = BOX_WEIGHT * distance[rows, best] + GIOU_WEIGHT * overlap[rows, best]
    return classification + box_loss.mean()


@torch.no_grad()
def evaluate(model: GroundingTransformer, loader: Iterable, device: str) -> dict[str, float]:
    """Mean IoU, and accuracy counting a box as right when its IoU is at least 0.5."""
    model.eval()
    overlaps = []
    for images, ids, mask, target in loader:
        boxes, _ = model.predict(images.to(device), ids.to(device), mask.to(device))
        overlaps.append(box_iou(corners(boxes.cpu()), corners(target)).diagonal())
    iou = torch.cat(overlaps)
    return {"mean_iou": iou.mean().item(), "accuracy": (iou >= 0.5).float().mean().item()}


def train_epoch(model, loader, optimizer, device: str, freeze_backbones: bool) -> float:
    model.train()
    if freeze_backbones:
        model.vision.eval()
        model.text.eval()
    total, count = 0.0, 0
    for images, ids, mask, target in loader:
        optimizer.zero_grad()
        logits, boxes = model(images.to(device), ids.to(device), mask.to(device))
        loss = grounding_loss(logits, boxes, target.to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def fit(
    model: GroundingTransformer,
    training: Iterable,
    validation: Iterable,
    path: Path,
    device: str,
    head_epochs: int = 5,
    fine_tune_epochs: int = 5,
    log: Callable[[str], None] = print,
) -> dict[str, float]:
    """Train the new layers first, then everything. Keeps the most accurate checkpoint."""
    model.to(device)
    best = {"mean_iou": -1.0, "accuracy": -1.0}
    stages = [("heads", head_epochs, True), ("fine-tuning", fine_tune_epochs, False)]
    for name, epochs, frozen in stages:
        if not epochs:
            continue
        for parameter in model.backbone_parameters():
            parameter.requires_grad_(not frozen)
        # Each stage needs its own optimizer AND scheduler: a scheduler keeps driving the
        # optimizer it was created with.
        groups = [{"params": model.head_parameters(), "lr": 1e-4 if frozen else 5e-5}]
        if not frozen:
            groups.append({"params": model.backbone_parameters(), "lr": 1e-5})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        for epoch in range(1, epochs + 1):
            loss = train_epoch(model, training, optimizer, device, frozen)
            scheduler.step()
            result = evaluate(model, validation, device)
            log(
                f"{name} {epoch}/{epochs}  loss {loss:.3f}  "
                f"mean IoU {result['mean_iou']:.3f}  Acc@0.5 {result['accuracy']:.3f}"
            )
            if (result["accuracy"], result["mean_iou"]) > (best["accuracy"], best["mean_iou"]):
                best = result
                save(model, path)
    return best


def save(model: GroundingTransformer, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config.to_dict(), "weights": model.state_dict()}, path)


def load(path: Path, device: str) -> GroundingTransformer:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ModelConfig(**checkpoint["config"]), pretrained=False)
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval()
