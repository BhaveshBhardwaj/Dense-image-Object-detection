"""Multi-object post-processing, NMS, and phrase grounding inference helpers."""

from typing import Any
from PIL import Image, ImageDraw, ImageFont
import torch
import torchvision.transforms as T
from torchvision.ops import nms

from vl_gtr.config import Config
from vl_gtr.utils import box_cxcywh_to_xyxy

_PALETTE = [
    "#FF3B30",
    "#34C759",
    "#007AFF",
    "#FF9500",
    "#AF52DE",
    "#5AC8FA",
    "#FF2D55",
    "#FFCC00",
]


def postprocess_predictions(
    outputs: dict[str, torch.Tensor],
    conf_threshold: float = 0.5,
    nms_iou_threshold: float = 0.5,
    allow_empty: bool = False,
) -> list[dict[str, torch.Tensor]]:
    """Filter object queries by confidence threshold and apply IoU-based NMS."""
    probs = outputs["pred_logits"].softmax(-1)[:, :, 1]
    boxes_xyxy = box_cxcywh_to_xyxy(outputs["pred_boxes"]).clamp(0.0, 1.0)

    results: list[dict[str, torch.Tensor]] = []
    for batch_idx in range(probs.shape[0]):
        scores = probs[batch_idx]
        boxes = boxes_xyxy[batch_idx]

        keep = scores >= conf_threshold
        if not keep.any() and not allow_empty:
            best_idx = scores.argmax().unsqueeze(0)
            results.append({"boxes": boxes[best_idx], "scores": scores[best_idx]})
            continue

        filtered_boxes = boxes[keep]
        filtered_scores = scores[keep]
        if filtered_boxes.numel() == 0:
            results.append({"boxes": filtered_boxes, "scores": filtered_scores})
            continue

        if nms_iou_threshold > 0:
            keep_idx = nms(filtered_boxes, filtered_scores, nms_iou_threshold)
            filtered_boxes = filtered_boxes[keep_idx]
            filtered_scores = filtered_scores[keep_idx]

        results.append({"boxes": filtered_boxes, "scores": filtered_scores})

    return results


@torch.no_grad()
def ground_phrases(
    model: torch.nn.Module,
    tokenizer: Any,
    image: Image.Image,
    phrases: list[str],
    cfg: Config,
    conf_threshold: float = 0.5,
    nms_iou_threshold: float = 0.5,
    allow_empty: bool = False,
) -> list[dict[str, Any]]:
    """Run multi-phrase, multi-object visual grounding on a single PIL image."""
    model.eval()
    transform = T.Compose(
        [
            T.Resize((cfg.img_size, cfg.img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    rgb_image = image.convert("RGB")
    orig_w, orig_h = rgb_image.size
    img_tensor = transform(rgb_image).unsqueeze(0).to(cfg.device)
    img_batch = img_tensor.repeat(len(phrases), 1, 1, 1)

    encoded = tokenizer(
        [p.strip().lower() for p in phrases],
        padding="max_length",
        max_length=cfg.max_text_len,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(cfg.device)
    attention_mask = encoded["attention_mask"].to(cfg.device)

    outputs = model(img_batch, input_ids, attention_mask)
    processed = postprocess_predictions(
        outputs,
        conf_threshold=conf_threshold,
        nms_iou_threshold=nms_iou_threshold,
        allow_empty=allow_empty,
    )

    scale = torch.tensor([orig_w, orig_h, orig_w, orig_h], dtype=torch.float32)
    detections: list[dict[str, Any]] = []
    for phrase, res in zip(phrases, processed):
        pixel_boxes = (res["boxes"].cpu() * scale).tolist()
        scores = res["scores"].cpu().tolist()
        for box, score in zip(pixel_boxes, scores):
            detections.append(
                {
                    "phrase": phrase,
                    "box_xyxy": [round(float(v), 2) for v in box],
                    "score": round(float(score), 4),
                }
            )
    return detections


def draw_grounding_boxes(
    image: Image.Image, detections: list[dict[str, Any]]
) -> Image.Image:
    """Render color-coded bounding boxes and confidence labels on an image."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    phrase_colors: dict[str, str] = {}
    for det in detections:
        phrase = det["phrase"]
        if phrase not in phrase_colors:
            phrase_colors[phrase] = _PALETTE[len(phrase_colors) % len(_PALETTE)]
        color = phrase_colors[phrase]
        x0, y0, x1, y1 = det["box_xyxy"]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        label = f"{phrase} ({det['score']:.2f})"
        draw.text((x0 + 4, max(0.0, y0 + 4)), label, fill=color, font=font)

    return annotated
