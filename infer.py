"""Standalone CLI inference script for VL-GTR."""

import argparse
import json
from PIL import Image
import torch
from transformers import RobertaTokenizer

from vl_gtr.config import Config
from vl_gtr.inference import draw_grounding_boxes, ground_phrases
from vl_gtr.model import VL_GTR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VL-GTR visual grounding on an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image.")
    parser.add_argument(
        "--phrases",
        type=str,
        nargs="+",
        required=True,
        help="One or more natural language phrases to localize.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="vl_gtr_best_model.pth",
        help="Path to trained model weights or checkpoint.",
    )
    parser.add_argument("--output", type=str, default="grounded_output.jpg")
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--conf-threshold", type=float, default=0.5)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--allow-empty", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def load_model(weights_path: str, cfg: Config) -> VL_GTR:
    model = VL_GTR(
        vision_model_name=cfg.vision_model_name,
        text_model_name=cfg.text_model_name,
        hidden_dim=cfg.hidden_dim,
        num_queries=cfg.num_queries,
        max_text_len=cfg.max_text_len,
    ).to(cfg.device)

    state = torch.load(weights_path, map_location=cfg.device, weights_only=False)
    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(state_dict)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    cfg = Config()
    if args.device is not None:
        cfg.device = args.device

    tokenizer = RobertaTokenizer.from_pretrained(cfg.text_model_name)
    model = load_model(args.weights, cfg)
    image = Image.open(args.image).convert("RGB")

    detections = ground_phrases(
        model=model,
        tokenizer=tokenizer,
        image=image,
        phrases=args.phrases,
        cfg=cfg,
        conf_threshold=args.conf_threshold,
        nms_iou_threshold=args.nms_iou,
        allow_empty=args.allow_empty,
    )

    annotated = draw_grounding_boxes(image, detections)
    annotated.save(args.output)
    print(f"Saved annotated image to {args.output}")
    print(json.dumps(detections, indent=2))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(detections, f, indent=2)


if __name__ == "__main__":
    main()
