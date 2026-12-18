"""Export VL-GTR to ONNX and verify outputs against PyTorch."""

import argparse
import numpy as np
import torch
import torch.nn as nn

from vl_gtr.config import Config
from vl_gtr.model import VL_GTR


class _ONNXWrapper(nn.Module):
    """Wrap VL_GTR dict outputs as a tuple for ONNX export."""

    def __init__(self, model: VL_GTR) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(images, input_ids, attention_mask)
        return outputs["pred_logits"], outputs["pred_boxes"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export VL-GTR model to ONNX.")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--output", type=str, default="vl_gtr.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()
    cfg.device = "cpu"

    model = VL_GTR(
        vision_model_name=cfg.vision_model_name,
        text_model_name=cfg.text_model_name,
        hidden_dim=cfg.hidden_dim,
        num_queries=cfg.num_queries,
        max_text_len=cfg.max_text_len,
    )
    if args.weights:
        state = torch.load(args.weights, map_location="cpu", weights_only=False)
        state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
        model.load_state_dict(state_dict)
    model.eval()

    wrapper = _ONNXWrapper(model)
    dummy_images = torch.randn(1, 3, cfg.img_size, cfg.img_size)
    dummy_ids = torch.ones(1, cfg.max_text_len, dtype=torch.long)
    dummy_mask = torch.ones(1, cfg.max_text_len, dtype=torch.long)

    torch.onnx.export(
        wrapper,
        (dummy_images, dummy_ids, dummy_mask),
        args.output,
        opset_version=args.opset,
        input_names=["images", "input_ids", "attention_mask"],
        output_names=["pred_logits", "pred_boxes"],
        dynamic_axes={
            "images": {0: "batch"},
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "pred_logits": {0: "batch"},
            "pred_boxes": {0: "batch"},
        },
    )
    print(f"Exported ONNX model to {args.output}")

    if args.verify:
        import onnxruntime as ort

        with torch.no_grad():
            pt_logits, pt_boxes = wrapper(dummy_images, dummy_ids, dummy_mask)

        session = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
        ort_logits, ort_boxes = session.run(
            None,
            {
                "images": dummy_images.numpy(),
                "input_ids": dummy_ids.numpy(),
                "attention_mask": dummy_mask.numpy(),
            },
        )
        max_logit_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
        max_box_diff = float(np.max(np.abs(pt_boxes.numpy() - ort_boxes)))
        print(
            f"ONNX verification | max_logit_diff={max_logit_diff:.6f}, "
            f"max_box_diff={max_box_diff:.6f}"
        )


if __name__ == "__main__":
    main()
