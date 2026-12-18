"""Interactive Gradio web demo for VL-GTR visual grounding."""

import argparse
from typing import Any

import gradio as gr
from PIL import Image
from transformers import RobertaTokenizer

from infer import load_model
from vl_gtr.config import Config
from vl_gtr.inference import draw_grounding_boxes, ground_phrases

_CACHE: dict[str, Any] = {}


def _get_model_and_tokenizer(weights_path: str, cfg: Config):
    if "model" not in _CACHE or _CACHE.get("weights") != weights_path:
        _CACHE["tokenizer"] = RobertaTokenizer.from_pretrained(cfg.text_model_name)
        _CACHE["model"] = load_model(weights_path, cfg)
        _CACHE["weights"] = weights_path
    return _CACHE["model"], _CACHE["tokenizer"]


def predict(
    image: Image.Image | None,
    phrases_text: str,
    conf_threshold: float,
    nms_iou: float,
    weights_path: str,
):
    if image is None or not phrases_text.strip():
        return None, []

    phrases = [
        p.strip()
        for chunk in phrases_text.splitlines()
        for p in chunk.split(",")
        if p.strip()
    ]
    if not phrases:
        return image, []

    cfg = Config()
    model, tokenizer = _get_model_and_tokenizer(weights_path, cfg)
    detections = ground_phrases(
        model=model,
        tokenizer=tokenizer,
        image=image,
        phrases=phrases,
        cfg=cfg,
        conf_threshold=conf_threshold,
        nms_iou_threshold=nms_iou,
    )
    annotated = draw_grounding_boxes(image, detections)
    return annotated, detections


def build_demo(default_weights: str = "vl_gtr_best_model.pth") -> gr.Blocks:
    with gr.Blocks(title="VL-GTR Visual Grounding") as demo:
        gr.Markdown(
            "# Vision-Language Grounding Transformer (VL-GTR)\n"
            "Upload an image and enter one or more phrases (comma- or newline-separated) "
            "to localize objects in dense scenes."
        )
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="pil", label="Input Image")
                phrases_in = gr.Textbox(
                    label="Natural Language Queries",
                    placeholder="the man in the red shirt, a dog on the grass",
                    lines=2,
                )
                conf_slider = gr.Slider(
                    0.05, 0.95, value=0.5, step=0.05, label="Confidence Threshold"
                )
                nms_slider = gr.Slider(
                    0.1, 0.95, value=0.5, step=0.05, label="NMS IoU Threshold"
                )
                weights_in = gr.Textbox(
                    value=default_weights, label="Model Weights Path"
                )
                run_btn = gr.Button("Localize Objects", variant="primary")

            with gr.Column():
                image_out = gr.Image(type="pil", label="Grounded Predictions")
                json_out = gr.JSON(label="Detections")

        run_btn.click(
            fn=predict,
            inputs=[image_in, phrases_in, conf_slider, nms_slider, weights_in],
            outputs=[image_out, json_out],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Gradio demo for VL-GTR.")
    parser.add_argument("--weights", type=str, default="vl_gtr_best_model.pth")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = build_demo(default_weights=args.weights)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
