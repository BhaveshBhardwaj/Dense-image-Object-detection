"""Command line: python -m vl_gtr train ... | python -m vl_gtr predict image.jpg "a red ball"."""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from .data import GroundingDataset, image_transform, load_samples, make_collate, split_by_image
from .model import ModelConfig, build_model
from .training import corners, fit, load

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def train(args) -> None:
    samples = load_samples(args.images, args.annotations, args.sentences)
    if not samples:
        raise FileNotFoundError("No samples found. Check the three dataset folders.")
    training, validation = split_by_image(samples)
    training = training[: args.limit] if args.limit else training
    print(f"{len(training)} training and {len(validation)} validation phrases, on {DEVICE}")
    config = ModelConfig()
    collate = make_collate(get_tokenizer(config.text_model))

    def loader(part, shuffle):
        return DataLoader(
            GroundingDataset(part, config.image_size),
            args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            collate_fn=collate,
        )

    best = fit(
        build_model(config),
        loader(training, True),
        loader(validation, False),
        args.model,
        DEVICE,
        args.head_epochs,
        args.fine_tune_epochs,
    )
    print(f"Saved {args.model}: Acc@0.5 {best['accuracy']:.3f}")


def predict(args) -> None:
    if not args.model.exists():
        raise FileNotFoundError(f"{args.model} not found. Train a model first.")
    model = load(args.model, DEVICE)
    with Image.open(args.image) as file:
        image = file.convert("RGB")
    tokens = get_tokenizer(model.config.text_model)([args.phrase.lower()], return_tensors="pt")
    pixels = image_transform(model.config.image_size)(image)[None]
    boxes, scores = model.predict(
        pixels.to(DEVICE), tokens["input_ids"].to(DEVICE), tokens["attention_mask"].to(DEVICE)
    )
    scale = torch.tensor([image.width, image.height] * 2)
    box = [round(v) for v in (corners(boxes.cpu())[0].clamp(0, 1) * scale).tolist()]
    ImageDraw.Draw(image).rectangle(box, outline="red", width=3)
    image.save(args.output)
    print(f"box {box}  score {scores[0]:.2f}  saved {args.output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vl_gtr", description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/vl_gtr.pt"))
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("train", help="train on Flickr30k Entities")
    command.add_argument("--images", type=Path, required=True)
    command.add_argument("--annotations", type=Path, required=True)
    command.add_argument("--sentences", type=Path, required=True)
    command.add_argument("--batch-size", type=int, default=32)
    command.add_argument("--workers", type=int, default=2)
    command.add_argument("--head-epochs", type=int, default=5)
    command.add_argument("--fine-tune-epochs", type=int, default=5)
    command.add_argument("--limit", type=int, help="use only this many training phrases")
    command.set_defaults(run=train)

    command = commands.add_parser("predict", help="draw the box for a phrase")
    command.add_argument("image", type=Path)
    command.add_argument("phrase")
    command.add_argument("--output", type=Path, default=Path("prediction.png"))
    command.set_defaults(run=predict)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
