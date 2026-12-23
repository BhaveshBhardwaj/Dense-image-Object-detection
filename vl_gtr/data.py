"""Flickr30k Entities: phrases linked to boxes."""

import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ENTITY = re.compile(r"\[/EN#(\d+)/\S+ (.+?)\]")
MAX_TOKENS = 40


@dataclass(frozen=True)
class Sample:
    image: Path
    phrase: str
    box: tuple[float, float, float, float]  # pixels: x1, y1, x2, y2


def parse_boxes(path: Path) -> dict[str, list[tuple[float, ...]]]:
    """Return the boxes of each entity. An object can carry several entity names."""
    boxes: dict[str, list[tuple[float, ...]]] = {}
    for item in ET.parse(path).getroot().findall("object"):
        box = item.find("bndbox")
        if box is None:
            continue
        corners = tuple(float(box.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax"))
        if corners[2] > corners[0] and corners[3] > corners[1]:
            for name in item.findall("name"):
                boxes.setdefault(name.text, []).append(corners)
    return boxes


def load_samples(images: Path, annotations: Path, sentences: Path) -> list[Sample]:
    """One sample per phrase, skipping plural phrases, which have several boxes."""
    samples = set()
    for sentence_file in sorted(Path(sentences).glob("*.txt")):
        annotation = Path(annotations) / f"{sentence_file.stem}.xml"
        image = Path(images) / f"{sentence_file.stem}.jpg"
        if not annotation.exists() or not image.exists():
            continue
        boxes = parse_boxes(annotation)
        for entity, phrase in ENTITY.findall(sentence_file.read_text(encoding="utf-8")):
            if len(boxes.get(entity, [])) == 1:
                samples.add(Sample(image, phrase.strip().lower(), boxes[entity][0]))
    return sorted(samples, key=lambda s: (s.image.name, s.phrase, s.box))


def split_by_image(
    samples: list[Sample], validation_share: float = 0.1, seed: int = 0
) -> tuple[list[Sample], list[Sample]]:
    """Keep every phrase about one image on the same side, so validation images are unseen."""
    images = sorted({sample.image for sample in samples})
    if len(images) < 2:
        raise ValueError("At least two images are needed to make a validation split")
    random.Random(seed).shuffle(images)
    held_out = set(images[: max(1, round(len(images) * validation_share))])
    training = [s for s in samples if s.image not in held_out]
    return training, [s for s in samples if s.image in held_out]


def image_transform(size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


class GroundingDataset(Dataset):
    def __init__(self, samples: list[Sample], size: int):
        self.samples = samples
        self.transform = image_transform(size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.image) as file:
            image = file.convert("RGB")
        x1, y1, x2, y2 = sample.box
        width, height = image.size
        box = [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
        return self.transform(image), sample.phrase, torch.tensor(box)


def make_collate(tokenizer):
    def collate(batch):
        images, phrases, boxes = zip(*batch)
        tokens = tokenizer(
            list(phrases),
            padding=True,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        )
        return (
            torch.stack(images),
            tokens["input_ids"],
            tokens["attention_mask"],
            torch.stack(boxes),
        )

    return collate
