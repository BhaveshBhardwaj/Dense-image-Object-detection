"""Flickr30k Entities dataset parsing and PyTorch Dataset."""

import glob
import os
import random
import re
import xml.etree.ElementTree as ET
from typing import Any

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from tqdm import tqdm

from vl_gtr.utils import box_xyxy_to_cxcywh

_DIRECTIONAL_WORDS = frozenset({"left", "right"})


def parse_flickr_entities(
    annotations_dir: str,
    sentences_dir: str,
    image_dir: str,
    num_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Parse Flickr30k Entities XML annotations and sentence phrase tags."""
    all_samples: list[dict[str, Any]] = []
    sentence_files = sorted(glob.glob(os.path.join(sentences_dir, "*.txt")))

    for sent_file_path in tqdm(sentence_files, desc="Parsing Files"):
        img_name = os.path.basename(sent_file_path).replace(".txt", ".jpg")
        xml_path = os.path.join(annotations_dir, img_name.replace(".jpg", ".xml"))

        if not os.path.exists(xml_path):
            continue

        tree = ET.parse(xml_path)
        root = tree.getroot()
        id_to_bbox: dict[str, list[list[int]]] = {}
        for obj in root.findall("object"):
            entity_id = obj.find("name").text
            box = obj.find("bndbox")
            if box is not None and entity_id is not None:
                bbox = [
                    int(box.find("xmin").text),
                    int(box.find("ymin").text),
                    int(box.find("xmax").text),
                    int(box.find("ymax").text),
                ]
                id_to_bbox.setdefault(entity_id, []).append(bbox)

        with open(sent_file_path, "r", encoding="utf-8", errors="ignore") as f:
            for sentence in f:
                entities = re.findall(r"\[/EN#(\d+)/[^ ]+ (.+?)\]", sentence)
                for entity_id, phrase in entities:
                    if entity_id in id_to_bbox:
                        for box in id_to_bbox[entity_id]:
                            all_samples.append(
                                {
                                    "image_id": img_name,
                                    "image_path": os.path.join(image_dir, img_name),
                                    "phrase": phrase.strip().lower(),
                                    "bbox": box,
                                }
                            )

    random.shuffle(all_samples)
    if num_samples:
        return all_samples[:num_samples]
    return all_samples


def split_samples_by_image(
    samples: list[dict[str, Any]],
    train_split: float = 0.9,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split samples by image_id so no image appears in both train and val."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        grouped.setdefault(sample["image_id"], []).append(sample)

    image_ids = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(image_ids)

    split_idx = int(len(image_ids) * train_split)
    train_ids = set(image_ids[:split_idx])

    train_samples: list[dict[str, Any]] = []
    val_samples: list[dict[str, Any]] = []
    for img_id, img_samples in grouped.items():
        if img_id in train_ids:
            train_samples.extend(img_samples)
        else:
            val_samples.extend(img_samples)

    rng.shuffle(train_samples)
    return train_samples, val_samples


class BboxAugmenter:
    """Bounding-box-aware training augmentations for visual grounding."""

    def __init__(self, flip_prob: float = 0.5, crop_prob: float = 0.5) -> None:
        self.flip_prob = flip_prob
        self.crop_prob = crop_prob
        self.color_jitter = T.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
        )

    def __call__(
        self, image: Image.Image, bbox_xyxy: list[float], phrase: str
    ) -> tuple[Image.Image, list[float]]:
        w, h = image.size
        x0, y0, x1, y1 = bbox_xyxy

        image = self.color_jitter(image)

        words = set(re.findall(r"[a-z]+", phrase.lower()))
        if not (words & _DIRECTIONAL_WORDS) and random.random() < self.flip_prob:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            x0, x1 = w - x1, w - x0

        if random.random() < self.crop_prob and x1 > x0 and y1 > y0:
            crop_x0 = random.uniform(0, max(0.0, x0 * 0.8))
            crop_y0 = random.uniform(0, max(0.0, y0 * 0.8))
            crop_x1 = random.uniform(min(float(w), x1 + (w - x1) * 0.2), float(w))
            crop_y1 = random.uniform(min(float(h), y1 + (h - y1) * 0.2), float(h))
            if crop_x1 - crop_x0 >= 32 and crop_y1 - crop_y0 >= 32:
                image = image.crop((crop_x0, crop_y0, crop_x1, crop_y1))
                x0 = max(0.0, x0 - crop_x0)
                y0 = max(0.0, y0 - crop_y0)
                x1 = min(crop_x1 - crop_x0, x1 - crop_x0)
                y1 = min(crop_y1 - crop_y0, y1 - crop_y0)

        return image, [x0, y0, x1, y1]


class FlickrGroundingDataset(Dataset):
    """PyTorch Dataset for phrase-to-bounding-box grounding."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        tokenizer: Any,
        transform: Any,
        max_text_len: int = 40,
        is_train: bool = False,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_text_len = max_text_len
        self.augmenter = BboxAugmenter() if is_train else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        image_path = sample["image_path"]
        phrase = sample["phrase"]
        raw_bbox = [float(v) for v in sample["bbox"]]

        try:
            image = Image.open(image_path).convert("RGB")
        except (OSError, FileNotFoundError):
            return self.__getitem__((idx + 1) % len(self))

        if self.augmenter is not None:
            image, raw_bbox = self.augmenter(image, raw_bbox, phrase)

        original_w, original_h = image.size
        bbox = torch.tensor(raw_bbox, dtype=torch.float32)

        bbox[0] = (bbox[0] / original_w).clamp(0.0, 1.0)
        bbox[2] = (bbox[2] / original_w).clamp(0.0, 1.0)
        bbox[1] = (bbox[1] / original_h).clamp(0.0, 1.0)
        bbox[3] = (bbox[3] / original_h).clamp(0.0, 1.0)
        bbox = box_xyxy_to_cxcywh(bbox)

        processed_image = self.transform(image)
        tokenized_text = self.tokenizer(
            phrase,
            padding="max_length",
            max_length=self.max_text_len,
            truncation=True,
            return_tensors="pt",
        )

        target = {
            "boxes": bbox.unsqueeze(0),
            "labels": torch.tensor([1], dtype=torch.long),
        }

        return {
            "image": processed_image,
            "input_ids": tokenized_text["input_ids"].squeeze(0),
            "attention_mask": tokenized_text["attention_mask"].squeeze(0),
            "target": target,
        }


def custom_collate_fn(batch: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Collate function keeping variable-length target dicts as a list."""
    valid = [item for item in batch if item is not None]
    return {
        "image": torch.stack([item["image"] for item in valid]),
        "input_ids": torch.stack([item["input_ids"] for item in valid]),
        "attention_mask": torch.stack([item["attention_mask"] for item in valid]),
        "target": [item["target"] for item in valid],
    }
