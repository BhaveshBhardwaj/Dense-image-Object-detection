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
from tqdm import tqdm

from vl_gtr.utils import box_xyxy_to_cxcywh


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


class FlickrGroundingDataset(Dataset):
    """PyTorch Dataset for phrase-to-bounding-box grounding."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        tokenizer: Any,
        transform: Any,
        max_text_len: int = 40,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_text_len = max_text_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        image_path = sample["image_path"]
        phrase = sample["phrase"]
        bbox = torch.tensor(sample["bbox"], dtype=torch.float32)

        try:
            image = Image.open(image_path).convert("RGB")
            original_w, original_h = image.size
        except (OSError, FileNotFoundError):
            return self.__getitem__((idx + 1) % len(self))

        bbox[0] /= original_w
        bbox[2] /= original_w
        bbox[1] /= original_h
        bbox[3] /= original_h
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
