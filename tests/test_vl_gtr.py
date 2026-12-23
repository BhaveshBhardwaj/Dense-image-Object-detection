from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from vl_gtr import training
from vl_gtr.__main__ import main
from vl_gtr.data import GroundingDataset, Sample, load_samples, make_collate, split_by_image
from vl_gtr.model import GroundingTransformer, ModelConfig, position_encoding

torch.set_num_threads(1)  # faster for models this small
CONFIG = ModelConfig(
    image_size=32, hidden=32, queries=3, heads=4, encoder_layers=1, decoder_layers=1
)
COLOURS = {"red": (220, 0, 0), "blue": (0, 0, 220)}


class TinyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(4, 16)

    def forward(self, ids, mask):
        return self.words(ids)


def tokenizer(phrases, **options):
    ids = [[1, 2 if "red" in phrase else 3, 0][: 3 if "a " in phrase else 2] for phrase in phrases]
    width = max(map(len, ids))
    mask = torch.tensor([[1] * 2 + [0] * (width - 2) for _ in ids])
    return {
        "input_ids": torch.tensor([i + [0] * (width - len(i)) for i in ids]),
        "attention_mask": mask,
    }


def make_model():
    torch.manual_seed(0)
    vision = nn.Conv2d(3, 16, kernel_size=4, stride=4)
    return GroundingTransformer(vision, TinyText(), 16, 16, CONFIG)


def write_dataset(root: Path, count: int):
    """Each image has a red and a blue square, in opposite random halves."""
    generator = torch.Generator().manual_seed(1)
    for folder in ("images", "annotations", "sentences"):
        (root / folder).mkdir()
    for i in range(count):
        image, objects = Image.new("RGB", (64, 64), "white"), ""
        left = ["red", "blue"] if torch.rand(1, generator=generator) < 0.5 else ["blue", "red"]
        for column, colour in enumerate(left):
            x = column * 32 + int(torch.randint(0, 12, (1,), generator=generator))
            y = int(torch.randint(0, 44, (1,), generator=generator))
            image.paste(COLOURS[colour], (x, y, x + 20, y + 20))
            objects += (
                f"<object><name>{1 if colour == 'red' else 2}</name><bndbox><xmin>{x}</xmin>"
                f"<ymin>{y}</ymin><xmax>{x + 20}</xmax><ymax>{y + 20}</ymax></bndbox></object>"
            )
        image.save(root / "images" / f"{i}.jpg", quality=95)
        (root / "annotations" / f"{i}.xml").write_text(f"<annotation>{objects}</annotation>")
        text = (
            "[/EN#1/other Red square] by [/EN#2/other/scene a blue square] and [/EN#9/people us] ."
        )
        (root / "sentences" / f"{i}.txt").write_text(f"{text}\n{text}\n")
    return load_samples(root / "images", root / "annotations", root / "sentences")


def test_samples_are_parsed_once_each(tmp_path):
    samples = write_dataset(tmp_path, 2)
    assert [s.phrase for s in samples] == ["a blue square", "red square"] * 2
    training_part, validation = split_by_image(samples)
    assert not {s.image for s in training_part} & {s.image for s in validation}
    assert len(training_part) == len(validation) == 2


def test_one_image_cannot_be_split():
    with pytest.raises(ValueError):
        split_by_image([Sample(Path("a.jpg"), "x", (0, 0, 1, 1))])


def test_positions_are_distinct_for_any_grid():
    encoding = position_encoding(37, 37, 256)
    assert encoding.shape == (1369, 256)
    distances = torch.cdist(encoding, encoding) + torch.eye(1369) * 1e6
    assert distances.min() > 0.05


def test_padding_does_not_change_the_answer():
    model, image = make_model().eval(), torch.rand(1, 3, 32, 32)
    short = model(image, torch.tensor([[1, 2]]), torch.tensor([[1, 1]]))
    padded = model(image, torch.tensor([[1, 2, 0]]), torch.tensor([[1, 1, 0]]))
    assert torch.allclose(short[1], padded[1], atol=1e-5)


def test_loss_prefers_the_right_box():
    target = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]]])
    right = torch.tensor([[[-5.0, 5.0], [5.0, -5.0]]])
    assert training.grounding_loss(right, boxes, target) < 0.01
    assert training.grounding_loss(-right, boxes, target) > 1


def test_freezing_then_fine_tuning(tmp_path):
    samples = write_dataset(tmp_path, 4)
    loader = DataLoader(GroundingDataset(samples, 32), 4, collate_fn=make_collate(tokenizer))
    model = make_model()
    before = model.vision.weight.clone()
    training.fit(model, loader, loader, tmp_path / "m.pt", "cpu", 1, 0, lambda line: None)
    assert torch.equal(model.vision.weight, before)
    training.fit(model, loader, loader, tmp_path / "m.pt", "cpu", 0, 1, lambda line: None)
    assert not torch.equal(model.vision.weight, before)
    assert set(torch.load(tmp_path / "m.pt", weights_only=True)) == {"config", "weights"}


def test_it_learns_where_the_described_square_is(tmp_path):
    """Needs both the phrase and the position: each image holds both colours."""
    samples = write_dataset(tmp_path, 16)
    torch.manual_seed(0)
    batch = next(
        iter(DataLoader(GroundingDataset(samples, 32), 32, collate_fn=make_collate(tokenizer)))
    )
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        optimizer.zero_grad()
        training.grounding_loss(*model(*batch[:3]), batch[3]).backward()
        optimizer.step()
    # A model that ignored the phrase could not get more than half right.
    assert training.evaluate(model, [batch], "cpu")["accuracy"] > 0.8


def test_missing_files_are_explained(tmp_path, capsys):
    model = ["--model", str(tmp_path / "none.pt")]
    assert main([*model, "predict", "a.jpg", "a dog"]) == 1
    assert "Train a model first" in capsys.readouterr().err
    empty = [f"--{name}={tmp_path}" for name in ("images", "annotations", "sentences")]
    assert main([*model, "train", *empty]) == 1
