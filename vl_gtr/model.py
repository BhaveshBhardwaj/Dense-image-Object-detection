"""The Vision-Language Grounding Transformer."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

VISION_MODEL = "vit_small_patch14_reg4_dinov2.lvd142m"
TEXT_MODEL = "roberta-base"


@dataclass
class ModelConfig:
    vision_model: str = VISION_MODEL
    text_model: str = TEXT_MODEL
    image_size: int = 518
    hidden: int = 256
    queries: int = 10
    heads: int = 8
    encoder_layers: int = 3
    decoder_layers: int = 6

    def to_dict(self) -> dict:
        return asdict(self)


def position_encoding(height: int, width: int, channels: int) -> torch.Tensor:
    """2D sine encoding of shape (height * width, channels). Works for any grid size."""
    if channels % 4:
        raise ValueError("channels must be divisible by 4")
    quarter = channels // 4
    frequencies = torch.exp(-math.log(10000) * torch.arange(quarter) / quarter)
    # Positions run from 0 to 2*pi, whatever the size of the grid.
    rows = (torch.arange(height) + 0.5)[:, None] / height * 2 * math.pi
    columns = (torch.arange(width) + 0.5)[:, None] / width * 2 * math.pi
    scale = 100 * frequencies
    y = torch.cat([(rows * scale).sin(), (rows * scale).cos()], dim=1)
    x = torch.cat([(columns * scale).sin(), (columns * scale).cos()], dim=1)
    grid = torch.cat(
        [y[:, None].expand(height, width, -1), x[None].expand(height, width, -1)], dim=2
    )
    return grid.flatten(0, 1)


class GroundingTransformer(nn.Module):
    """Predicts `queries` candidate boxes for a phrase, each with an object / no-object score.

    `vision(images)` must return a (batch, channels, height, width) map, and `text(ids, mask)` a
    (batch, tokens, channels) tensor.
    """

    def __init__(
        self,
        vision: nn.Module,
        text: nn.Module,
        vision_channels: int,
        text_channels: int,
        config: ModelConfig,
    ):
        super().__init__()
        self.vision, self.text, self.config = vision, text, config
        hidden = config.hidden
        self.project_image = nn.Sequential(nn.Linear(vision_channels, hidden), nn.LayerNorm(hidden))
        self.project_text = nn.Sequential(nn.Linear(text_channels, hidden), nn.LayerNorm(hidden))
        self.kind = nn.Embedding(2, hidden)  # marks memory entries as image or text

        def options():
            return {
                "d_model": hidden,
                "nhead": config.heads,
                "dim_feedforward": hidden * 4,
                "batch_first": True,
                "norm_first": True,
            }

        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**options()),
            config.encoder_layers,
            nn.LayerNorm(hidden),
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(**options()), config.decoder_layers, nn.LayerNorm(hidden)
        )
        self.queries = nn.Embedding(config.queries, hidden)
        self.class_head = nn.Linear(hidden, 2)  # 0: no object, 1: object
        self.box_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 4),
        )  # fmt: skip

    def backbone_parameters(self) -> list[nn.Parameter]:
        return [*self.vision.parameters(), *self.text.parameters()]

    def head_parameters(self) -> list[nn.Parameter]:
        backbone = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in backbone]

    def forward(
        self, images: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return logits (batch, queries, 2) and boxes (batch, queries, 4) as cx, cy, w, h."""
        features = self.vision(images)
        _, _, height, width = features.shape
        positions = position_encoding(height, width, self.config.hidden).to(images.device)
        image = self.project_image(features.flatten(2).transpose(1, 2))
        image = image + positions + self.kind.weight[0]
        text = self.project_text(self.text(ids, mask)) + self.kind.weight[1]

        ignored = torch.cat(
            [mask == 0, torch.zeros(image.shape[:2], dtype=torch.bool, device=mask.device)], dim=1
        )
        memory = self.encoder(torch.cat([text, image], dim=1), src_key_padding_mask=ignored)
        queries = self.queries.weight.expand(len(images), -1, -1)
        output = self.decoder(queries, memory, memory_key_padding_mask=ignored)
        return self.class_head(output), self.box_head(output).sigmoid()

    @torch.no_grad()
    def predict(
        self, images: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the best box (cx, cy, w, h) and its score for each image."""
        logits, boxes = self(images, ids, mask)
        scores, best = logits.softmax(-1)[..., 1].max(dim=1)
        return boxes[torch.arange(len(boxes)), best], scores


class TimmVision(nn.Module):
    def __init__(self, name: str, image_size: int, pretrained: bool):
        super().__init__()
        import timm

        self.model = timm.create_model(
            name, pretrained=pretrained, features_only=True, out_indices=[-1], img_size=image_size
        )
        self.channels = self.model.feature_info.channels()[-1]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images)[-1]


class HuggingFaceText(nn.Module):
    def __init__(self, name: str, pretrained: bool):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if pretrained:
            self.model = AutoModel.from_pretrained(name)
        else:
            self.model = AutoModel.from_config(AutoConfig.from_pretrained(name))
        self.channels = self.model.config.hidden_size

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=ids, attention_mask=mask).last_hidden_state


def build_model(config: ModelConfig, pretrained: bool = True) -> GroundingTransformer:
    vision = TimmVision(config.vision_model, config.image_size, pretrained)
    text = HuggingFaceText(config.text_model, pretrained)
    return GroundingTransformer(vision, text, vision.channels, text.channels, config)
