"""Vision-Language Grounding Transformer (VL-GTR) model definition."""

import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel


class PositionEmbeddingSine2D(nn.Module):
    """2D sinusoidal positional encoding for spatial feature maps."""

    def __init__(
        self,
        num_pos_feats: int = 128,
        temperature: float = 10000.0,
        normalize: bool = True,
        scale: float = 2 * math.pi,
    ) -> None:
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale

    def forward(self, bsz: int, height: int, width: int, device: torch.device) -> torch.Tensor:
        not_mask = torch.ones((bsz, height, width), dtype=torch.float32, device=device)
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class MLP(nn.Module):
    """Multi-layer perceptron used for bounding box regression."""

    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int
    ) -> None:
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class VL_GTR(nn.Module):
    """DETR-inspired vision-language grounding model with cross-modal encoder."""

    def __init__(
        self,
        vision_model_name: str,
        text_model_name: str,
        hidden_dim: int,
        num_queries: int,
        max_text_len: int = 40,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim

        self.vision_backbone = timm.create_model(
            vision_model_name, pretrained=True, features_only=True
        )
        self.vision_channels = self.vision_backbone.feature_info.channels()[-1]

        self.text_model = RobertaModel.from_pretrained(text_model_name)
        text_feat_dim = self.text_model.config.hidden_size

        self.input_proj = nn.Conv2d(self.vision_channels, hidden_dim, kernel_size=1)
        self.text_proj = nn.Linear(text_feat_dim, hidden_dim)

        self.pos_encoding_2d = PositionEmbeddingSine2D(num_pos_feats=hidden_dim // 2)
        self.text_pos_embed = nn.Embedding(max_text_len, hidden_dim)
        self.modality_embed = nn.Embedding(2, hidden_dim)

        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            dim_feedforward=2048,
            dropout=0.1,
        )

        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.bbox_head = MLP(hidden_dim, hidden_dim, 4, num_layers=3)
        self.class_head = nn.Linear(hidden_dim, 2)

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        vision_features = self.vision_backbone(images)[-1]
        proj_vision = self.input_proj(vision_features)

        bsz, _, height, width = proj_vision.shape
        pos_2d = self.pos_encoding_2d(bsz, height, width, proj_vision.device)

        flat_vision = proj_vision.flatten(2).permute(2, 0, 1)  # (H*W, B, C)
        flat_pos = pos_2d.flatten(2).permute(2, 0, 1)
        vision_mod = self.modality_embed.weight[0].view(1, 1, -1)
        vision_tokens = flat_vision + flat_pos + vision_mod

        text_output = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        seq_len = input_ids.shape[1]
        proj_text = self.text_proj(text_output.last_hidden_state).permute(1, 0, 2)
        text_pos = self.text_pos_embed.weight[:seq_len].unsqueeze(1)
        text_mod = self.modality_embed.weight[1].view(1, 1, -1)
        text_tokens = proj_text + text_pos + text_mod

        src = torch.cat([text_tokens, vision_tokens], dim=0)
        vision_pad = torch.zeros(
            (bsz, height * width), dtype=torch.bool, device=images.device
        )
        text_pad = attention_mask == 0
        key_padding_mask = torch.cat([text_pad, vision_pad], dim=1)

        memory = self.transformer.encoder(src, src_key_padding_mask=key_padding_mask)
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bsz, 1)
        hs = self.transformer.decoder(
            query_embed, memory, memory_key_padding_mask=key_padding_mask
        )
        hs = hs.permute(1, 0, 2)

        return {
            "pred_logits": self.class_head(hs),
            "pred_boxes": self.bbox_head(hs).sigmoid(),
        }
