"""Vision-Language Grounding Transformer (VL-GTR) model definition."""

import timm
import torch
import torch.nn as nn
from transformers import RobertaModel


class VL_GTR(nn.Module):
    """DETR-inspired vision-language grounding model."""

    def __init__(
        self,
        vision_model_name: str,
        text_model_name: str,
        hidden_dim: int,
        num_queries: int,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries

        self.vision_backbone = timm.create_model(
            vision_model_name, pretrained=True, features_only=True
        )
        self.vision_channels = self.vision_backbone.feature_info.channels()[-1]

        self.text_model = RobertaModel.from_pretrained(text_model_name)
        text_feat_dim = self.text_model.config.hidden_size

        self.input_proj = nn.Conv2d(self.vision_channels, hidden_dim, kernel_size=1)
        self.text_proj = nn.Linear(text_feat_dim, hidden_dim)

        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            dim_feedforward=2048,
            dropout=0.1,
        )

        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.bbox_head = nn.Linear(hidden_dim, 4)
        self.class_head = nn.Linear(hidden_dim, 2)
        self.positional_encoding = nn.Parameter(torch.randn(1, 197, hidden_dim))

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        vision_features = self.vision_backbone(images)[-1]
        proj_vision_features = self.input_proj(vision_features)

        bsz = proj_vision_features.shape[0]
        flat_vision_features = proj_vision_features.flatten(2).permute(2, 0, 1)

        text_output = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        text_cls_embedding = text_output.last_hidden_state[:, 0, :]
        proj_text = self.text_proj(text_cls_embedding).unsqueeze(0)

        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bsz, 1)
        memory = torch.cat([proj_text, flat_vision_features], dim=0)

        hs = self.transformer.decoder(query_embed, memory, memory_key_padding_mask=None)
        hs = hs.permute(1, 0, 2)

        return {
            "pred_logits": self.class_head(hs),
            "pred_boxes": self.bbox_head(hs).sigmoid(),
        }
