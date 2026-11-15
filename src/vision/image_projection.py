"""Image-side projection head: frozen DINOv2 / CLIP features -> shared embedding space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HEADS = ("mlp", "linear")
FEATURES = ("both", "clip", "dino")


class ImageProjectionHead(nn.Module):
    """
    head     : "mlp"    LayerNorm -> Linear -> GELU -> Dropout -> Linear   (default, as trained so far)
               "linear" LayerNorm -> Linear                                 (fewer parameters, less overfitting)
    features : "both" (concat DINOv2 + CLIP, default) | "clip" | "dino"

    The defaults keep the original parameter names, so existing checkpoints load unchanged.
    """

    def __init__(
        self, dinov2_dim: int = 384, clip_dim: int = 512,
        embed_dim: int = 512, hidden_dim: int = 1024, dropout: float = 0.2,
        head: str = "mlp", features: str = "both",
    ) -> None:
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"vision.image_head must be one of {HEADS}, got '{head}'.")
        if features not in FEATURES:
            raise ValueError(f"vision.features must be one of {FEATURES}, got '{features}'.")
        self.features = features
        in_dim = {"both": dinov2_dim + clip_dim, "clip": clip_dim, "dino": dinov2_dim}[features]
        if head == "mlp":
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embed_dim),
            )
        else:
            self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, embed_dim))

    def forward(self, dinov2_feats: torch.Tensor, clip_feats: torch.Tensor) -> torch.Tensor:
        if self.features == "both":
            x = torch.cat([dinov2_feats, clip_feats], dim=-1)
        elif self.features == "clip":
            x = clip_feats
        else:
            x = dinov2_feats
        return F.normalize(self.net(x), p=2, dim=-1)
