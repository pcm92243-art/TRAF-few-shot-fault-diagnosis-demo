from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyCNNBackbone(nn.Module):
    """Lightweight backbone used for the public demo.

    The manuscript version may use stronger backbones and heterogeneous
    pretrained initialization. This demo keeps the dependency and runtime small.
    """

    def __init__(self, in_channels: int = 1, feature_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(64, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x).flatten(1)
        z = self.proj(z)
        return F.normalize(z, dim=-1)


class TaskGuidedBranchFusion(nn.Module):
    """Support-set-driven branch fusion.

    It estimates episode-level branch weights from compactness/separation
    statistics computed on support embeddings.
    """

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.weight_predictor = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )

    @staticmethod
    def _branch_stats(features: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        classes = torch.unique(labels)
        prototypes = []
        intra_terms = []
        for cls in classes:
            cls_feat = features[labels == cls]
            proto = cls_feat.mean(dim=0)
            prototypes.append(proto)
            intra_terms.append(((cls_feat - proto) ** 2).sum(dim=1).mean())
        prototypes = torch.stack(prototypes)
        intra = torch.stack(intra_terms).mean()

        if len(classes) <= 1:
            inter = torch.zeros_like(intra)
        else:
            dist = torch.cdist(prototypes, prototypes, p=2).pow(2)
            mask = ~torch.eye(len(classes), dtype=torch.bool, device=features.device)
            inter = dist[mask].mean()
        return intra, inter

    def forward(
        self,
        branch_features: Dict[str, torch.Tensor],
        support_branch_features: Dict[str, torch.Tensor],
        support_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stats = []
        for key in ["time", "time_frequency", "frequency"]:
            intra, inter = self._branch_stats(support_branch_features[key], support_y)
            stats.extend([intra, inter])
        phi = torch.stack(stats).unsqueeze(0)
        alpha = torch.softmax(self.weight_predictor(phi), dim=-1).squeeze(0)
        fused = (
            alpha[0] * branch_features["time"]
            + alpha[1] * branch_features["time_frequency"]
            + alpha[2] * branch_features["frequency"]
        )
        return fused, alpha


class ResidualFeatureCalibration(nn.Module):
    """Lightweight residual adaptation in the fused feature space."""

    def __init__(self, feature_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = self.adapter(h)
        calibrated = F.normalize(h + residual, dim=-1)
        residual_reg = residual.pow(2).mean()
        return calibrated, residual_reg


class TRAFDemoModel(nn.Module):
    """Simplified TRAF-style model for public GitHub demo."""

    def __init__(self, in_channels: int = 1, feature_dim: int = 64, residual_hidden_dim: int = 128):
        super().__init__()
        self.time_branch = TinyCNNBackbone(in_channels, feature_dim)
        self.tf_branch = TinyCNNBackbone(in_channels, feature_dim)
        self.freq_branch = TinyCNNBackbone(in_channels, feature_dim)
        self.fusion = TaskGuidedBranchFusion()
        self.calibration = ResidualFeatureCalibration(feature_dim, residual_hidden_dim)

    def encode_branches(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: [B, 3, 1, H, W]
        return {
            "time": self.time_branch(x[:, 0]),
            "time_frequency": self.tf_branch(x[:, 1]),
            "frequency": self.freq_branch(x[:, 2]),
        }

    def fuse_and_calibrate(
        self,
        x: torch.Tensor,
        support_branch_features: Dict[str, torch.Tensor],
        support_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        branch_features = self.encode_branches(x)
        fused, alpha = self.fusion(branch_features, support_branch_features, support_y)
        calibrated, residual_reg = self.calibration(fused)
        return calibrated, alpha, residual_reg


def prototype_logits(
    support_features: torch.Tensor,
    support_y: torch.Tensor,
    query_features: torch.Tensor,
) -> torch.Tensor:
    classes = torch.unique(support_y)
    prototypes = []
    for cls in classes:
        prototypes.append(support_features[support_y == cls].mean(dim=0))
    prototypes = torch.stack(prototypes)
    dist = torch.cdist(query_features, prototypes, p=2).pow(2)
    return -dist
