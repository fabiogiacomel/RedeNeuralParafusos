"""
Arquiteturas de Redes Neurais: ScrewClassifierNet e ScrewPoseAndClassNet (Multi-Task).
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset_generator import CLASS_NAMES, IDX_TO_CLASS


class ScrewPoseAndClassNet(nn.Module):
    """
    Rede Neural Multi-Tarefa Híbrida para Classificação e Estimação de Pose 2D.
    
    Executa simultaneamente:
    1. Classificação em 5 Classes (Head 1: Logits)
    2. Regressão de Pose 2D (Head 2: [sin(theta), cos(theta), dx_subpixel, dy_subpixel])
    
    Total de Parâmetros: < 50.000 (latência < 0.5ms em CPU).
    """

    def __init__(self, num_classes: int = 5, feature_dim: int = 5):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim

        # --- Ramo 1: CNN Compartilhado (Visão) ---
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 32x32 -> 16x16
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 16x16 -> 8x8
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2))          # 8x8 -> 2x2
        )
        self.cnn_fc = nn.Sequential(
            nn.Linear(64 * 2 * 2, 64),
            nn.ReLU(inplace=True)
        )

        # --- Ramo 2: MLP Compartilhado (Geometria 5-d) ---
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True)
        )

        # --- Fusão Compartilhada ---
        fusion_dim = 64 + 32  # 96
        self.shared_fusion = nn.Sequential(
            nn.Dropout(p=0.20),
            nn.Linear(fusion_dim, 48),
            nn.ReLU(inplace=True)
        )

        # --- Head 1: Classificação (5 classes) ---
        self.cls_head = nn.Linear(48, num_classes)

        # --- Head 2: Pose 2D (sin, cos, dx, dy) ---
        self.pose_head = nn.Sequential(
            nn.Linear(48, 24),
            nn.ReLU(inplace=True),
            nn.Linear(24, 4)
        )

    def forward(self, patch: torch.Tensor, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass multi-tarefa.
        
        Args:
            patch: Tensor de imagem (B, 1, 32, 32) float32 [0.0, 1.0].
            features: Tensor de características geométricas (B, 5) float32 normalizado.
            
        Returns:
            Tuple[logits, pose_4d]:
            logits: (B, num_classes)
            pose_4d: (B, 4) -> [sin(theta), cos(theta), dx, dy]
        """
        # Extração visual
        x_vis = self.conv_block1(patch)
        x_vis = self.conv_block2(x_vis)
        x_vis = self.conv_block3(x_vis)
        x_vis = x_vis.flatten(start_dim=1)
        emb_vis = self.cnn_fc(x_vis)  # (B, 64)

        # Extração geométrica
        emb_geo = self.mlp(features)  # (B, 32)

        # Fusão e representação compartilhada
        emb_fused = torch.cat([emb_vis, emb_geo], dim=1)  # (B, 96)
        shared_rep = self.shared_fusion(emb_fused)        # (B, 48)

        # Saídas multi-tarefa
        logits = self.cls_head(shared_rep)                # (B, 5)
        pose_4d = self.pose_head(shared_rep)              # (B, 4)

        return logits, pose_4d

    def count_parameters(self) -> int:
        """Retorna o número total de parâmetros treináveis."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Alias e construtores
ScrewClassifierNet = ScrewPoseAndClassNet


def create_model(num_classes: int = 5, feature_dim: int = 5) -> ScrewPoseAndClassNet:
    """Instancia o modelo multi-tarefa ScrewPoseAndClassNet."""
    return ScrewPoseAndClassNet(num_classes=num_classes, feature_dim=feature_dim)
