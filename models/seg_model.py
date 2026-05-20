"""
seg_model.py — Lightweight 3D U-Net for TRUS prostate segmentation.

Purpose: Generate predicted prostate masks for test-time IO Dice/Boundary losses,
avoiding data leakage from using GT fixed_mask (which == us_labels ch0).

Architecture: MONAI BasicUNet with depth=3, ~0.4M params.
Input: single-channel TRUS image (128×128×64)
Output: single-channel prostate mask (128×128×64)
"""

import torch
import torch.nn as nn
from monai.networks.nets import BasicUNet


class TRUSSegModel(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=(32, 32, 64, 128, 256, 32)):
        super().__init__()
        self.net = BasicUNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            features=features,
            act="RELU",
            norm="BATCH",
        )

    def forward(self, x):
        return self.net(x)

    def predict(self, x, threshold=0.5):
        with torch.no_grad():
            logits = self.forward(x)
            return (torch.sigmoid(logits) > threshold).float()
