"""
coarse_to_fine_v2.py
====================
Simplified Coarse-to-Fine: Add refinement MLP on top of base predictor outputs.

Instead of extracting local patches (which requires re-computing features),
we add a lightweight MLP that takes the coarse heatmap features and refines
the landmark positions.

This is simpler and more efficient.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

from .landmark_predictor import LandmarkPredictor


class LandmarkRefinerMLP(nn.Module):
    """
    Refines landmark positions using heatmap features.

    Input:
        - heatmap: (B, 32, 32, 16) heatmap for one landmark
        - coarse_pos: (B, 3) coarse position in voxels

    Output:
        - refined_pos: (B, 3) refined position in voxels
    """

    def __init__(self, heatmap_size=(32, 32, 16)):
        super().__init__()
        self.heatmap_size = heatmap_size

        # Lightweight 3D CNN to extract features from heatmap
        self.feat_extractor = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),  # (B, 8, 1, 1, 1)
        )

        # MLP to predict offset from coarse position
        self.offset_mlp = nn.Sequential(
            nn.Linear(8 + 3, 32),  # heatmap features + coarse position
            nn.ReLU(inplace=True),
            nn.Linear(32, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 3),  # (dx, dy, dz) offset in voxels
        )

        # Initialize last layer near zero → initial prediction ≈ coarse
        nn.init.zeros_(self.offset_mlp[-1].weight)
        nn.init.zeros_(self.offset_mlp[-1].bias)

    def forward(self, heatmap: torch.Tensor, coarse_pos: torch.Tensor) -> torch.Tensor:
        """
        Args:
            heatmap: (B, 32, 32, 16) heatmap
            coarse_pos: (B, 3) coarse position in voxels

        Returns:
            refined_pos: (B, 3) refined position in voxels
        """
        # Extract features from heatmap
        heatmap = heatmap.unsqueeze(1)  # (B, 1, 32, 32, 16)
        feat = self.feat_extractor(heatmap)  # (B, 8, 1, 1, 1)
        feat = feat.view(feat.size(0), -1)  # (B, 8)

        # Concatenate with coarse position
        combined = torch.cat([feat, coarse_pos], dim=1)  # (B, 11)

        # Predict offset
        offset = self.offset_mlp(combined)  # (B, 3)

        # Add offset to coarse position
        refined_pos = coarse_pos + offset

        return refined_pos


class CoarseToFineLandmarkPredictorV2(nn.Module):
    """
    Simplified Coarse-to-Fine wrapper.

    Uses heatmap features from base predictor to refine landmark positions.
    Much simpler than V1 (no local patch extraction needed).

    Args:
        base_predictor: Pre-trained LandmarkPredictor
        freeze_base: Whether to freeze base predictor weights
    """

    def __init__(self,
                 base_predictor: LandmarkPredictor,
                 freeze_base: bool = True):
        super().__init__()

        self.base_predictor = base_predictor
        self.n_landmarks = base_predictor.n_landmarks

        # Freeze base predictor if requested
        if freeze_base:
            for param in self.base_predictor.parameters():
                param.requires_grad = False

        # Refiners for each modality
        self.refiner_mri = LandmarkRefinerMLP()
        self.refiner_trus = LandmarkRefinerMLP()

    def forward(self,
                new_mri: torch.Tensor,
                new_trus: torch.Tensor,
                atlas_mri: torch.Tensor,
                atlas_lm_mri: torch.Tensor,
                atlas_mask: Optional[torch.Tensor] = None,
                patient_mask: Optional[torch.Tensor] = None,
                dino_mri: Optional[torch.Tensor] = None,
                dino_trus: Optional[torch.Tensor] = None,
                dino_atlas: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass with coarse-to-fine refinement.
        """
        # Stage 1: Coarse prediction
        with torch.set_grad_enabled(self.training and not hasattr(self, '_freeze_base_flag')):
            base_out = self.base_predictor(
                new_mri, new_trus, atlas_mri, atlas_lm_mri,
                atlas_mask, patient_mask,
                dino_mri, dino_trus, dino_atlas
            )

        # Use ICL-refined landmarks as starting point (not raw cross-correlation output)
        coarse_mri = base_out.get('lm_mri', base_out['coarse_mri'])  # (B, N_lm, 3)
        coarse_trus = base_out.get('lm_trus', base_out['coarse_trus'])  # (B, N_lm, 3)
        heatmaps_mri = base_out.get('heatmaps_mri')  # (B, N_lm, 32, 32, 16)
        heatmaps_trus = base_out.get('heatmaps_trus')  # (B, N_lm, 32, 32, 16)

        # Stage 2: Refine each landmark using its heatmap
        B, N_lm, _ = coarse_mri.shape
        refined_mri = []
        refined_trus = []

        for lm_idx in range(N_lm):
            # Refine MRI landmark
            refined_mri_lm = self.refiner_mri(
                heatmaps_mri[:, lm_idx],  # (B, 32, 32, 16)
                coarse_mri[:, lm_idx]     # (B, 3)
            )
            refined_mri.append(refined_mri_lm)

            # Refine TRUS landmark
            refined_trus_lm = self.refiner_trus(
                heatmaps_trus[:, lm_idx],  # (B, 32, 32, 16)
                coarse_trus[:, lm_idx]     # (B, 3)
            )
            refined_trus.append(refined_trus_lm)

        refined_mri = torch.stack(refined_mri, dim=1)  # (B, N_lm, 3)
        refined_trus = torch.stack(refined_trus, dim=1)  # (B, N_lm, 3)

        # Return results
        return {
            'lm_mri': refined_mri,
            'lm_trus': refined_trus,
            'coarse_mri': coarse_mri,
            'coarse_trus': coarse_trus,
            'heatmaps_mri': heatmaps_mri,
            'heatmaps_trus': heatmaps_trus,
        }
