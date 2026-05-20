"""
coarse_to_fine.py
=================
Coarse-to-Fine Landmark Predictor for Module 2.

Two-stage prediction:
1. Coarse stage: Use existing CrossCorrelation to get rough landmark positions
2. Fine stage: Extract local patches around coarse positions and refine

This addresses the large errors in urethra/base landmarks (20.86mm / 16.69mm on test set).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from .landmark_predictor import LandmarkPredictor


class LocalPatchRefiner(nn.Module):
    """
    Refines landmark position within a local patch.

    Input:
        - local_patch: (B, C, patch_h, patch_w, patch_d) local image patch
        - local_feat: (B, feat_dim, patch_h//4, patch_w//4, patch_d//4) local features
        - coarse_offset: (B, 3) coarse position within the patch (normalized to [-1, 1])

    Output:
        - refined_offset: (B, 3) refined offset from coarse position (in voxels)
    """

    def __init__(self, feat_dim: int = 64, patch_size: Tuple[int, int, int] = (32, 32, 16)):
        super().__init__()
        self.patch_size = patch_size

        # Lightweight 3D CNN for local refinement
        self.refiner = nn.Sequential(
            nn.Conv3d(feat_dim, 32, 3, padding=1),
            nn.InstanceNorm3d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(32, 16, 3, padding=1),
            nn.InstanceNorm3d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool3d(1),  # Global pooling
        )

        # MLP to predict offset
        self.offset_head = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 3),  # (dx, dy, dz) offset in voxels
        )

    def forward(self, local_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            local_feat: (B, feat_dim, h, w, d) local feature patch

        Returns:
            offset: (B, 3) offset from patch center in voxels
        """
        # Extract features
        feat = self.refiner(local_feat)  # (B, 16, 1, 1, 1)
        feat = feat.view(feat.size(0), -1)  # (B, 16)

        # Predict offset
        offset = self.offset_head(feat)  # (B, 3)

        return offset


class CoarseToFineLandmarkPredictor(nn.Module):
    """
    Coarse-to-Fine wrapper around LandmarkPredictor.

    Stage 1 (Coarse): Use existing CrossCorrelation to get rough positions
    Stage 2 (Fine): Extract local patches and refine with LocalPatchRefiner

    Args:
        base_predictor: Pre-trained LandmarkPredictor model
        patch_size: Size of local patch for refinement (h, w, d)
        freeze_base: Whether to freeze base predictor weights
    """

    def __init__(self,
                 base_predictor: LandmarkPredictor,
                 patch_size: Tuple[int, int, int] = (32, 32, 16),
                 freeze_base: bool = True):
        super().__init__()

        self.base_predictor = base_predictor
        self.patch_size = patch_size
        self.n_landmarks = base_predictor.n_landmarks

        # Freeze base predictor if requested
        if freeze_base:
            for param in self.base_predictor.parameters():
                param.requires_grad = False

        # Local refiners for each modality
        # Get feature dimension from base predictor config
        if hasattr(base_predictor.backbone, 'FEAT_DIM'):
            feat_dim = base_predictor.backbone.FEAT_DIM
        else:
            # Fallback: infer from a dummy forward pass
            with torch.no_grad():
                dummy_input = torch.randn(1, 1, 128, 128, 64)
                if base_predictor.use_mind:
                    dummy_input = base_predictor.mind_ssc(dummy_input)
                dummy_feat = base_predictor.backbone(dummy_input)
                feat_dim = dummy_feat.shape[1]

        self.refiner_mri = LocalPatchRefiner(feat_dim, patch_size)
        self.refiner_trus = LocalPatchRefiner(feat_dim, patch_size)

    def extract_local_patch(self,
                           features: torch.Tensor,
                           center: torch.Tensor,
                           patch_size: Tuple[int, int, int]) -> torch.Tensor:
        """
        Extract local patch from feature map around center position.

        Args:
            features: (B, C, H, W, D) feature map
            center: (B, 3) center position in feature space (h, w, d)
            patch_size: (ph, pw, pd) patch size in feature space

        Returns:
            patch: (B, C, ph, pw, pd) extracted patch
        """
        B, C, H, W, D = features.shape
        ph, pw, pd = patch_size

        # Convert center to integer coordinates
        center_int = center.round().long()  # (B, 3)

        patches = []
        for b in range(B):
            h, w, d = center_int[b]

            # Compute patch boundaries with clamping
            h_start = max(0, h - ph // 2)
            h_end = min(H, h_start + ph)
            w_start = max(0, w - pw // 2)
            w_end = min(W, w_start + pw)
            d_start = max(0, d - pd // 2)
            d_end = min(D, d_start + pd)

            # Extract patch
            patch = features[b:b+1, :, h_start:h_end, w_start:w_end, d_start:d_end]

            # Pad if necessary
            if patch.shape[2:] != (ph, pw, pd):
                patch = F.pad(patch, [
                    0, pd - patch.shape[4],
                    0, pw - patch.shape[3],
                    0, ph - patch.shape[2]
                ])

            patches.append(patch)

        return torch.cat(patches, dim=0)  # (B, C, ph, pw, pd)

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

        Returns dict with keys:
            'lm_mri': (B, N_lm, 3) refined MRI landmarks
            'lm_trus': (B, N_lm, 3) refined TRUS landmarks
            'coarse_mri': (B, N_lm, 3) coarse MRI landmarks (from base predictor)
            'coarse_trus': (B, N_lm, 3) coarse TRUS landmarks
            'heatmaps_mri': (B, N_lm, 32, 32, 16) MRI heatmaps
            'heatmaps_trus': (B, N_lm, 32, 32, 16) TRUS heatmaps
        """
        # Stage 1: Coarse prediction
        with torch.set_grad_enabled(not self.training or not hasattr(self, 'freeze_base')):
            base_out = self.base_predictor(
                new_mri, new_trus, atlas_mri, atlas_lm_mri,
                atlas_mask, patient_mask,
                dino_mri, dino_trus, dino_atlas
            )

        # Use ICL-refined landmarks as starting point (not raw cross-correlation output)
        coarse_mri = base_out.get('lm_mri', base_out['coarse_mri'])  # (B, N_lm, 3)
        coarse_trus = base_out.get('lm_trus', base_out['coarse_trus'])  # (B, N_lm, 3)

        # Get feature maps from base_out (they should be cached there)
        # If not available, we need to re-extract them
        # For simplicity, let's just use the ICL-refined predictions without refinement for now
        # TODO: Implement proper feature caching in base_predictor

        # For now, return ICL-refined predictions as final (no additional refinement yet)
        # This is a placeholder - we'll implement proper refinement after fixing the architecture
        refined_mri = coarse_mri
        refined_trus = coarse_trus

        # Return results
        return {
            'lm_mri': refined_mri,
            'lm_trus': refined_trus,
            'coarse_mri': coarse_mri,
            'coarse_trus': coarse_trus,
            'heatmaps_mri': base_out.get('heatmaps_mri'),
            'heatmaps_trus': base_out.get('heatmaps_trus'),
        }


def build_coarse_to_fine_predictor(base_ckpt_path: str,
                                   patch_size: Tuple[int, int, int] = (32, 32, 16),
                                   freeze_base: bool = True,
                                   device: str = 'cuda') -> CoarseToFineLandmarkPredictor:
    """
    Build Coarse-to-Fine predictor from pre-trained base model.

    Args:
        base_ckpt_path: Path to pre-trained LandmarkPredictor checkpoint
        patch_size: Local patch size for refinement
        freeze_base: Whether to freeze base predictor
        device: Device to load model on

    Returns:
        CoarseToFineLandmarkPredictor model
    """
    # Load base predictor
    ckpt = torch.load(base_ckpt_path, map_location=device)

    # Extract model config from checkpoint
    config = ckpt.get('config', {})

    # Build base predictor
    base_predictor = LandmarkPredictor(**config)
    base_predictor.load_state_dict(ckpt['model_state_dict'])
    base_predictor.to(device)
    base_predictor.eval()

    # Build coarse-to-fine wrapper
    model = CoarseToFineLandmarkPredictor(
        base_predictor=base_predictor,
        patch_size=patch_size,
        freeze_base=freeze_base
    )

    return model
