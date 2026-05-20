"""
instance_optimize.py
====================
Test-time instance optimization for Module 3 registration.

Inspired by VoxelMorph++ (Dalca et al.) and ConvexAdam (Siebert et al.):
After the trained model produces an initial DDF, directly optimize the DDF
for N additional steps using image-based losses (NCC + MIND + Dice + Smooth).

This closes the "amortization gap" — the trained model generalizes across
all pairs, but per-pair optimization can find better pair-specific solutions.

Key design:
    1. Initialize DDF from trained model output (not from scratch)
    2. DDF itself is the learnable parameter (not model weights)
    3. Use Adam optimizer with low LR for stable refinement
    4. Apply regularization (bending energy + Jacobian) to prevent folding
    5. Optional: also optimize with landmark loss if landmarks available
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict
from .losses import LocalNCC, MIND_SSC, SoftDiceLoss, BendingEnergyLoss, JacobianRegLoss
from .warp import warp_image, warp_label, warp_points


# ──────────────────────────────────────────────────────────────────
# Robust Loss Functions for Landmark Matching
# ──────────────────────────────────────────────────────────────────

def robust_landmark_loss(diff_sq: torch.Tensor, loss_type: str = 'l2',
                          c: float = 5.0) -> torch.Tensor:
    """
    Compute per-landmark robust loss from squared distances.

    Args:
        diff_sq: (B, N) sum of squared differences per landmark (in mm²)
        loss_type: 'l2' | 'huber' | 'geman_mcclure' | 'tukey'
        c: scale parameter controlling outlier threshold (in mm)

    Returns:
        loss: (B, N) per-landmark loss values
    """
    if loss_type == 'l2':
        return diff_sq
    elif loss_type == 'huber':
        # Huber: L2 for |r| < c, L1 for |r| >= c
        r = diff_sq.sqrt()  # (B, N) euclidean distance in mm
        return torch.where(r <= c, diff_sq, 2 * c * r - c ** 2)
    elif loss_type == 'geman_mcclure':
        # Geman-McClure: bounded influence, saturates for large errors
        c2 = c ** 2
        return (c2 * diff_sq) / (c2 + diff_sq)
    elif loss_type == 'tukey':
        # Tukey biweight: zero influence beyond threshold
        r = diff_sq.sqrt()
        mask = (r <= c).float()
        tukey_val = (c ** 2 / 6.0) * (1.0 - (1.0 - diff_sq / c ** 2) ** 3)
        return mask * tukey_val + (1 - mask) * (c ** 2 / 6.0)
    else:
        raise ValueError(f"Unknown lm_loss_type: {loss_type}")


def irls_weights(diff_sq: torch.Tensor, irls_type: str = 'geman_mcclure',
                  c: float = 5.0) -> torch.Tensor:
    """
    Compute IRLS weights from per-landmark squared residuals.

    Large residuals → low weight (outlier rejection).

    Args:
        diff_sq: (B, N) squared distances per landmark (mm²)
        irls_type: 'geman_mcclure' | 'huber' | 'tukey'
        c: scale parameter (mm)

    Returns:
        weights: (B, N) per-landmark weights in [0, 1]
    """
    r = diff_sq.sqrt().clamp(min=1e-6)
    if irls_type == 'geman_mcclure':
        # w = c^4 / (c^2 + r^2)^2
        c2 = c ** 2
        w = (c2 / (c2 + diff_sq)) ** 2
    elif irls_type == 'huber':
        # w = min(1, c / r)
        w = torch.clamp(c / r, max=1.0)
    elif irls_type == 'tukey':
        # w = (1 - (r/c)^2)^2 if r <= c, else 0
        w = torch.where(r <= c, (1.0 - diff_sq / c ** 2) ** 2,
                        torch.zeros_like(diff_sq))
    else:
        raise ValueError(f"Unknown irls_type: {irls_type}")
    return w


def _build_gaussian_kernel_3d(sigma: float, kernel_size: int = None,
                                device: torch.device = None) -> torch.Tensor:
    """Build a 3D Gaussian smoothing kernel for DDF post-step smoothing."""
    if kernel_size is None:
        kernel_size = int(4 * sigma + 0.5) * 2 + 1
    half = kernel_size // 2
    coords = torch.arange(kernel_size, dtype=torch.float32, device=device) - half
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d = g1d / g1d.sum()
    g3d = g1d[:, None, None] * g1d[None, :, None] * g1d[None, None, :]
    g3d = g3d / g3d.sum()
    # Shape: (1, 1, K, K, K) — apply per-channel via groups convolution
    return g3d.unsqueeze(0).unsqueeze(0)


def smooth_ddf(ddf: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Apply 3D Gaussian smoothing to DDF (B, 3, H, W, D)."""
    pad = kernel.shape[-1] // 2
    # Apply per-channel (groups=3)
    kernel_3ch = kernel.expand(3, -1, -1, -1, -1)  # (3, 1, K, K, K)
    return F.conv3d(ddf, kernel_3ch, padding=pad, groups=3)


class InstanceOptimizer:
    """
    Per-pair DDF refinement at test time.

    Usage:
        optimizer = InstanceOptimizer(config)
        result = optimizer.optimize(
            initial_ddf=model_output['ddf'],
            moving=moving_image,
            fixed=fixed_image,
            moving_mask=moving_mask,
            fixed_mask=fixed_mask,
        )
        refined_ddf = result['ddf']
        refined_moved = result['moved_image']

    Args:
        n_steps:        Number of optimization steps (default 20)
        lr:             Learning rate for Adam (default 1e-3)
        lambda_ncc:     NCC loss weight (default 1.0)
        lambda_mind:    MIND-SSC loss weight (default 2.0)
        lambda_dice:    Dice loss weight (default 1.0)
        lambda_smooth:  Bending energy weight (default 0.03)
        lambda_jac:     Jacobian penalty weight (default 0.1)
        lambda_lm:      Landmark loss weight (default 0.0, set >0 to use)
        ncc_win:        NCC window size (default 9)
        spacing:        Physical spacing in mm (default (0.75, 0.75, 1.25))
        verbose:        Print loss every step (default False)
    """

    def __init__(self,
                 n_steps:       int   = 20,
                 lr:            float = 1e-3,
                 lambda_ncc:    float = 1.0,
                 lambda_mind:   float = 2.0,
                 lambda_dice:   float = 1.0,
                 lambda_smooth: float = 0.03,
                 lambda_jac:    float = 0.1,
                 lambda_lm:     float = 0.0,
                 lambda_prior:  float = 0.0,
                 lambda_label_dice: float = 0.0,
                 lambda_centroid: float = 0.0,
                 lambda_boundary: float = 0.0,
                 ncc_win:       int   = 9,
                 spacing:       tuple = (0.75, 0.75, 1.25),
                 verbose:       bool  = False,
                 cosine_lr:     bool  = False,
                 ddf_smooth:    int   = 0,
                 ddf_smooth_sigma: float = 1.0,
                 grad_clip:     float = 0.0,
                 lm_loss_type:  str   = 'l2',
                 lm_robust_c:   float = 5.0,
                 irls_interval: int   = 0,
                 irls_type:     str   = 'geman_mcclure',
                 irls_c:        float = 5.0,
                 irls_anneal:   bool  = True,
                 landmark_weights: tuple = None):
        self.n_steps       = n_steps
        self.lr            = lr
        self.lambda_ncc    = lambda_ncc
        self.lambda_mind   = lambda_mind
        self.lambda_dice   = lambda_dice
        self.lambda_smooth = lambda_smooth
        self.lambda_jac    = lambda_jac
        self.lambda_lm     = lambda_lm
        self.lambda_prior  = lambda_prior
        self.lambda_label_dice = lambda_label_dice
        self.lambda_centroid = lambda_centroid
        self.lambda_boundary = lambda_boundary
        self.ncc_win       = ncc_win
        self.spacing       = spacing
        self.verbose        = verbose
        self.cosine_lr     = cosine_lr
        self.ddf_smooth    = ddf_smooth        # number of Gaussian smoothing passes after each step
        self.ddf_smooth_sigma = ddf_smooth_sigma
        self.grad_clip     = grad_clip          # max gradient norm (0 = no clipping)
        self.lm_loss_type  = lm_loss_type      # 'l2' | 'huber' | 'geman_mcclure' | 'tukey'
        self.lm_robust_c   = lm_robust_c       # scale parameter for robust loss (mm)
        self.irls_interval = irls_interval      # IRLS reweight every N steps (0=disabled)
        self.irls_type     = irls_type          # weight function: 'geman_mcclure' | 'huber' | 'tukey'
        self.irls_c        = irls_c             # IRLS scale parameter (mm)
        self.irls_anneal   = irls_anneal        # gradually tighten IRLS rejection
        self.landmark_weights = landmark_weights  # per-landmark weights (N,) tuple, e.g. (1.0, 1.0, 1.0, 0.0) to exclude urethra

    def optimize(self,
                 initial_ddf:   torch.Tensor,
                 moving:        torch.Tensor,
                 fixed:         torch.Tensor,
                 moving_mask:   Optional[torch.Tensor] = None,
                 fixed_mask:    Optional[torch.Tensor] = None,
                 lm_mri:        Optional[torch.Tensor] = None,
                 lm_trus:       Optional[torch.Tensor] = None,
                 lm_valid:      Optional[torch.Tensor] = None,
                 lm_weights:    Optional[torch.Tensor] = None,
                 prior_ddf:     Optional[torch.Tensor] = None,
                 moving_labels: Optional[torch.Tensor] = None,
                 fixed_labels:  Optional[torch.Tensor] = None,
                 ) -> Dict[str, torch.Tensor]:
        device = initial_ddf.device

        # Create learnable DDF parameter initialized from model output
        ddf = initial_ddf.detach().clone().requires_grad_(True)

        # Loss functions (instantiate once, avoid repeated buffer creation)
        ncc_fn    = LocalNCC(win_size=self.ncc_win).to(device)
        mind_fn   = MIND_SSC(delta=1, sigma=0.8).to(device)
        dice_fn   = SoftDiceLoss().to(device)
        smooth_fn = BendingEnergyLoss().to(device)
        jac_fn    = JacobianRegLoss().to(device)

        # Use fixed mask as ROI for NCC/MIND
        roi_mask = fixed_mask if fixed_mask is not None else None

        # Precompute MIND descriptor for fixed (doesn't change)
        if self.lambda_mind > 0:
            with torch.no_grad():
                mind_fixed = mind_fn.compute_descriptor(fixed)

        # Precompute signed distance map for boundary loss (Kervadec et al. 2019)
        dist_map_t = None
        if self.lambda_boundary > 0 and fixed_mask is not None:
            from scipy.ndimage import distance_transform_edt
            fm_np = fixed_mask[0, 0].detach().cpu().numpy() > 0.5
            dist_out = distance_transform_edt(~fm_np)
            dist_in = distance_transform_edt(fm_np)
            signed_dist = dist_out - dist_in  # positive outside, negative inside
            dist_map_t = torch.from_numpy(signed_dist.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

        # Spacing tensor for landmark loss
        if self.lambda_lm > 0 and lm_mri is not None:
            sp = torch.tensor(self.spacing, dtype=torch.float32, device=device)
            # Per-landmark static weights (e.g., downweight urethra)
            if self.landmark_weights is not None:
                static_lm_w = torch.tensor(self.landmark_weights, dtype=torch.float32, device=device)
                static_lm_w = static_lm_w.unsqueeze(0)  # (1, N)
                # Combine with any externally provided lm_weights
                if lm_weights is not None:
                    lm_weights = lm_weights * static_lm_w
                else:
                    lm_weights = static_lm_w

        # IRLS dynamic weights (initialized to lm_weights or uniform)
        irls_w = None
        if self.irls_interval > 0 and self.lambda_lm > 0 and lm_mri is not None:
            irls_w = lm_weights.clone() if lm_weights is not None else torch.ones(1, lm_mri.shape[1], device=device)

        # Precompute Gaussian kernel for DDF smoothing
        gauss_kernel = None
        if self.ddf_smooth > 0:
            gauss_kernel = _build_gaussian_kernel_3d(
                self.ddf_smooth_sigma, device=device)

        # Optimizer
        optimizer = torch.optim.Adam([ddf], lr=self.lr)
        scheduler = None
        if self.cosine_lr and self.n_steps > 10:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.n_steps, eta_min=self.lr * 0.01)

        loss_history = []

        for step in range(self.n_steps):
            optimizer.zero_grad()

            # Warp moving image and mask
            moved = warp_image(moving, ddf)
            total_loss = torch.tensor(0.0, device=device)

            # NCC loss
            if self.lambda_ncc > 0:
                l_ncc = ncc_fn(moved, fixed, mask=roi_mask)
                total_loss = total_loss + self.lambda_ncc * l_ncc

            # MIND-SSC loss (reuse precomputed fixed descriptor)
            if self.lambda_mind > 0:
                mind_moved = mind_fn.compute_descriptor(moved)
                diff = (mind_moved - mind_fixed) ** 2
                if roi_mask is not None:
                    diff = diff * roi_mask
                    n_vox = roi_mask.sum().clamp(min=1.0) * diff.shape[1]
                    l_mind = diff.sum() / n_vox
                else:
                    l_mind = diff.mean()
                total_loss = total_loss + self.lambda_mind * l_mind

            # Dice loss
            if self.lambda_dice > 0 and moving_mask is not None and fixed_mask is not None:
                moved_mask_w = warp_image(moving_mask, ddf)
                l_dice = dice_fn(moved_mask_w, fixed_mask)
                total_loss = total_loss + self.lambda_dice * l_dice

            # Multi-channel label Dice loss (6-channel anatomical labels)
            if self.lambda_label_dice > 0 and moving_labels is not None and fixed_labels is not None:
                moved_labels_w = warp_image(moving_labels, ddf)
                eps = 1e-5
                inter = (moved_labels_w * fixed_labels).sum(dim=[2, 3, 4])  # (B, C)
                union = moved_labels_w.sum(dim=[2, 3, 4]) + fixed_labels.sum(dim=[2, 3, 4])
                # Both sides must have enough foreground for useful gradients
                ch_valid = ((fixed_labels.sum(dim=[2, 3, 4]) > 10) &
                            (moving_labels.sum(dim=[2, 3, 4]) > 10)).float()
                dice_per_ch = (2 * inter + eps) / (union + eps)  # (B, C)
                n_valid = ch_valid.sum().clamp(min=1.0)
                l_label_dice = 1.0 - (dice_per_ch * ch_valid).sum() / n_valid
                total_loss = total_loss + self.lambda_label_dice * l_label_dice

            # Differentiable centroid alignment loss (directly optimises challenge TRE)
            if self.lambda_centroid > 0 and moving_labels is not None and fixed_labels is not None:
                # Warp MR labels with bilinear for smooth gradients
                if self.lambda_label_dice > 0:
                    mv_lbl_w = moved_labels_w  # reuse from above
                else:
                    mv_lbl_w = warp_image(moving_labels, ddf)
                # Build coordinate grids (H, W, D)
                B, C, H, W, D = fixed_labels.shape
                if not hasattr(self, '_coord_grids') or self._coord_grids[0].shape != (H, W, D):
                    hg = torch.arange(H, device=ddf.device, dtype=torch.float32).view(H, 1, 1).expand(H, W, D)
                    wg = torch.arange(W, device=ddf.device, dtype=torch.float32).view(1, W, 1).expand(H, W, D)
                    dg = torch.arange(D, device=ddf.device, dtype=torch.float32).view(1, 1, D).expand(H, W, D)
                    self._coord_grids = (hg, wg, dg)
                hg, wg, dg = self._coord_grids
                # Per-channel centroid: sum(coord * mask) / sum(mask)
                centroid_losses = []
                for ch in range(C):
                    fx_ch = fixed_labels[:, ch]   # (B, H, W, D)
                    mv_ch = mv_lbl_w[:, ch]       # (B, H, W, D)
                    fx_mass = fx_ch.sum(dim=[1, 2, 3]).clamp(min=1.0)
                    mv_mass = mv_ch.sum(dim=[1, 2, 3]).clamp(min=1.0)
                    # Skip empty channels
                    if fx_mass.max() < 10 or mv_mass.max() < 10:
                        continue
                    fx_ch_h = (fx_ch * hg).sum(dim=[1, 2, 3]) / fx_mass
                    fx_ch_w = (fx_ch * wg).sum(dim=[1, 2, 3]) / fx_mass
                    fx_ch_d = (fx_ch * dg).sum(dim=[1, 2, 3]) / fx_mass
                    mv_ch_h = (mv_ch * hg).sum(dim=[1, 2, 3]) / mv_mass
                    mv_ch_w = (mv_ch * wg).sum(dim=[1, 2, 3]) / mv_mass
                    mv_ch_d = (mv_ch * dg).sum(dim=[1, 2, 3]) / mv_mass
                    # L1/3 MAE in crop voxels (matches challenge metric direction)
                    ch_mae = (torch.abs(fx_ch_h - mv_ch_h) +
                              torch.abs(fx_ch_w - mv_ch_w) +
                              torch.abs(fx_ch_d - mv_ch_d)) / 3.0
                    centroid_losses.append(ch_mae.mean())
                if centroid_losses:
                    l_centroid = torch.stack(centroid_losses).mean()
                    total_loss = total_loss + self.lambda_centroid * l_centroid

            # Boundary loss (distance-transform-based, targets HD95)
            if self.lambda_boundary > 0 and dist_map_t is not None and moving_mask is not None:
                moved_mask_soft = warp_image(moving_mask, ddf)
                l_boundary = (dist_map_t * moved_mask_soft).mean()
                total_loss = total_loss + self.lambda_boundary * l_boundary

            # Smoothness regularization
            if self.lambda_smooth > 0:
                l_smooth = smooth_fn(ddf)
                total_loss = total_loss + self.lambda_smooth * l_smooth

            # Jacobian penalty
            if self.lambda_jac > 0:
                l_jac = jac_fn(ddf)
                total_loss = total_loss + self.lambda_jac * l_jac

            # Prior DDF regularization: pull toward prior direction
            if self.lambda_prior > 0 and prior_ddf is not None:
                l_prior = F.mse_loss(ddf, prior_ddf.detach())
                total_loss = total_loss + self.lambda_prior * l_prior

            # Landmark loss
            if self.lambda_lm > 0 and lm_mri is not None and lm_trus is not None:
                warped_lm = warp_points(lm_mri, ddf)
                diff_lm = (warped_lm - lm_trus) * sp
                diff_sq = (diff_lm ** 2).sum(dim=-1)  # (1, N) squared distance mm²

                # IRLS: update weights periodically based on residuals
                if self.irls_interval > 0 and step > 0 and step % self.irls_interval == 0:
                    with torch.no_grad():
                        # Annealing: start with large c, shrink over time
                        if self.irls_anneal:
                            progress = step / max(self.n_steps - 1, 1)
                            current_c = self.irls_c * (2.0 - progress)  # 2x→1x
                        else:
                            current_c = self.irls_c
                        new_w = irls_weights(diff_sq.detach(), self.irls_type, current_c)
                        # Combine with original lm_weights (multiplicative)
                        if lm_weights is not None:
                            irls_w = lm_weights * new_w
                        else:
                            irls_w = new_w

                # Apply robust loss
                lm_loss_per = robust_landmark_loss(diff_sq, self.lm_loss_type,
                                                    self.lm_robust_c)  # (1, N)

                # Apply weights (IRLS or static)
                effective_w = irls_w if irls_w is not None else lm_weights
                if effective_w is not None:
                    lm_loss_per = lm_loss_per * effective_w
                if lm_valid is not None:
                    lm_loss_per = lm_loss_per * lm_valid.float()
                    n_v = lm_valid.float().sum().clamp(min=1.0)
                    l_lm = lm_loss_per.sum() / n_v
                else:
                    l_lm = lm_loss_per.mean()
                total_loss = total_loss + self.lambda_lm * l_lm

            total_loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([ddf], self.grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            # Post-step DDF Gaussian smoothing
            if gauss_kernel is not None:
                with torch.no_grad():
                    for _ in range(self.ddf_smooth):
                        ddf.data = smooth_ddf(ddf.data, gauss_kernel)

            loss_history.append(total_loss.item())

            if self.verbose and (step % 5 == 0 or step == self.n_steps - 1):
                msg = f"  IO step {step:3d}: loss={total_loss.item():.4f}"
                if self.lambda_ncc > 0:
                    msg += f"  ncc={l_ncc.item():.4f}"
                if self.lambda_mind > 0:
                    msg += f"  mind={l_mind.item():.4f}"
                print(msg)

        # Final warp with optimized DDF (no grad)
        with torch.no_grad():
            ddf_final = ddf.detach()
            moved_final = warp_image(moving, ddf_final)
            moved_mask_final = None
            if moving_mask is not None:
                moved_mask_final = warp_label(moving_mask, ddf_final)

        return {
            'ddf':         ddf_final,
            'moved_image': moved_final,
            'moved_mask':  moved_mask_final,
            'loss_history': loss_history,
        }


class GradProjectionIO:
    """
    Gradient Projection Instance Optimization.

    Inspired by PCGrad (Yu et al., NeurIPS 2020) and GSMorph (Dou et al., MICCAI 2023).
    Uses asymmetric priority projection: LM gradient is the anchor (never modified),
    and auxiliary gradients (NCC, MIND, Dice) are projected onto the orthogonal
    complement of the LM gradient when they conflict.

    This allows image similarity losses to contribute to DDF optimization without
    opposing the landmark-driven TRE improvement.

    Regularization losses (smooth, jac) are NOT projected — they are added directly
    to prevent folding regardless of LM direction.

    Args:
        Same as InstanceOptimizer, plus:
        project_reg:    Whether to also project regularization losses (default False)
        lm_weights:     Per-landmark weights (1, N) for weighted LM loss (default None)
    """

    def __init__(self,
                 n_steps:       int   = 20,
                 lr:            float = 1e-3,
                 lambda_ncc:    float = 1.0,
                 lambda_mind:   float = 2.0,
                 lambda_dice:   float = 1.0,
                 lambda_smooth: float = 0.03,
                 lambda_jac:    float = 0.1,
                 lambda_lm:     float = 5.0,
                 lambda_prior:  float = 0.0,
                 ncc_win:       int   = 9,
                 spacing:       tuple = (0.75, 0.75, 1.25),
                 project_reg:   bool  = False,
                 cosine_lr:     bool  = False,
                 verbose:       bool  = False,
                 ddf_smooth:    int   = 0,
                 ddf_smooth_sigma: float = 1.0):
        self.n_steps       = n_steps
        self.lr            = lr
        self.lambda_ncc    = lambda_ncc
        self.lambda_mind   = lambda_mind
        self.lambda_dice   = lambda_dice
        self.lambda_smooth = lambda_smooth
        self.lambda_jac    = lambda_jac
        self.lambda_lm     = lambda_lm
        self.lambda_prior  = lambda_prior
        self.ncc_win       = ncc_win
        self.spacing       = spacing
        self.project_reg   = project_reg
        self.cosine_lr     = cosine_lr
        self.verbose       = verbose
        self.ddf_smooth    = ddf_smooth
        self.ddf_smooth_sigma = ddf_smooth_sigma

    @staticmethod
    def _project_conflict(g_aux_flat, g_anchor_flat):
        """
        Project g_aux onto orthogonal complement of g_anchor if conflicting.

        Returns (projected_gradient, was_conflicting).
        """
        dot = torch.dot(g_aux_flat, g_anchor_flat)
        if dot < 0:
            norm_sq = g_anchor_flat.norm().square() + 1e-12
            g_proj = g_aux_flat - (dot / norm_sq) * g_anchor_flat
            return g_proj, True
        return g_aux_flat, False

    def optimize(self,
                 initial_ddf:   torch.Tensor,
                 moving:        torch.Tensor,
                 fixed:         torch.Tensor,
                 moving_mask:   Optional[torch.Tensor] = None,
                 fixed_mask:    Optional[torch.Tensor] = None,
                 lm_mri:        Optional[torch.Tensor] = None,
                 lm_trus:       Optional[torch.Tensor] = None,
                 lm_valid:      Optional[torch.Tensor] = None,
                 lm_weights:    Optional[torch.Tensor] = None,
                 prior_ddf:     Optional[torch.Tensor] = None,
                 ) -> Dict[str, torch.Tensor]:
        """
        Optimize DDF with gradient projection.

        Returns dict with: ddf, moved_image, moved_mask, loss_history,
                           conflict_stats (per-loss conflict rates).
        """
        device = initial_ddf.device
        ddf = initial_ddf.detach().clone().requires_grad_(True)

        # Loss functions
        ncc_fn    = LocalNCC(win_size=self.ncc_win).to(device)
        mind_fn   = MIND_SSC(delta=1, sigma=0.8).to(device)
        dice_fn   = SoftDiceLoss().to(device)
        smooth_fn = BendingEnergyLoss().to(device)
        jac_fn    = JacobianRegLoss().to(device)

        roi_mask = fixed_mask if fixed_mask is not None else None
        sp = torch.tensor(self.spacing, dtype=torch.float32, device=device)

        # Precompute fixed MIND descriptor
        if self.lambda_mind > 0:
            with torch.no_grad():
                mind_fixed = mind_fn.compute_descriptor(fixed)

        # Precompute Gaussian kernel for DDF smoothing
        gauss_kernel = None
        if self.ddf_smooth > 0:
            gauss_kernel = _build_gaussian_kernel_3d(
                self.ddf_smooth_sigma, device=device)

        optimizer = torch.optim.Adam([ddf], lr=self.lr)
        scheduler = None
        if self.cosine_lr and self.n_steps > 10:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.n_steps, eta_min=self.lr * 0.01)
        loss_history = []

        # Conflict tracking
        conflict_counts = {'ncc': 0, 'mind': 0, 'dice': 0}
        total_steps_with_aux = 0
        has_lm = (self.lambda_lm > 0 and lm_mri is not None and lm_trus is not None)

        for step in range(self.n_steps):
            optimizer.zero_grad()

            # Forward: warp
            moved = warp_image(moving, ddf)

            # ── Compute individual losses ──
            losses = {}

            if self.lambda_ncc > 0:
                losses['ncc'] = self.lambda_ncc * ncc_fn(moved, fixed, mask=roi_mask)

            if self.lambda_mind > 0:
                mind_moved = mind_fn.compute_descriptor(moved)
                diff_mind = (mind_moved - mind_fixed) ** 2
                if roi_mask is not None:
                    diff_mind = diff_mind * roi_mask
                    n_vox = roi_mask.sum().clamp(min=1.0) * diff_mind.shape[1]
                    l_mind = diff_mind.sum() / n_vox
                else:
                    l_mind = diff_mind.mean()
                losses['mind'] = self.lambda_mind * l_mind

            if self.lambda_dice > 0 and moving_mask is not None and fixed_mask is not None:
                moved_mask_w = warp_image(moving_mask, ddf)
                losses['dice'] = self.lambda_dice * dice_fn(moved_mask_w, fixed_mask)

            if has_lm:
                warped_lm = warp_points(lm_mri, ddf)
                diff_lm = (warped_lm - lm_trus) * sp
                diff_sq = (diff_lm ** 2).sum(dim=-1)  # (1, N)
                lm_loss_per = diff_sq  # GradProjectionIO uses standard L2
                if lm_weights is not None:
                    lm_loss_per = lm_loss_per * lm_weights
                if lm_valid is not None:
                    lm_loss_per = lm_loss_per * lm_valid.float()
                    n_v = lm_valid.float().sum().clamp(min=1.0)
                    losses['lm'] = self.lambda_lm * lm_loss_per.sum() / n_v
                else:
                    losses['lm'] = self.lambda_lm * lm_loss_per.mean()

            # Regularization losses (not projected by default)
            reg_loss = torch.tensor(0.0, device=device)
            if self.lambda_smooth > 0:
                reg_loss = reg_loss + self.lambda_smooth * smooth_fn(ddf)
            if self.lambda_jac > 0:
                reg_loss = reg_loss + self.lambda_jac * jac_fn(ddf)
            if self.lambda_prior > 0 and prior_ddf is not None:
                reg_loss = reg_loss + self.lambda_prior * F.mse_loss(ddf, prior_ddf.detach())

            # ── Gradient Projection ──
            if has_lm and len(losses) > 1:
                # Compute anchor gradient (LM)
                g_lm = torch.autograd.grad(
                    losses['lm'], ddf, retain_graph=True, create_graph=False
                )[0].detach().flatten()

                # Compute and project auxiliary gradients
                g_total = g_lm.clone()
                total_steps_with_aux += 1

                for name in ['ncc', 'mind', 'dice']:
                    if name not in losses:
                        continue
                    g_aux = torch.autograd.grad(
                        losses[name], ddf, retain_graph=True, create_graph=False
                    )[0].detach().flatten()
                    g_proj, conflicted = self._project_conflict(g_aux, g_lm)
                    if conflicted:
                        conflict_counts[name] += 1
                    g_total = g_total + g_proj

                # Add regularization gradient (no projection)
                if reg_loss.requires_grad:
                    g_reg = torch.autograd.grad(
                        reg_loss, ddf, retain_graph=False, create_graph=False
                    )[0].detach().flatten()
                    if self.project_reg:
                        g_reg, _ = self._project_conflict(g_reg, g_lm)
                    g_total = g_total + g_reg

                # Assign combined gradient
                ddf.grad = g_total.view_as(ddf)

            else:
                # No LM or single loss: standard backward
                total_loss = sum(losses.values()) + reg_loss
                total_loss.backward()

            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            # Post-step DDF Gaussian smoothing
            if gauss_kernel is not None:
                with torch.no_grad():
                    for _ in range(self.ddf_smooth):
                        ddf.data = smooth_ddf(ddf.data, gauss_kernel)

            # Record total loss value for history
            with torch.no_grad():
                total_val = sum(l.item() for l in losses.values()) + reg_loss.item()
            loss_history.append(total_val)

            if self.verbose and (step % 10 == 0 or step == self.n_steps - 1):
                parts = [f"IO-GP step {step:3d}: total={total_val:.4f}"]
                for k, v in losses.items():
                    parts.append(f"{k}={v.item():.4f}")
                if total_steps_with_aux > 0:
                    rates = {k: conflict_counts[k]/total_steps_with_aux
                             for k in conflict_counts if conflict_counts[k] > 0}
                    if rates:
                        parts.append(f"conflicts={rates}")
                print("  " + "  ".join(parts))

        # Final warp
        with torch.no_grad():
            ddf_final = ddf.detach()
            moved_final = warp_image(moving, ddf_final)
            moved_mask_final = None
            if moving_mask is not None:
                moved_mask_final = warp_label(moving_mask, ddf_final)

        # Conflict statistics
        conflict_stats = {}
        if total_steps_with_aux > 0:
            for k in conflict_counts:
                conflict_stats[f'{k}_conflict_rate'] = conflict_counts[k] / total_steps_with_aux

        return {
            'ddf':            ddf_final,
            'moved_image':    moved_final,
            'moved_mask':     moved_mask_final,
            'loss_history':   loss_history,
            'conflict_stats': conflict_stats,
        }


def build_instance_optimizer(config: dict = None) -> InstanceOptimizer:
    """Factory function for InstanceOptimizer."""
    config = config or {}
    return InstanceOptimizer(
        n_steps       = config.get('io_steps',       20),
        lr            = config.get('io_lr',          1e-3),
        lambda_ncc    = config.get('io_lambda_ncc',  1.0),
        lambda_mind   = config.get('io_lambda_mind', 2.0),
        lambda_dice   = config.get('io_lambda_dice', 1.0),
        lambda_smooth = config.get('io_lambda_smooth', 0.03),
        lambda_jac    = config.get('io_lambda_jac',  0.1),
        lambda_lm     = config.get('io_lambda_lm',   0.0),
        lambda_prior  = config.get('io_lambda_prior', 0.0),
        ncc_win       = config.get('io_ncc_win',     9),
        spacing       = config.get('spacing',        (0.75, 0.75, 1.25)),
        verbose       = config.get('io_verbose',     False),
        cosine_lr     = config.get('io_cosine_lr',   False),
        ddf_smooth    = config.get('io_ddf_smooth',  0),
        ddf_smooth_sigma = config.get('io_ddf_smooth_sigma', 1.0),
        grad_clip     = config.get('io_grad_clip',   0.0),
        lm_loss_type  = config.get('io_lm_loss_type',  'l2'),
        lm_robust_c   = config.get('io_lm_robust_c',   5.0),
        irls_interval = config.get('io_irls_interval',  0),
        irls_type     = config.get('io_irls_type',      'geman_mcclure'),
        irls_c        = config.get('io_irls_c',         5.0),
        irls_anneal   = config.get('io_irls_anneal',    True),
        lambda_label_dice = config.get('io_lambda_label_dice', 0.0),
        lambda_centroid = config.get('io_lambda_centroid', 0.0),
        lambda_boundary = config.get('io_lambda_boundary', 0.0),
        landmark_weights = config.get('landmark_weights', None),
    )


class MultiResolutionIO:
    """
    Coarse-to-fine multi-resolution instance optimization.

    Strategy:
      1. Downsample DDF + images to coarse resolution (e.g. 64x64x32)
      2. Optimize DDF at coarse scale for coarse_steps
      3. Upsample DDF back to full resolution (scale displacements accordingly)
      4. Optimize DDF at full scale for fine_steps

    Benefits: smoother deformations, avoids local minima, faster convergence.
    """

    def __init__(self,
                 coarse_steps:  int   = 50,
                 fine_steps:    int   = 150,
                 coarse_scale:  int   = 2,
                 coarse_lr:     float = 0.005,
                 fine_lr:       float = 0.003,
                 lambda_ncc:    float = 1.0,
                 lambda_mind:   float = 2.0,
                 lambda_dice:   float = 1.0,
                 lambda_smooth: float = 0.03,
                 lambda_jac:    float = 0.1,
                 lambda_lm:     float = 5.0,
                 lambda_boundary: float = 0.0,
                 lm_loss_type:  str   = 'l2',
                 lm_robust_c:   float = 3.0,
                 ncc_win:       int   = 9,
                 spacing:       tuple = (0.75, 0.75, 1.25),
                 verbose:       bool  = False,
                 cosine_lr:     bool  = False,
                 ddf_smooth:    int   = 0,
                 ddf_smooth_sigma: float = 1.0,
                 grad_clip:     float = 0.0,
                 fine_lambda_lm:  Optional[float] = None,
                 fine_lambda_dice: Optional[float] = None,
                 fine_lambda_boundary: Optional[float] = None,
                 lambda_label_dice: float = 0.0,
                 lambda_centroid:   float = 0.0):
        self.coarse_steps = coarse_steps
        self.fine_steps   = fine_steps
        self.coarse_scale = coarse_scale
        self.coarse_lr    = coarse_lr
        self.fine_lr      = fine_lr
        self.lambda_ncc   = lambda_ncc
        self.lambda_mind  = lambda_mind
        self.lambda_dice  = lambda_dice
        self.lambda_smooth = lambda_smooth
        self.lambda_jac   = lambda_jac
        self.lambda_lm    = lambda_lm
        self.lambda_boundary = lambda_boundary
        self.lm_loss_type = lm_loss_type
        self.lm_robust_c  = lm_robust_c
        self.ncc_win      = ncc_win
        self.fine_lambda_lm = fine_lambda_lm
        self.fine_lambda_dice = fine_lambda_dice
        self.fine_lambda_boundary = fine_lambda_boundary
        self.spacing      = spacing
        self.verbose      = verbose
        self.cosine_lr    = cosine_lr
        self.ddf_smooth   = ddf_smooth
        self.ddf_smooth_sigma = ddf_smooth_sigma
        self.grad_clip    = grad_clip
        self.lambda_label_dice = lambda_label_dice
        self.lambda_centroid   = lambda_centroid

    def _downsample(self, tensor, target_size, mode='trilinear'):
        """Downsample a 5D tensor (B, C, H, W, D) to target_size."""
        return F.interpolate(tensor, size=target_size, mode=mode, align_corners=True)

    def _upsample_ddf(self, ddf_coarse, target_size):
        """Upsample DDF and scale displacement magnitudes."""
        coarse_size = ddf_coarse.shape[2:]
        ddf_up = F.interpolate(ddf_coarse, size=target_size,
                               mode='trilinear', align_corners=True)
        scale = torch.tensor([
            target_size[0] / coarse_size[0],
            target_size[1] / coarse_size[1],
            target_size[2] / coarse_size[2],
        ], dtype=ddf_up.dtype, device=ddf_up.device).view(1, 3, 1, 1, 1)
        return ddf_up * scale

    def _run_phase(self, ddf_init, moving, fixed, moving_mask, fixed_mask,
                   lm_mri, lm_trus, lm_valid, lm_weights,
                   n_steps, lr, phase_name, dist_map_t=None,
                   override_lambda_lm=None, override_lambda_dice=None,
                   override_lambda_boundary=None,
                   moving_labels=None, fixed_labels=None):
        """Run one phase of optimization."""
        device = ddf_init.device
        ddf = ddf_init.detach().clone().requires_grad_(True)

        eff_lambda_lm = override_lambda_lm if override_lambda_lm is not None else self.lambda_lm
        eff_lambda_dice = override_lambda_dice if override_lambda_dice is not None else self.lambda_dice
        eff_lambda_boundary = override_lambda_boundary if override_lambda_boundary is not None else self.lambda_boundary

        ncc_fn    = LocalNCC(win_size=self.ncc_win).to(device)
        mind_fn   = MIND_SSC(delta=1, sigma=0.8).to(device)
        dice_fn   = SoftDiceLoss().to(device)
        smooth_fn = BendingEnergyLoss().to(device)
        jac_fn    = JacobianRegLoss().to(device)

        roi_mask = fixed_mask if fixed_mask is not None else None

        if self.lambda_mind > 0:
            with torch.no_grad():
                mind_fixed = mind_fn.compute_descriptor(fixed)

        if self.lambda_lm > 0 and lm_mri is not None:
            sp = torch.tensor(self.spacing, dtype=torch.float32, device=device)

        gauss_kernel = None
        if self.ddf_smooth > 0:
            gauss_kernel = _build_gaussian_kernel_3d(
                self.ddf_smooth_sigma, device=device)

        optimizer = torch.optim.Adam([ddf], lr=lr)
        scheduler = None
        if self.cosine_lr and n_steps > 10:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_steps, eta_min=lr * 0.01)

        loss_history = []

        for step in range(n_steps):
            optimizer.zero_grad()
            moved = warp_image(moving, ddf)
            total_loss = torch.tensor(0.0, device=device)

            if self.lambda_ncc > 0:
                l_ncc = ncc_fn(moved, fixed, mask=roi_mask)
                total_loss = total_loss + self.lambda_ncc * l_ncc

            if self.lambda_mind > 0:
                mind_moved = mind_fn.compute_descriptor(moved)
                diff = (mind_moved - mind_fixed) ** 2
                if roi_mask is not None:
                    diff = diff * roi_mask
                    n_vox = roi_mask.sum().clamp(min=1.0) * diff.shape[1]
                    l_mind = diff.sum() / n_vox
                else:
                    l_mind = diff.mean()
                total_loss = total_loss + self.lambda_mind * l_mind

            if eff_lambda_dice > 0 and moving_mask is not None and fixed_mask is not None:
                moved_mask_w = warp_image(moving_mask, ddf)
                l_dice = dice_fn(moved_mask_w, fixed_mask)
                total_loss = total_loss + eff_lambda_dice * l_dice

            if self.lambda_smooth > 0:
                total_loss = total_loss + self.lambda_smooth * smooth_fn(ddf)

            if self.lambda_jac > 0:
                total_loss = total_loss + self.lambda_jac * jac_fn(ddf)

            if eff_lambda_lm > 0 and lm_mri is not None and lm_trus is not None:
                warped_lm = warp_points(lm_mri, ddf)
                diff_lm = (warped_lm - lm_trus) * sp
                diff_sq_lm = (diff_lm ** 2).sum(dim=-1)
                if self.lm_loss_type == 'geman_mcclure':
                    c2 = self.lm_robust_c ** 2
                    lm_loss_per = diff_sq_lm / (diff_sq_lm + c2)
                else:
                    lm_loss_per = diff_sq_lm
                if lm_weights is not None:
                    lm_loss_per = lm_loss_per * lm_weights
                if lm_valid is not None:
                    lm_loss_per = lm_loss_per * lm_valid.float()
                    n_v = lm_valid.float().sum().clamp(min=1.0)
                    l_lm = lm_loss_per.sum() / n_v
                else:
                    l_lm = lm_loss_per.mean()
                total_loss = total_loss + eff_lambda_lm * l_lm

            if eff_lambda_boundary > 0 and dist_map_t is not None and moving_mask is not None:
                moved_mask_soft = warp_image(moving_mask, ddf)
                l_boundary = (dist_map_t * moved_mask_soft).mean()
                total_loss = total_loss + eff_lambda_boundary * l_boundary

            if self.lambda_label_dice > 0 and moving_labels is not None and fixed_labels is not None:
                moved_labels_w = warp_image(moving_labels, ddf)
                eps = 1e-5
                inter = (moved_labels_w * fixed_labels).sum(dim=[2, 3, 4])
                union = moved_labels_w.sum(dim=[2, 3, 4]) + fixed_labels.sum(dim=[2, 3, 4])
                ch_valid = ((fixed_labels.sum(dim=[2, 3, 4]) > 10) &
                            (moving_labels.sum(dim=[2, 3, 4]) > 10)).float()
                dice_per_ch = (2 * inter + eps) / (union + eps)
                n_valid = ch_valid.sum().clamp(min=1.0)
                l_label_dice = 1.0 - (dice_per_ch * ch_valid).sum() / n_valid
                total_loss = total_loss + self.lambda_label_dice * l_label_dice

            if self.lambda_centroid > 0 and moving_labels is not None and fixed_labels is not None:
                if self.lambda_label_dice > 0:
                    mv_lbl_w = moved_labels_w
                else:
                    mv_lbl_w = warp_image(moving_labels, ddf)
                B, C, H, W, D = fixed_labels.shape
                hg = torch.arange(H, device=device, dtype=torch.float32).view(H, 1, 1).expand(H, W, D)
                wg = torch.arange(W, device=device, dtype=torch.float32).view(1, W, 1).expand(H, W, D)
                dg = torch.arange(D, device=device, dtype=torch.float32).view(1, 1, D).expand(H, W, D)
                centroid_losses = []
                for ch in range(C):
                    fx_ch = fixed_labels[:, ch]
                    mv_ch = mv_lbl_w[:, ch]
                    fx_mass = fx_ch.sum(dim=[1, 2, 3]).clamp(min=1.0)
                    mv_mass = mv_ch.sum(dim=[1, 2, 3]).clamp(min=1.0)
                    if fx_mass.max() < 10 or mv_mass.max() < 10:
                        continue
                    ch_mae = (torch.abs((fx_ch * hg).sum(dim=[1, 2, 3]) / fx_mass - (mv_ch * hg).sum(dim=[1, 2, 3]) / mv_mass) +
                              torch.abs((fx_ch * wg).sum(dim=[1, 2, 3]) / fx_mass - (mv_ch * wg).sum(dim=[1, 2, 3]) / mv_mass) +
                              torch.abs((fx_ch * dg).sum(dim=[1, 2, 3]) / fx_mass - (mv_ch * dg).sum(dim=[1, 2, 3]) / mv_mass)) / 3.0
                    centroid_losses.append(ch_mae.mean())
                if centroid_losses:
                    total_loss = total_loss + self.lambda_centroid * torch.stack(centroid_losses).mean()

            total_loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_([ddf], self.grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            if gauss_kernel is not None:
                with torch.no_grad():
                    for _ in range(self.ddf_smooth):
                        ddf.data = smooth_ddf(ddf.data, gauss_kernel)

            loss_history.append(total_loss.item())

            if self.verbose and (step % 10 == 0 or step == n_steps - 1):
                print(f"  {phase_name} step {step:3d}: loss={total_loss.item():.4f}")

        return ddf.detach(), loss_history

    def optimize(self,
                 initial_ddf:   torch.Tensor,
                 moving:        torch.Tensor,
                 fixed:         torch.Tensor,
                 moving_mask:   Optional[torch.Tensor] = None,
                 fixed_mask:    Optional[torch.Tensor] = None,
                 lm_mri:        Optional[torch.Tensor] = None,
                 lm_trus:       Optional[torch.Tensor] = None,
                 lm_valid:      Optional[torch.Tensor] = None,
                 lm_weights:    Optional[torch.Tensor] = None,
                 prior_ddf:     Optional[torch.Tensor] = None,
                 moving_labels: Optional[torch.Tensor] = None,
                 fixed_labels:  Optional[torch.Tensor] = None,
                 ) -> Dict[str, torch.Tensor]:
        """Run coarse-to-fine instance optimization."""
        device = initial_ddf.device
        full_size = initial_ddf.shape[2:]  # (H, W, D) = (128, 128, 64)
        s = self.coarse_scale
        coarse_size = (full_size[0] // s, full_size[1] // s, full_size[2] // s)

        # Precompute signed distance map for boundary loss
        dist_map_t = None
        if self.lambda_boundary > 0 and fixed_mask is not None:
            from scipy.ndimage import distance_transform_edt
            fm_np = fixed_mask[0, 0].cpu().numpy()
            dist_out = distance_transform_edt(fm_np == 0)
            dist_in = distance_transform_edt(fm_np > 0)
            signed_dist = dist_out - dist_in
            dist_map_t = torch.from_numpy(signed_dist.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)

        # ── Phase 1: Coarse ──
        if self.coarse_steps > 0:
            ddf_coarse = self._downsample(initial_ddf, coarse_size)
            scale_down = torch.tensor([
                coarse_size[0] / full_size[0],
                coarse_size[1] / full_size[1],
                coarse_size[2] / full_size[2],
            ], dtype=ddf_coarse.dtype, device=device).view(1, 3, 1, 1, 1)
            ddf_coarse = ddf_coarse * scale_down

            moving_c = self._downsample(moving, coarse_size)
            fixed_c = self._downsample(fixed, coarse_size)
            mm_c = self._downsample(moving_mask, coarse_size) if moving_mask is not None else None
            fm_c = self._downsample(fixed_mask, coarse_size) if fixed_mask is not None else None

            lm_mri_c, lm_trus_c = None, None
            if lm_mri is not None and lm_trus is not None:
                lm_scale = torch.tensor([
                    coarse_size[0] / full_size[0],
                    coarse_size[1] / full_size[1],
                    coarse_size[2] / full_size[2],
                ], dtype=lm_mri.dtype, device=device)
                lm_mri_c = lm_mri * lm_scale
                lm_trus_c = lm_trus * lm_scale

            dist_map_c = None
            if dist_map_t is not None:
                dist_map_c = self._downsample(dist_map_t, coarse_size)

            ml_c = self._downsample(moving_labels, coarse_size) if moving_labels is not None else None
            fl_c = self._downsample(fixed_labels, coarse_size) if fixed_labels is not None else None

            ddf_coarse_opt, coarse_history = self._run_phase(
                ddf_coarse, moving_c, fixed_c, mm_c, fm_c,
                lm_mri_c, lm_trus_c, lm_valid, lm_weights,
                self.coarse_steps, self.coarse_lr, "Coarse",
                dist_map_t=dist_map_c,
                moving_labels=ml_c, fixed_labels=fl_c)

            ddf_init_fine = self._upsample_ddf(ddf_coarse_opt, full_size)
        else:
            ddf_init_fine = initial_ddf
            coarse_history = []

        # ── Phase 2: Fine ──
        ddf_fine, fine_history = self._run_phase(
            ddf_init_fine, moving, fixed, moving_mask, fixed_mask,
            lm_mri, lm_trus, lm_valid, lm_weights,
            self.fine_steps, self.fine_lr, "Fine",
            dist_map_t=dist_map_t,
            override_lambda_lm=self.fine_lambda_lm,
            override_lambda_dice=self.fine_lambda_dice,
            override_lambda_boundary=self.fine_lambda_boundary,
            moving_labels=moving_labels, fixed_labels=fixed_labels)

        with torch.no_grad():
            moved_final = warp_image(moving, ddf_fine)
            moved_mask_final = None
            if moving_mask is not None:
                moved_mask_final = warp_label(moving_mask, ddf_fine)

        return {
            'ddf':            ddf_fine,
            'moved_image':    moved_final,
            'moved_mask':     moved_mask_final,
            'loss_history':   coarse_history + fine_history,
        }


def build_multires_optimizer(config: dict = None) -> MultiResolutionIO:
    """Factory function for MultiResolutionIO."""
    config = config or {}
    return MultiResolutionIO(
        coarse_steps  = config.get('io_coarse_steps',  50),
        fine_steps    = config.get('io_fine_steps',     150),
        coarse_scale  = config.get('io_coarse_scale',   2),
        coarse_lr     = config.get('io_coarse_lr',     0.005),
        fine_lr       = config.get('io_fine_lr',       0.003),
        lambda_ncc    = config.get('io_lambda_ncc',    1.0),
        lambda_mind   = config.get('io_lambda_mind',   2.0),
        lambda_dice   = config.get('io_lambda_dice',   1.0),
        lambda_smooth = config.get('io_lambda_smooth', 0.03),
        lambda_jac    = config.get('io_lambda_jac',    0.1),
        lambda_lm     = config.get('io_lambda_lm',     5.0),
        ncc_win       = config.get('io_ncc_win',       9),
        spacing       = config.get('spacing',          (0.75, 0.75, 1.25)),
        verbose       = config.get('io_verbose',       False),
        cosine_lr     = config.get('io_cosine_lr',     False),
        ddf_smooth    = config.get('io_ddf_smooth',    0),
        ddf_smooth_sigma = config.get('io_ddf_smooth_sigma', 1.0),
        grad_clip     = config.get('io_grad_clip',     0.0),
        fine_lambda_lm = config.get('io_fine_lambda_lm', None),
        fine_lambda_dice = config.get('io_fine_lambda_dice', None),
        fine_lambda_boundary = config.get('io_fine_lambda_boundary', None),
    )


def build_grad_projection_optimizer(config: dict = None) -> GradProjectionIO:
    """Factory function for GradProjectionIO."""
    config = config or {}
    return GradProjectionIO(
        n_steps       = config.get('io_steps',       200),
        lr            = config.get('io_lr',          0.003),
        lambda_ncc    = config.get('io_lambda_ncc',  1.0),
        lambda_mind   = config.get('io_lambda_mind', 2.0),
        lambda_dice   = config.get('io_lambda_dice', 1.0),
        lambda_smooth = config.get('io_lambda_smooth', 0.03),
        lambda_jac    = config.get('io_lambda_jac',  0.1),
        lambda_lm     = config.get('io_lambda_lm',   5.0),
        lambda_prior  = config.get('io_lambda_prior', 0.0),
        ncc_win       = config.get('io_ncc_win',     9),
        spacing       = config.get('spacing',        (0.75, 0.75, 1.25)),
        project_reg   = config.get('io_project_reg', False),
        cosine_lr     = config.get('io_cosine_lr',   False),
        verbose       = config.get('io_verbose',     False),
        ddf_smooth    = config.get('io_ddf_smooth',  0),
        ddf_smooth_sigma = config.get('io_ddf_smooth_sigma', 1.0),
    )
