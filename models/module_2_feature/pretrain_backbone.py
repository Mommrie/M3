"""
pretrain_backbone.py
====================
Self-supervised backbone pretraining using TCIA 641 cases.

Pretext task: Cross-modal VICReg (Variance-Invariance-Covariance Regularization)
  - For each patient, backbone encodes both MRI and TRUS
  - Global average pooled features are projected to embedding space
  - Invariance: same-patient MRI↔TRUS embeddings should be similar
  - Variance: each embedding dimension should maintain high variance (prevents collapse)
  - Covariance: embedding dimensions should be decorrelated (prevents redundancy)

Why VICReg over SimCLR:
  - No explicit negatives needed → works well with small batch sizes
  - More stable training with 3D medical volumes
  - Simpler implementation

Usage:
    # Standard pretraining (TCIA 641 cases)
    CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n mic python \\
        models/module_2_feature/pretrain_backbone.py --epochs 100

    # Include uRegPro cases (641+73=714 total)
    CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n mic python \\
        models/module_2_feature/pretrain_backbone.py --include_uregpro

    # Quick test
    CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n mic python \\
        models/module_2_feature/pretrain_backbone.py --epochs 3 --batch_size 2
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ──────────────────────────────────────────────────────────────────
# 路径设置
# ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import nibabel as nib
from models.module_2_feature.backbone import build_backbone
from models.module_3_reg.losses import MIND_SSC


# ──────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────

class TCIASSLDataset(Dataset):
    """
    Multi-source dataset for self-supervised pretraining.
    Returns cross-modal pairs with random augmentations.

    Data sources:
    - TCIA: MRI ↔ TRUS (641 cases, original cross-modal pair)
    - uRegPro: MRI ↔ TRUS (73 cases, same modality pair)
    - MSD Prostate: T2 ↔ ADC (48 cases, prostate MRI cross-modal)
    - BraTS 2021: T1 ↔ T2 (1251 cases, brain MRI cross-modal)

    Each case provides a natural cross-modal positive pair.
    """

    REQUIRED_FILES = ['moving.nii.gz', 'fixed.nii.gz']  # modality A, modality B

    def __init__(self,
                 crop_root: Path = None,
                 splits: list = None,
                 augment: bool = True,
                 include_uregpro: bool = False,
                 include_external: list = None,
                 ssl_pretrain_root: Path = None,
                 noise_std: float = 0.03):
        """
        Args:
            include_external: list of external dataset names to include,
                e.g. ['MSD_Prostate', 'BraTS2021']
            ssl_pretrain_root: root dir for preprocessed external data
        """
        super().__init__()
        self.augment = augment
        self.noise_std = noise_std

        crop_root = crop_root or PROJECT_ROOT / 'data' / 'crop_img'
        ssl_pretrain_root = ssl_pretrain_root or PROJECT_ROOT / 'data' / 'ssl_pretrain'
        splits = splits or ['train', 'val', 'test']
        include_external = include_external or []

        self.cases = []

        # TCIA cases (641 total)
        for split in splits:
            split_dir = crop_root / 'TCIA' / split
            if not split_dir.exists():
                continue
            for case_dir in sorted(split_dir.iterdir()):
                if not case_dir.is_dir():
                    continue
                if all((case_dir / f).exists() for f in self.REQUIRED_FILES):
                    self.cases.append({'case_id': case_dir.name, 'dir': case_dir,
                                       'source': 'TCIA'})

        # Optionally include uRegPro (73 cases, no landmarks used here)
        if include_uregpro:
            for split in ['train', 'val']:
                split_dir = crop_root / 'uRegPro' / split
                if not split_dir.exists():
                    continue
                for case_dir in sorted(split_dir.iterdir()):
                    if not case_dir.is_dir():
                        continue
                    if all((case_dir / f).exists() for f in self.REQUIRED_FILES):
                        self.cases.append({'case_id': case_dir.name, 'dir': case_dir,
                                           'source': 'uRegPro'})

        # External datasets (preprocessed to standard format)
        for ext_name in include_external:
            ext_dir = ssl_pretrain_root / ext_name
            if not ext_dir.exists():
                print(f'  WARN: External dataset {ext_name} not found at {ext_dir}')
                continue
            n_ext = 0
            for case_dir in sorted(ext_dir.iterdir()):
                if not case_dir.is_dir():
                    continue
                if all((case_dir / f).exists() for f in self.REQUIRED_FILES):
                    self.cases.append({'case_id': case_dir.name, 'dir': case_dir,
                                       'source': ext_name})
                    n_ext += 1
            print(f'  External [{ext_name}]: {n_ext} cases loaded')

    def __len__(self):
        return len(self.cases)

    @staticmethod
    def _load_nifti(path):
        arr = nib.load(str(path)).get_fdata(dtype=np.float32)
        return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W, D)

    @staticmethod
    def _normalize(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-8)

    def _augment_pair(self, mri, trus):
        """Apply synchronized spatial augmentations + independent intensity augmentations."""
        # Random flip along W axis (50%)
        if torch.rand(1).item() < 0.5:
            mri = torch.flip(mri, [2])
            trus = torch.flip(trus, [2])

        # Random flip along H axis (30%)
        if torch.rand(1).item() < 0.3:
            mri = torch.flip(mri, [1])
            trus = torch.flip(trus, [1])

        # Independent Gaussian noise
        if self.noise_std > 0:
            mri = mri + torch.randn_like(mri) * self.noise_std
            trus = trus + torch.randn_like(trus) * self.noise_std

        # Independent intensity jittering (scale + shift per modality)
        scale_m = 0.9 + torch.rand(1).item() * 0.2   # [0.9, 1.1]
        shift_m = -0.05 + torch.rand(1).item() * 0.1  # [-0.05, 0.05]
        mri = (mri * scale_m + shift_m).clamp(0, 1)

        scale_t = 0.9 + torch.rand(1).item() * 0.2
        shift_t = -0.05 + torch.rand(1).item() * 0.1
        trus = (trus * scale_t + shift_t).clamp(0, 1)

        return mri, trus

    def __getitem__(self, idx):
        case = self.cases[idx]
        case_dir = case['dir']

        mri = self._load_nifti(case_dir / 'moving.nii.gz')
        trus = self._load_nifti(case_dir / 'fixed.nii.gz')

        mri = self._normalize(mri)
        trus = self._normalize(trus)

        if self.augment:
            mri, trus = self._augment_pair(mri, trus)

        return {'mri': mri, 'trus': trus, 'case_id': case['case_id']}


# ──────────────────────────────────────────────────────────────────
# Projection Head
# ──────────────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    """3-layer MLP projection head for VICReg."""

    def __init__(self, feat_dim: int = 64, hidden_dim: int = 256, proj_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x):
        """x: (B, feat_dim) → (B, proj_dim)"""
        return self.mlp(x)


# ──────────────────────────────────────────────────────────────────
# VICReg Loss
# ──────────────────────────────────────────────────────────────────

class VICRegLoss(nn.Module):
    """
    Variance-Invariance-Covariance Regularization.

    No explicit negatives. Three terms:
      - Invariance: MSE between paired embeddings (same patient, cross-modal)
      - Variance: std of each dimension >= target (prevents collapse)
      - Covariance: off-diagonal covariance → 0 (prevents redundancy)
    """

    def __init__(self,
                 lambda_inv: float = 25.0,
                 lambda_var: float = 25.0,
                 lambda_cov: float = 1.0,
                 var_target: float = 1.0):
        super().__init__()
        self.lambda_inv = lambda_inv
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        self.var_target = var_target

    def forward(self, z1: torch.Tensor, z2: torch.Tensor):
        """
        Args:
            z1, z2: (N, D) embeddings (NOT L2-normalized)

        Returns:
            loss: scalar
            details: dict with individual loss components
        """
        N, D = z1.shape

        # ── Invariance ──
        inv_loss = F.mse_loss(z1, z2)

        # ── Variance ──
        z1_std = torch.sqrt(z1.var(dim=0) + 1e-4)
        z2_std = torch.sqrt(z2.var(dim=0) + 1e-4)
        var_loss = (F.relu(self.var_target - z1_std).mean() +
                    F.relu(self.var_target - z2_std).mean())

        # ── Covariance ──
        z1_c = z1 - z1.mean(dim=0)
        z2_c = z2 - z2.mean(dim=0)

        cov1 = (z1_c.T @ z1_c) / max(N - 1, 1)  # (D, D)
        cov2 = (z2_c.T @ z2_c) / max(N - 1, 1)

        # Sum of squared off-diagonal elements, normalized by D
        off_diag1 = (cov1.pow(2).sum() - cov1.diagonal().pow(2).sum()) / D
        off_diag2 = (cov2.pow(2).sum() - cov2.diagonal().pow(2).sum()) / D
        cov_loss = off_diag1 + off_diag2

        loss = (self.lambda_inv * inv_loss +
                self.lambda_var * var_loss +
                self.lambda_cov * cov_loss)

        return loss, {
            'inv': inv_loss.item(),
            'var': var_loss.item(),
            'cov': cov_loss.item(),
        }


# ──────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────

def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')

    # ── Dataset ──
    external_datasets = []
    if args.include_msd_prostate:
        external_datasets.append('MSD_Prostate')
    if args.include_brats:
        external_datasets.append('BraTS2021')

    dataset = TCIASSLDataset(
        augment=True,
        include_uregpro=args.include_uregpro,
        include_external=external_datasets if external_datasets else None,
    )
    # Report data composition
    source_counts = {}
    for c in dataset.cases:
        src = c.get('source', 'unknown')
        source_counts[src] = source_counts.get(src, 0) + 1
    print(f'SSL dataset: {len(dataset)} cases')
    for src, cnt in sorted(source_counts.items()):
        print(f'  {src}: {cnt}')

    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, num_workers=4,
                        pin_memory=True, drop_last=True)

    # ── Model ──
    in_channels = 13 if args.use_mind else 1
    backbone = build_backbone(args.backbone, feat_dim=args.feat_dim,
                              in_channels=in_channels).to(device)
    projector = ProjectionHead(
        feat_dim=args.feat_dim,
        hidden_dim=args.hidden_dim,
        proj_dim=args.proj_dim,
    ).to(device)

    # MIND-SSC preprocessor (if enabled)
    mind_ssc = MIND_SSC(delta=1, sigma=0.8).to(device) if args.use_mind else None
    if args.use_mind:
        print(f'MIND-SSC preprocessing: ENABLED ({in_channels}ch backbone input)')

    n_bb = sum(p.numel() for p in backbone.parameters())
    n_proj = sum(p.numel() for p in projector.parameters())
    print(f'Backbone: {n_bb/1e3:.1f}K params | Projector: {n_proj/1e3:.1f}K params')

    # ── Loss ──
    criterion = VICRegLoss(
        lambda_inv=args.lambda_inv,
        lambda_var=args.lambda_var,
        lambda_cov=args.lambda_cov,
    )

    # ── Optimizer ──
    params = list(backbone.parameters()) + list(projector.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # ── Checkpoint dir ──
    save_dir = PROJECT_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── CSV log ──
    csv_path = save_dir / 'train_log.csv'
    csv_fields = ['epoch', 'loss', 'inv', 'var', 'cov', 'lr']
    with open(csv_path, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    # ── Resume ──
    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        backbone.load_state_dict(ckpt['backbone'])
        projector.load_state_dict(ckpt['projector'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        print(f'Resumed from epoch {ckpt["epoch"]}')

    # ── Training loop ──
    best_loss = float('inf')

    for epoch in range(start_epoch, args.epochs + 1):
        backbone.train()
        projector.train()

        epoch_loss = 0.0
        epoch_inv = 0.0
        epoch_var = 0.0
        epoch_cov = 0.0
        n_batches = 0
        t0 = time.time()

        for batch in loader:
            mri = batch['mri'].to(device)    # (B, 1, 128, 128, 64)
            trus = batch['trus'].to(device)  # (B, 1, 128, 128, 64)

            # MIND-SSC preprocessing: concatenate [raw, MIND-SSC] → (B, 13, H, W, D)
            if mind_ssc is not None:
                with torch.no_grad():
                    mind_mri = mind_ssc.compute_descriptor(mri)
                    mind_trus = mind_ssc.compute_descriptor(trus)
                mri = torch.cat([mri, mind_mri], dim=1)
                trus = torch.cat([trus, mind_trus], dim=1)

            # Forward through shared backbone
            feat_mri = backbone(mri)    # (B, C, 32, 32, 16)
            feat_trus = backbone(trus)  # (B, C, 32, 32, 16)

            # Global average pool → (B, C)
            g_mri = feat_mri.mean(dim=(2, 3, 4))
            g_trus = feat_trus.mean(dim=(2, 3, 4))

            # Project
            z_mri = projector(g_mri)    # (B, proj_dim)
            z_trus = projector(g_trus)  # (B, proj_dim)

            # VICReg loss
            loss, details = criterion(z_mri, z_trus)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_inv += details['inv']
            epoch_var += details['var']
            epoch_cov += details['cov']
            n_batches += 1

        scheduler.step()

        n = max(n_batches, 1)
        avg_loss = epoch_loss / n
        avg_inv = epoch_inv / n
        avg_var = epoch_var / n
        avg_cov = epoch_cov / n
        lr = scheduler.get_last_lr()[0]
        elapsed = time.time() - t0

        print(f'[Ep {epoch:4d}/{args.epochs}] loss={avg_loss:.4f} '
              f'(inv={avg_inv:.4f} var={avg_var:.4f} cov={avg_cov:.4f}) '
              f'| lr={lr:.2e} | {elapsed:.0f}s')

        # CSV log
        with open(csv_path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=csv_fields).writerow({
                'epoch': epoch, 'loss': f'{avg_loss:.6f}',
                'inv': f'{avg_inv:.6f}', 'var': f'{avg_var:.6f}',
                'cov': f'{avg_cov:.6f}', 'lr': f'{lr:.2e}',
            })

        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'backbone': backbone.state_dict(),
                'projector': projector.state_dict(),
                'epoch': epoch,
                'loss': avg_loss,
                'args': vars(args),
            }, save_dir / 'best.pth')

        # Save last (every epoch)
        torch.save({
            'backbone': backbone.state_dict(),
            'projector': projector.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'epoch': epoch,
            'loss': avg_loss,
            'args': vars(args),
        }, save_dir / 'last.pth')

    print(f'\nPretraining complete. Best loss: {best_loss:.4f}')
    print(f'Backbone checkpoint: {save_dir / "best.pth"}')


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Self-supervised backbone pretraining (VICReg)')
    # Training
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--wd', type=float, default=1e-4)
    # Architecture
    p.add_argument('--backbone', type=str, default='conv3d')
    p.add_argument('--feat_dim', type=int, default=64)
    p.add_argument('--hidden_dim', type=int, default=256)
    p.add_argument('--proj_dim', type=int, default=128)
    # VICReg hyperparams
    p.add_argument('--lambda_inv', type=float, default=25.0)
    p.add_argument('--lambda_var', type=float, default=25.0)
    p.add_argument('--lambda_cov', type=float, default=1.0)
    # Data
    p.add_argument('--include_uregpro', action='store_true',
                   help='Include uRegPro 73 cases for pretraining (total 714)')
    p.add_argument('--include_msd_prostate', action='store_true',
                   help='Include MSD Prostate 48 cases (T2↔ADC cross-modal)')
    p.add_argument('--include_brats', action='store_true',
                   help='Include BraTS 2021 ~1251 cases (T1↔T2 cross-modal)')
    p.add_argument('--use_mind', action='store_true',
                   help='Use MIND-SSC preprocessing (13ch backbone input)')
    # Checkpoint
    p.add_argument('--save_dir', type=str, default='checkpoints/pretrain_ssl')
    p.add_argument('--resume', type=str, default=None,
                   help='Resume from checkpoint path')
    return p.parse_args()


if __name__ == '__main__':
    train(parse_args())
