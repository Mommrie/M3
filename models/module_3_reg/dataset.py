"""
dataset.py
==========
Module 3 配准数据集加载器 —— μ-RegPro (128×128×64)。

目录结构：
    data/crop_img/uRegPro/{split}/{case_id}/
        moving.nii.gz       # MRI (moving image)
        fixed.nii.gz        # TRUS (fixed image)
        moving_mask.nii.gz  # MRI 前列腺 mask
        fixed_mask.nii.gz   # TRUS 前列腺 mask
        landmarks.json      # MR+US landmark（物理 mm 坐标）
        [prior_ddf.npy]     # 先验形变场（来自 Module 1 RAG，可选）

landmarks.json 格式：
    {
        "mr": {"apex": [h_mm, w_mm, d_mm], ...},
        "us": {"apex": [h_mm, w_mm, d_mm], ...},
        "coordinate_system": "physical_mm"
    }

Batch 字段：
    moving:      (1, H, W, D) float32 - MRI（归一化）
    fixed:       (1, H, W, D) float32 - TRUS（归一化）
    moving_mask: (1, H, W, D) float32 - MRI 前列腺 mask（二值）
    fixed_mask:  (1, H, W, D) float32 - TRUS 前列腺 mask（二值）
    lm_moving:   (N_lm, 3)   float32 - MRI landmark 体素坐标
    lm_fixed:    (N_lm, 3)   float32 - TRUS landmark 体素坐标
    valid_mask:  (N_lm,)     bool    - landmark 有效性（urethra 可能缺失）
    prior_ddf:   (3, H, W, D) float32 - 先验形变场（无则全零）
    case_id:     str

物理 spacing (mm/vx)：
    (H, W, D) = (0.75, 0.75, 1.25)

使用示例：
    ds = URegProModule3Dataset('train', augment=True)
    loader = DataLoader(ds, batch_size=2, shuffle=True)
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import RBFInterpolator
from torch.utils.data import Dataset, DataLoader
import nibabel as nib


# ──────────────────────────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────────────────────────

PROJECT_ROOT   = Path(__file__).resolve().parent.parent.parent
CROP_ROOT      = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro'
LANDMARK_TYPES = ['apex', 'base', 'lesion', 'urethra']
N_LANDMARKS    = 4
IMAGE_SIZE     = (128, 128, 64)
SPACING        = (0.75, 0.75, 1.25)   # H, W, D mm/vx


# ──────────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────────

def _load_nifti(path) -> torch.Tensor:
    """加载 NIfTI → (1, H, W, D) float32 Tensor"""
    arr = nib.load(str(path)).get_fdata(dtype=np.float32)
    return torch.from_numpy(arr).unsqueeze(0)


def _mm_to_vox(mm_coords: np.ndarray,
               spacing: tuple = SPACING) -> np.ndarray:
    """
    物理 mm 坐标 → 体素坐标。

    Args:
        mm_coords: (N, 3) 物理坐标 [h_mm, w_mm, d_mm]
        spacing:   (H_mm, W_mm, D_mm) mm/vx

    Returns:
        vox: (N, 3) 体素坐标
    """
    sp = np.array(spacing, dtype=np.float32)
    return mm_coords / sp


def _load_landmarks(json_path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    加载 landmarks.json，返回体素坐标。

    Returns:
        lm_mr:   (N_lm, 3) float32 MRI landmark 体素坐标
        lm_us:   (N_lm, 3) float32 TRUS landmark 体素坐标
        valid:   (N_lm,)   bool
    """
    with open(str(json_path)) as f:
        data = json.load(f)

    mr_data = data.get('mr', {})
    us_data = data.get('us', {})

    lm_mr  = np.zeros((N_LANDMARKS, 3), dtype=np.float32)
    lm_us  = np.zeros((N_LANDMARKS, 3), dtype=np.float32)
    valid  = np.zeros(N_LANDMARKS, dtype=bool)

    for i, lm_name in enumerate(LANDMARK_TYPES):
        mr_val = mr_data.get(lm_name)
        us_val = us_data.get(lm_name)
        if mr_val is not None and us_val is not None:
            lm_mr[i] = mr_val
            lm_us[i] = us_val
            valid[i] = True

    # 坐标系为 physical_mm → 转换为体素
    coord_sys = data.get('coordinate_system', 'physical_mm')
    if coord_sys == 'physical_mm':
        lm_mr = _mm_to_vox(lm_mr)
        lm_us = _mm_to_vox(lm_us)

    return lm_mr, lm_us, valid


def _normalize(img: torch.Tensor) -> torch.Tensor:
    """z-score 归一化（按 volume 统计）"""
    std = img.std()
    if std < 1e-6:
        return img - img.mean()
    return (img - img.mean()) / std


# ──────────────────────────────────────────────────────────────────
# 数据增强
# ──────────────────────────────────────────────────────────────────

def _spatial_augment_moving(moving, moving_mask, lm_moving, valid,
                             max_translate=5.0, max_rotate_deg=5.0,
                             max_scale=0.05):
    """
    Apply random spatial augmentation to moving image only.

    This changes the displacement field the model needs to predict,
    improving robustness to large/varied displacements.

    Data format:
        moving: (1, d0, d1, d2) tensor — NIfTI order (H, W, D)
        lm_moving: (N, 3) in voxel coords [d0, d1, d2]
    """
    import torch.nn.functional as F

    _, d0, d1, d2 = moving.shape  # (1, 128, 128, 64)

    # Random parameters
    t0 = random.uniform(-max_translate, max_translate)
    t1 = random.uniform(-max_translate, max_translate)
    t2 = random.uniform(-max_translate, max_translate)

    a0 = random.uniform(-max_rotate_deg, max_rotate_deg) * np.pi / 180
    a1 = random.uniform(-max_rotate_deg, max_rotate_deg) * np.pi / 180
    a2 = random.uniform(-max_rotate_deg, max_rotate_deg) * np.pi / 180

    s0 = 1.0 + random.uniform(-max_scale, max_scale)
    s1 = 1.0 + random.uniform(-max_scale, max_scale)
    s2 = 1.0 + random.uniform(-max_scale, max_scale)

    # Build rotation matrix (Rz * Ry * Rx) in (d0, d1, d2) space
    c0, s0_ = np.cos(a0), np.sin(a0)
    c1, s1_ = np.cos(a1), np.sin(a1)
    c2, s2_ = np.cos(a2), np.sin(a2)

    R0 = np.array([[1, 0, 0], [0, c0, -s0_], [0, s0_, c0]])
    R1 = np.array([[c1, 0, s1_], [0, 1, 0], [-s1_, 0, c1]])
    R2 = np.array([[c2, -s2_, 0], [s2_, c2, 0], [0, 0, 1]])
    R = R2 @ R1 @ R0
    S = np.diag([s0, s1, s2])
    A = R @ S  # 3x3 in (d0, d1, d2) space

    center = np.array([d0 / 2.0, d1 / 2.0, d2 / 2.0])
    t_vec = np.array([t0, t1, t2])

    # Transform landmarks: p' = A @ (p - center) + center + t
    lm_np = lm_moving.numpy().copy()
    new_lm = np.zeros_like(lm_np)
    for i in range(lm_np.shape[0]):
        new_lm[i] = A @ (lm_np[i] - center) + center + t_vec

    # For grid_sample: we need INVERSE mapping (output→input coords)
    # p_in = A_inv @ (p_out - center - t) + center
    A_inv = np.linalg.inv(A)

    # grid_sample 5D: input (N,C,d0,d1,d2), grid (N,d0,d1,d2,3)
    # grid[..., 0] → d2 (last dim), grid[..., 1] → d1, grid[..., 2] → d0
    # So grid_sample uses (x=d2, y=d1, z=d0) normalized to [-1, 1]
    sizes = np.array([d0, d1, d2], dtype=np.float64)

    # Build theta (3x4) for affine_grid in grid_sample's (x=d2, y=d1, z=d0) convention
    # Permutation from (d0,d1,d2) to (d2,d1,d0): swap axes 0 and 2
    P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float64)
    A_inv_gs = P @ A_inv @ P.T  # inverse affine in (d2,d1,d0) order
    t_gs = P @ t_vec
    center_gs = P @ center
    sizes_gs = np.array([d2, d1, d0], dtype=np.float64)

    # Voxel-space inverse: p_in_gs = A_inv_gs @ (p_out_gs - center_gs - t_gs) + center_gs
    #                    = A_inv_gs @ p_out_gs + (center_gs - A_inv_gs @ (center_gs + t_gs))
    M_vox = np.eye(4)
    M_vox[:3, :3] = A_inv_gs
    M_vox[:3, 3] = center_gs - A_inv_gs @ (center_gs + t_gs)

    # Convert voxel → normalized [-1,1]
    # norm = vox * 2/(size-1) - 1  and  vox = (norm+1)/2 * (size-1)
    D2N = np.eye(4)
    D2N[0, 0] = 2.0 / (sizes_gs[0] - 1); D2N[0, 3] = -1.0
    D2N[1, 1] = 2.0 / (sizes_gs[1] - 1); D2N[1, 3] = -1.0
    D2N[2, 2] = 2.0 / (sizes_gs[2] - 1); D2N[2, 3] = -1.0

    N2D = np.eye(4)
    N2D[0, 0] = (sizes_gs[0] - 1) / 2.0; N2D[0, 3] = (sizes_gs[0] - 1) / 2.0
    N2D[1, 1] = (sizes_gs[1] - 1) / 2.0; N2D[1, 3] = (sizes_gs[1] - 1) / 2.0
    N2D[2, 2] = (sizes_gs[2] - 1) / 2.0; N2D[2, 3] = (sizes_gs[2] - 1) / 2.0

    M_norm = D2N @ M_vox @ N2D

    theta = torch.from_numpy(M_norm[:3].astype(np.float32)).unsqueeze(0)  # (1, 3, 4)

    # affine_grid size matches (N, C, d0, d1, d2)
    grid = F.affine_grid(theta, [1, 1, d0, d1, d2], align_corners=True)
    moving_aug = F.grid_sample(moving.unsqueeze(0), grid, mode='bilinear',
                                padding_mode='zeros', align_corners=True).squeeze(0)
    mask_aug = F.grid_sample(moving_mask.unsqueeze(0), grid, mode='nearest',
                              padding_mode='zeros', align_corners=True).squeeze(0)

    return moving_aug, mask_aug, torch.from_numpy(new_lm.astype(np.float32))


def _augment(moving, fixed, moving_mask, fixed_mask,
             lm_moving, lm_fixed, valid,
             spatial_aug_prob=0.5):
    """
    数据增强（强度 + 可选空间变换）。

    强度：moving gamma 校正 + 高斯噪声。
    空间：随机仿射变换仅应用于 moving（改变配准位移量，提高鲁棒性）。
    """
    # ── Spatial augmentation (moving only) ──
    if random.random() < spatial_aug_prob:
        moving, moving_mask, lm_moving = _spatial_augment_moving(
            moving, moving_mask, lm_moving, valid,
            max_translate=4.0, max_rotate_deg=3.0, max_scale=0.03)

    # ── Intensity augmentation ──
    # moving: 随机 gamma 校正 [0.8, 1.2]
    if random.random() > 0.5:
        gamma = random.uniform(0.8, 1.2)
        img_min = moving.min()
        img_max = moving.max()
        if (img_max - img_min) > 1e-6:
            moving_norm = (moving - img_min) / (img_max - img_min)
            moving = moving_norm ** gamma * (img_max - img_min) + img_min

    # moving/fixed: 随机高斯噪声
    if random.random() > 0.5:
        moving = moving + torch.randn_like(moving) * 0.01
    if random.random() > 0.5:
        fixed  = fixed  + torch.randn_like(fixed)  * 0.01

    return moving, fixed, moving_mask, fixed_mask, lm_moving, lm_fixed, valid


# ──────────────────────────────────────────────────────────────────
# TPS Prior DDF Generation
# ──────────────────────────────────────────────────────────────────

def _generate_tps_prior(lm_mri: np.ndarray, lm_trus: np.ndarray,
                         valid: np.ndarray,
                         grid_shape: tuple = IMAGE_SIZE,
                         smoothing: float = 10.0,
                         noise_std_voxel: float = 0.0) -> np.ndarray:
    """
    Generate TPS-based prior DDF from landmark pairs.

    Args:
        lm_mri:   (N, 3) MRI landmarks in voxel coords
        lm_trus:  (N, 3) TRUS landmarks in voxel coords
        valid:    (N,) boolean mask for valid landmarks
        grid_shape: (H, W, D)
        smoothing: TPS smoothing (higher = smoother)
        noise_std_voxel: Gaussian noise added to landmarks (training augmentation)

    Returns:
        ddf: (3, H, W, D) displacement field in voxel units
    """
    valid_idx = np.where(valid)[0]
    if len(valid_idx) < 2:
        return np.zeros((3,) + grid_shape, dtype=np.float32)

    src = lm_mri[valid_idx].copy()
    tgt = lm_trus[valid_idx].copy()

    # Add noise to simulate M2 prediction errors
    if noise_std_voxel > 0:
        src = src + np.random.randn(*src.shape).astype(np.float32) * noise_std_voxel
        tgt = tgt + np.random.randn(*tgt.shape).astype(np.float32) * noise_std_voxel

    displacements = tgt - src
    degree = 1 if len(valid_idx) >= 4 else 0

    H, W, D = grid_shape
    stride = 4
    h_c = np.arange(0, H, stride, dtype=np.float32)
    w_c = np.arange(0, W, stride, dtype=np.float32)
    d_c = np.arange(0, D, stride, dtype=np.float32)
    grid = np.stack(np.meshgrid(h_c, w_c, d_c, indexing='ij'), axis=-1)
    grid_flat = grid.reshape(-1, 3)

    ddf_coarse = np.zeros((3, len(h_c), len(w_c), len(d_c)), dtype=np.float32)
    for axis in range(3):
        interp = RBFInterpolator(
            src, displacements[:, axis],
            kernel='thin_plate_spline',
            smoothing=smoothing,
            degree=degree,
        )
        ddf_coarse[axis] = interp(grid_flat).astype(np.float32).reshape(len(h_c), len(w_c), len(d_c))

    # Upsample to full resolution and clamp to reasonable range
    ddf_torch = torch.from_numpy(ddf_coarse).unsqueeze(0)
    ddf_full = F.interpolate(ddf_torch, size=grid_shape, mode='trilinear',
                              align_corners=True)
    # Clamp to prevent extreme extrapolation (max ±30 voxels)
    ddf_full = ddf_full.clamp(-30.0, 30.0)
    return ddf_full.squeeze(0).numpy()

class URegProModule3Dataset(Dataset):
    """
    μ-RegPro Module 3 配准数据集。

    Args:
        split:        'train' 或 'val'
        augment:      是否数据增强（仅 train 时 True）
        data_root:    可选，覆盖默认 CROP_ROOT
        use_prior_ddf: 是否加载先验形变场（prior_ddf.npy）
    """

    def __init__(self,
                 split:         str  = 'train',
                 augment:       bool = False,
                 data_root:     Optional[Path] = None,
                 use_prior_ddf: bool = False,
                 use_tps_prior: bool = False,
                 tps_smoothing: float = 10.0,
                 tps_noise_std: float = 0.0,
                 prior_dropout: float = 0.0):
        self.split         = split
        self.augment       = augment
        self.use_prior_ddf = use_prior_ddf
        self.use_tps_prior = use_tps_prior
        self.tps_smoothing = tps_smoothing
        self.tps_noise_std = tps_noise_std
        self.prior_dropout = prior_dropout  # probability of zeroing prior during training

        root = (data_root or CROP_ROOT) / split
        if not root.exists():
            raise FileNotFoundError(f'Dataset root not found: {root}')

        self.cases: List[Path] = sorted(root.glob('case*'))
        if len(self.cases) == 0:
            raise RuntimeError(f'No cases found in {root}')

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> Dict:
        case_dir = self.cases[idx]

        # ── 加载图像 ─────────────────────────────────────────────
        moving      = _load_nifti(case_dir / 'moving.nii.gz')
        fixed       = _load_nifti(case_dir / 'fixed.nii.gz')
        moving_mask = _load_nifti(case_dir / 'moving_mask.nii.gz')
        fixed_mask  = _load_nifti(case_dir / 'fixed_mask.nii.gz')

        # ── 归一化 ────────────────────────────────────────────────
        moving = _normalize(moving)
        fixed  = _normalize(fixed)

        # ── Mask 二值化 ───────────────────────────────────────────
        moving_mask = (moving_mask > 0.5).float()
        fixed_mask  = (fixed_mask  > 0.5).float()

        # ── Landmark ──────────────────────────────────────────────
        lm_path = case_dir / 'landmarks.json'
        if lm_path.exists():
            lm_mr, lm_us, valid = _load_landmarks(lm_path)
            lm_moving = torch.from_numpy(lm_mr)  # (N, 3) 体素坐标
            lm_fixed  = torch.from_numpy(lm_us)
            valid_mask = torch.from_numpy(valid)
        else:
            # No landmarks (e.g., test set) — return zeros with all-invalid mask
            lm_moving = torch.zeros(N_LANDMARKS, 3)
            lm_fixed  = torch.zeros(N_LANDMARKS, 3)
            valid_mask = torch.zeros(N_LANDMARKS, dtype=torch.bool)

        # ── 先验形变场 ────────────────────────────────────────────
        if self.use_tps_prior:
            # Generate TPS DDF from landmarks (with optional noise for training)
            noise = self.tps_noise_std if self.augment else 0.0
            prior_ddf = torch.from_numpy(
                _generate_tps_prior(
                    lm_mr, lm_us, valid,
                    grid_shape=IMAGE_SIZE,
                    smoothing=self.tps_smoothing,
                    noise_std_voxel=noise,
                )
            )
        elif self.use_prior_ddf:
            prior_path = case_dir / 'prior_ddf.npy'
            if prior_path.exists():
                prior_ddf = torch.from_numpy(
                    np.load(str(prior_path)).astype(np.float32)
                )  # (3, H, W, D)
            else:
                prior_ddf = torch.zeros(3, *IMAGE_SIZE)
        else:
            prior_ddf = torch.zeros(3, *IMAGE_SIZE)

        # Prior dropout: randomly zero out prior during training for robustness
        if self.augment and self.prior_dropout > 0 and torch.rand(1).item() < self.prior_dropout:
            prior_ddf = torch.zeros(3, *IMAGE_SIZE)

        # ── 数据增强 ──────────────────────────────────────────────
        if self.augment:
            moving, fixed, moving_mask, fixed_mask, \
                lm_moving, lm_fixed, valid_mask = \
                _augment(moving, fixed, moving_mask, fixed_mask,
                         lm_moving, lm_fixed, valid_mask)

        return {
            'moving':      moving,       # (1, H, W, D)
            'fixed':       fixed,        # (1, H, W, D)
            'moving_mask': moving_mask,  # (1, H, W, D)
            'fixed_mask':  fixed_mask,   # (1, H, W, D)
            'lm_moving':   lm_moving,    # (N_lm, 3)
            'lm_fixed':    lm_fixed,     # (N_lm, 3)
            'valid_mask':  valid_mask,   # (N_lm,) bool
            'prior_ddf':   prior_ddf,    # (3, H, W, D)
            'case_id':     case_dir.name,
        }


# ──────────────────────────────────────────────────────────────────
# DataLoader 工厂
# ──────────────────────────────────────────────────────────────────

def build_dataloaders(
    batch_size:     int  = 2,
    num_workers:    int  = 2,
    use_prior_ddf:  bool = False,
    train_root:     Optional[Path] = None,
    val_root:       Optional[Path] = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    构建 Module 3 训练/验证 DataLoader。

    Returns:
        (train_loader, val_loader)
    """
    train_ds = URegProModule3Dataset(
        split='train', augment=True,
        data_root=train_root, use_prior_ddf=use_prior_ddf,
    )
    val_ds = URegProModule3Dataset(
        split='val', augment=False,
        data_root=val_root, use_prior_ddf=use_prior_ddf,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1,
        shuffle=False, num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    ds = URegProModule3Dataset('train', augment=True)
    print(f'Train cases: {len(ds)}')

    batch = ds[0]
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f'  {k:12s}: {v.shape}  dtype={v.dtype}')
        else:
            print(f'  {k:12s}: {v}')

    # Landmark 合理性检查
    lm_mv = batch['lm_moving'].numpy()
    lm_fx = batch['lm_fixed'].numpy()
    sp = np.array(SPACING)
    for i, nm in enumerate(LANDMARK_TYPES):
        if batch['valid_mask'][i]:
            tre = np.linalg.norm((lm_mv[i] - lm_fx[i]) * sp)
            print(f'  TRE {nm}: {tre:.2f} mm')

    # DataLoader
    train_loader, val_loader = build_dataloaders(batch_size=2)
    b = next(iter(train_loader))
    print(f'\nDataLoader batch moving: {b["moving"].shape}')
    print(f'DataLoader batch prior_ddf: {b["prior_ddf"].shape}')
    print(f'Val cases: {len(val_loader.dataset)}')
