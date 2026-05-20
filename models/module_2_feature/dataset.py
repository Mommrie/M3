"""
dataset.py
==========
μ-RegPro 数据集加载器 —— 专为 Module 2 Landmark Predictor 训练设计。

目录结构（输入）：
    data/crop_img/uRegPro/{train,val}/{case_id}/
        fixed.nii.gz        # TRUS (fixed)
        moving.nii.gz       # MRI (moving)
        fixed_mask.nii.gz   # TRUS 前列腺 Mask
        moving_mask.nii.gz  # MRI 前列腺 Mask
        landmarks.json      # MR + US landmark 坐标（体素，已裁剪对齐后）

Landmark 格式（landmarks.json）：
    {
        "mr": {"apex": [h, w, d], "base": [...], "lesion": [...], "urethra": [...]},
        "us": {"apex": [h, w, d], ...}
    }

Atlas 选择策略：
    - 'random':       训练时随机选择另一病例作为 Atlas（原有逻辑）
    - 'similar':      从预计算映射中取 top-1（确定性，适合 val）
    - 'similar_topk': 从 top-K 中随机采样（兼顾相似度+多样性，适合 train）
    - 'rag':          从 Module 1 RAG 预计算映射中选 TCIA atlas（Track B）
    - 'fixed:{id}':   固定某个 case 作为 atlas

使用示例：
    train_ds = URegProModule2Dataset('train', atlas_strategy='similar_topk',
                                     atlas_top_k=5, similarity_map_path='...')
    loader   = DataLoader(train_ds, batch_size=2, shuffle=True)
    batch    = next(iter(loader))
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import gaussian_filter, map_coordinates
import nibabel as nib


# ──────────────────────────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────────────────────────

PROJECT_ROOT    = Path(__file__).resolve().parent.parent.parent
CROP_ROOT       = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro'
LANDMARK_TYPES  = ['apex', 'base', 'lesion', 'urethra']
N_LANDMARKS     = 4
IMAGE_SIZE      = (128, 128, 64)
SPACING         = (0.75, 0.75, 1.25)   # μ-RegPro H, W, D mm/vx


# ──────────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────────

def load_nifti_as_tensor(path: str) -> torch.Tensor:
    """加载 NIfTI → float32 Tensor，增加 channel 维度 (1, H, W, D)"""
    arr = nib.load(path).get_fdata(dtype=np.float32)
    return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W, D)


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


def load_landmarks(json_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    加载 landmarks.json，返回体素坐标。

    landmarks.json 中坐标为 physical_mm，本函数自动转换为体素坐标。

    Returns:
        lm_mr:      (N_lm, 3) float32 MR landmark **体素**坐标
        lm_us:      (N_lm, 3) float32 US landmark **体素**坐标
        valid_mask: (N_lm,)   bool，urethra 可能缺失
    """
    with open(json_path) as f:
        data = json.load(f)

    mr_data = data.get('mr', {})
    us_data = data.get('us', {})

    lm_mr    = np.zeros((N_LANDMARKS, 3), dtype=np.float32)
    lm_us    = np.zeros((N_LANDMARKS, 3), dtype=np.float32)
    valid    = np.zeros(N_LANDMARKS, dtype=bool)

    for i, lm_type in enumerate(LANDMARK_TYPES):
        if lm_type in mr_data and lm_type in us_data:
            lm_mr[i]  = mr_data[lm_type]
            lm_us[i]  = us_data[lm_type]
            valid[i]  = True

    # 坐标系为 physical_mm → 转换为体素坐标
    coord_sys = data.get('coordinate_system', 'physical_mm')
    if coord_sys == 'physical_mm':
        lm_mr = _mm_to_vox(lm_mr)
        lm_us = _mm_to_vox(lm_us)

    return lm_mr, lm_us, valid


def normalize_image(x: torch.Tensor,
                    clip_range: Tuple[float, float] = (-1000, 3000)) -> torch.Tensor:
    """简单的强度归一化到 [0, 1]"""
    lo, hi = clip_range
    x = x.clamp(lo, hi)
    x = (x - lo) / (hi - lo + 1e-8)
    return x


# ──────────────────────────────────────────────────────────────────
# 数据集类
# ──────────────────────────────────────────────────────────────────

class URegProModule2Dataset(Dataset):
    """
    μ-RegPro Module 2 数据集。

    每个样本包含：
        new_mri:      (1, 128, 128, 64)  新病人 MRI
        new_trus:     (1, 128, 128, 64)  新病人 TRUS
        atlas_mri:    (1, 128, 128, 64)  Atlas MRI（另一病例）
        atlas_mask:   (1, 128, 128, 64)  Atlas MRI Mask
        patient_mask: (1, 128, 128, 64)  新病人 MRI Mask
        atlas_lm_mri: (N_lm, 3)          Atlas MR landmark 坐标
        gt_lm_mri:    (N_lm, 3)          GT MR landmark 坐标（新病人）
        gt_lm_trus:   (N_lm, 3)          GT US landmark 坐标（新病人）
        valid_mask:   (N_lm,)             Bool（urethra 是否有效）
        case_id:      str
        atlas_id:     str

    Args:
        split:              'train' | 'val'
        crop_root:          crop_img/uRegPro 目录
        augment:            是否做数据增强（仅 train）
        atlas_strategy:     'random' | 'similar' | 'similar_topk' | 'rag' | 'fixed:{id}'
        atlas_top_k:        similar_topk 时从 top-K 中随机采样
        similarity_map_path: 预计算相似度映射 JSON 路径（similar/similar_topk 用）
        rag_atlas_map_path: 预计算 RAG atlas 映射 JSON 路径（rag 用）
    """

    def __init__(self,
                 split:               str            = 'train',
                 crop_root:           Optional[Path] = None,
                 augment:             bool           = True,
                 aug_level:           str            = 'light',
                 atlas_strategy:      str            = 'random',
                 atlas_top_k:         int            = 5,
                 similarity_map_path: Optional[str]  = None,
                 rag_atlas_map_path:  Optional[str]  = None,
                 atlas_pool_splits:   Optional[List[str]] = None,
                 dino_feature_dir:    Optional[str]  = None,
                 seed:                int            = 42):
        self.split              = split
        self.crop_root          = crop_root or CROP_ROOT
        self.augment            = augment and (split in ['train', 'trainval_train'])
        self.aug_level          = aug_level
        self.atlas_strategy     = atlas_strategy
        self.atlas_top_k        = atlas_top_k
        self.rng                = random.Random(seed)
        self.dino_feature_dir   = Path(dino_feature_dir) if dino_feature_dir else None

        self.cases = self._scan_cases()

        # 预设固定 atlas 映射（val 时用）
        if atlas_strategy.startswith('fixed:'):
            fixed_id = atlas_strategy.split(':', 1)[1]
            self._fixed_atlas_id = fixed_id
        else:
            self._fixed_atlas_id = None

        self._case_id_list = [c['case_id'] for c in self.cases]
        self._case_dict    = {c['case_id']: c for c in self.cases}

        # 扩展 atlas 候选池：从其他 split 加载 cases（用于 cross-set atlas lookup）
        if atlas_pool_splits:
            for pool_split in atlas_pool_splits:
                pool_dir = self.crop_root / pool_split
                if not pool_dir.exists():
                    continue
                for case_dir in sorted(pool_dir.iterdir()):
                    if not case_dir.is_dir():
                        continue
                    cid = case_dir.name
                    if cid in self._case_dict:
                        continue  # 已有，跳过
                    required = ['fixed.nii.gz', 'moving.nii.gz',
                                'fixed_mask.nii.gz', 'moving_mask.nii.gz',
                                'landmarks.json']
                    if not all((case_dir / f).exists() for f in required):
                        continue
                    self._case_dict[cid] = {
                        'case_id':      cid,
                        'fixed_path':   str(case_dir / 'fixed.nii.gz'),
                        'moving_path':  str(case_dir / 'moving.nii.gz'),
                        'fixed_mask':   str(case_dir / 'fixed_mask.nii.gz'),
                        'moving_mask':  str(case_dir / 'moving_mask.nii.gz'),
                        'landmarks':    str(case_dir / 'landmarks.json'),
                    }
            n_pool = len(self._case_dict) - len(self.cases)
            if n_pool > 0:
                print(f"[Dataset] Added {n_pool} cases from {atlas_pool_splits} to atlas pool")

        # 加载预计算相似度映射
        self._similarity_map = None
        if atlas_strategy in ('similar', 'similar_topk'):
            if similarity_map_path is None:
                # 自动查找默认路径
                default_path = (self.crop_root.parent.parent / 'precomputed' /
                                f'uregpro_atlas_similarity_{split}.json')
                if default_path.exists():
                    similarity_map_path = str(default_path)
                else:
                    # 回退到 train 映射（val cases 的 atlas 也从 train 中选）
                    train_path = (self.crop_root.parent.parent / 'precomputed' /
                                  'uregpro_atlas_similarity_train.json')
                    if train_path.exists():
                        similarity_map_path = str(train_path)
            if similarity_map_path:
                with open(similarity_map_path) as f:
                    self._similarity_map = json.load(f)
                print(f"[Dataset] Loaded similarity map: {similarity_map_path} "
                      f"({len(self._similarity_map['mappings'])} query cases)")
            else:
                raise FileNotFoundError(
                    f"atlas_strategy='{atlas_strategy}' requires similarity_map_path. "
                    f"Run scripts/precompute_atlas_similarity.py first.")

        # 加载 RAG atlas 映射（Track B）
        self._rag_atlas_map = None
        self._tcia_case_dict = {}
        if atlas_strategy == 'rag':
            if rag_atlas_map_path is None:
                default_path = (self.crop_root.parent.parent / 'precomputed' /
                                'rag_atlas_mapping.json')
                if default_path.exists():
                    rag_atlas_map_path = str(default_path)
            if rag_atlas_map_path:
                with open(rag_atlas_map_path) as f:
                    self._rag_atlas_map = json.load(f)
                print(f"[Dataset] Loaded RAG atlas map: {rag_atlas_map_path}")
                # 预扫描 TCIA 目录，构建 TCIA case dict
                self._tcia_case_dict = self._scan_tcia_cases()
                print(f"[Dataset] TCIA atlas pool: {len(self._tcia_case_dict)} cases")
            else:
                raise FileNotFoundError(
                    f"atlas_strategy='rag' requires rag_atlas_map_path. "
                    f"Run scripts/precompute_rag_atlas_mapping.py first.")

    def _scan_cases(self) -> List[Dict]:
        """扫描 crop_root/{split}/ 下所有有效病例"""
        split_dir = self.crop_root / self.split
        if not split_dir.exists():
            raise FileNotFoundError(f"数据目录不存在: {split_dir}")

        cases = []
        for case_dir in sorted(split_dir.iterdir()):
            if not case_dir.is_dir():
                continue
            required = ['fixed.nii.gz', 'moving.nii.gz',
                        'fixed_mask.nii.gz', 'moving_mask.nii.gz',
                        'landmarks.json']
            if not all((case_dir / f).exists() for f in required):
                continue

            cases.append({
                'case_id':      case_dir.name,
                'fixed_path':   str(case_dir / 'fixed.nii.gz'),
                'moving_path':  str(case_dir / 'moving.nii.gz'),
                'fixed_mask':   str(case_dir / 'fixed_mask.nii.gz'),
                'moving_mask':  str(case_dir / 'moving_mask.nii.gz'),
                'landmarks':    str(case_dir / 'landmarks.json'),
            })

        if not cases:
            raise RuntimeError(f"在 {split_dir} 中未找到有效病例")
        return cases

    def _scan_tcia_cases(self) -> Dict[str, Dict]:
        """扫描 TCIA crop_img 目录，构建 atlas 候选池（Track B 用）"""
        tcia_root = self.crop_root.parent / 'TCIA'
        tcia_dict = {}
        for split in ['train', 'val']:
            split_dir = tcia_root / split
            if not split_dir.exists():
                continue
            for case_dir in sorted(split_dir.iterdir()):
                if not case_dir.is_dir():
                    continue
                # TCIA atlas 需要 MRI + mask + pseudo_landmarks
                required = ['moving.nii.gz', 'moving_mask.nii.gz',
                            'pseudo_landmarks.json']
                if not all((case_dir / f).exists() for f in required):
                    continue
                tcia_dict[case_dir.name] = {
                    'case_id':      case_dir.name,
                    'moving_path':  str(case_dir / 'moving.nii.gz'),
                    'moving_mask':  str(case_dir / 'moving_mask.nii.gz'),
                    'landmarks':    str(case_dir / 'pseudo_landmarks.json'),
                }
        return tcia_dict

    def _select_atlas(self, current_case_id: str) -> Dict:
        """
        选择 Atlas 病例（避免选自身）。

        策略：
            random:       随机选（原有逻辑）
            similar:      预计算 top-1（确定性）
            similar_topk: 预计算 top-K 随机采样
            rag:          RAG 映射指定的 atlas
            fixed:{id}:   固定 atlas
        """
        # 固定策略
        if self._fixed_atlas_id and self._fixed_atlas_id in self._case_dict:
            return self._case_dict[self._fixed_atlas_id]

        # similar / similar_topk 策略
        if self.atlas_strategy in ('similar', 'similar_topk'):
            return self._select_atlas_similar(current_case_id)

        # rag 策略
        if self.atlas_strategy == 'rag':
            return self._select_atlas_rag(current_case_id)

        # random 策略（默认）
        candidates = [c for c in self.cases if c['case_id'] != current_case_id]
        if not candidates:
            return self.cases[0]
        return self.rng.choice(candidates)

    def _select_atlas_similar(self, current_case_id: str) -> Dict:
        """从预计算相似度映射中选 atlas"""
        mappings = self._similarity_map['mappings']

        if current_case_id not in mappings:
            # 回退到随机
            candidates = [c for c in self.cases if c['case_id'] != current_case_id]
            return self.rng.choice(candidates) if candidates else self.cases[0]

        ranked = mappings[current_case_id]

        if self.atlas_strategy == 'similar':
            # top-1 确定性选择
            for r in ranked:
                if r['atlas_id'] in self._case_dict:
                    return self._case_dict[r['atlas_id']]
        else:
            # similar_topk: 从 top-K 中随机采样
            top_k_candidates = []
            for r in ranked[:self.atlas_top_k]:
                if r['atlas_id'] in self._case_dict:
                    top_k_candidates.append(self._case_dict[r['atlas_id']])
            if top_k_candidates:
                return self.rng.choice(top_k_candidates)

        # 回退
        candidates = [c for c in self.cases if c['case_id'] != current_case_id]
        return self.rng.choice(candidates) if candidates else self.cases[0]

    def _select_atlas_rag(self, current_case_id: str) -> Dict:
        """从 RAG 预计算映射中选 TCIA atlas（Track B）"""
        mappings = self._rag_atlas_map.get('mappings', {})

        if current_case_id not in mappings:
            # 回退到 uRegPro 随机
            candidates = [c for c in self.cases if c['case_id'] != current_case_id]
            return self.rng.choice(candidates) if candidates else self.cases[0]

        ranked = mappings[current_case_id]
        # 从 top-K 中选择可用的 TCIA case
        top_k_candidates = []
        for r in ranked[:self.atlas_top_k]:
            atlas_id = r['atlas_id']
            if atlas_id in self._tcia_case_dict:
                top_k_candidates.append(self._tcia_case_dict[atlas_id])

        if top_k_candidates:
            if len(top_k_candidates) == 1 or self.split == 'val':
                return top_k_candidates[0]
            return self.rng.choice(top_k_candidates)

        # 回退到 uRegPro 随机
        candidates = [c for c in self.cases if c['case_id'] != current_case_id]
        return self.rng.choice(candidates) if candidates else self.cases[0]

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> Dict:
        case     = self.cases[idx]
        atlas    = self._select_atlas(case['case_id'])

        # 加载新病人数据
        new_mri      = load_nifti_as_tensor(case['moving_path'])
        new_trus     = load_nifti_as_tensor(case['fixed_path'])
        patient_mask = load_nifti_as_tensor(case['moving_mask'])
        trus_mask    = load_nifti_as_tensor(case['fixed_mask'])

        # 加载 Atlas 数据
        atlas_mri    = load_nifti_as_tensor(atlas['moving_path'])
        atlas_mask   = load_nifti_as_tensor(atlas['moving_mask'])

        # 图像归一化（软组织窗 TRUS/MRI 均用 [0,1]）
        new_mri   = normalize_image(new_mri,   clip_range=(0.0, 1.0))
        new_trus  = normalize_image(new_trus,  clip_range=(0.0, 1.0))
        atlas_mri = normalize_image(atlas_mri, clip_range=(0.0, 1.0))

        # 加载 Landmarks
        gt_lm_mri, gt_lm_trus, valid = load_landmarks(case['landmarks'])
        atlas_lm_mr, _, _            = load_landmarks(atlas['landmarks'])

        # 数据增强（训练时）
        if self.augment:
            new_mri, new_trus, gt_lm_mri, gt_lm_trus = self._augment(
                new_mri, new_trus, gt_lm_mri, gt_lm_trus,
                level=self.aug_level,
            )

        result = {
            'new_mri':      new_mri,                              # (1, 128, 128, 64)
            'new_trus':     new_trus,                             # (1, 128, 128, 64)
            'atlas_mri':    atlas_mri,                            # (1, 128, 128, 64)
            'atlas_mask':   atlas_mask.float(),                   # (1, 128, 128, 64)
            'patient_mask': patient_mask.float(),                 # (1, 128, 128, 64)
            'moving_mask':  patient_mask.float(),                 # (1, 128, 128, 64) = MRI mask (for mask loss)
            'fixed_mask':   trus_mask.float(),                    # (1, 128, 128, 64) = TRUS mask (for mask loss)
            'atlas_lm_mri': torch.from_numpy(atlas_lm_mr),       # (N_lm, 3)
            'gt_lm_mri':    torch.from_numpy(gt_lm_mri),         # (N_lm, 3)
            'gt_lm_trus':   torch.from_numpy(gt_lm_trus),        # (N_lm, 3)
            'valid_mask':   torch.from_numpy(valid),              # (N_lm,) bool
            'case_id':      case['case_id'],
            'atlas_id':     atlas['case_id'],
        }

        # Load precomputed DINOv2 features if available
        if self.dino_feature_dir is not None:
            result.update(self._load_dino_features(
                case['case_id'], atlas['case_id'], self.split))

        return result

    def _load_dino_features(self, case_id: str, atlas_id: str,
                            case_split: str) -> Dict:
        """Load precomputed DINOv2 features for patient and atlas."""
        dino = {}
        # Patient features (from current split)
        mri_path = self.dino_feature_dir / case_split / case_id / 'dino_mri.npy'
        trus_path = self.dino_feature_dir / case_split / case_id / 'dino_trus.npy'

        if mri_path.exists():
            # (32, 32, 64, 64) float16 → (64, 32, 32, 64) float32 tensor
            dino['dino_mri'] = torch.from_numpy(
                np.load(str(mri_path)).astype(np.float32)).permute(3, 0, 1, 2)
            dino['dino_trus'] = torch.from_numpy(
                np.load(str(trus_path)).astype(np.float32)).permute(3, 0, 1, 2)

        # Atlas features (search in all splits)
        atlas_dino = None
        for search_split in ['train', 'val']:
            atlas_path = self.dino_feature_dir / search_split / atlas_id / 'dino_mri.npy'
            if atlas_path.exists():
                atlas_dino = torch.from_numpy(
                    np.load(str(atlas_path)).astype(np.float32)).permute(3, 0, 1, 2)
                break
        if atlas_dino is not None:
            dino['dino_atlas_mri'] = atlas_dino

        return dino

    @staticmethod
    def _augment(mri:     torch.Tensor,
                 trus:    torch.Tensor,
                 lm_mri:  np.ndarray,
                 lm_trus: np.ndarray,
                 level:   str = 'light') -> Tuple:
        """
        Multi-level data augmentation with landmark synchronization.

        Levels:
            'light':  W-flip + Gaussian noise (original behavior)
            'medium': + H-flip + intensity jitter + small elastic deformation
            'heavy':  + stronger elastic + affine (rotation/scale) + gamma

        All spatial transforms are applied identically to MRI and TRUS,
        with landmark coordinates updated accordingly.
        """
        _, H, W, D = mri.shape
        lm_mri  = lm_mri.copy()
        lm_trus = lm_trus.copy()

        # ── Level configs ──────────────────────────────────────────
        cfg = _AUG_CONFIGS.get(level, _AUG_CONFIGS['light'])

        # ── 1. Random flips (synchronized) ─────────────────────────
        if random.random() < cfg['flip_w_prob']:
            mri  = torch.flip(mri,  [2])
            trus = torch.flip(trus, [2])
            lm_mri[:, 1]  = (W - 1) - lm_mri[:, 1]
            lm_trus[:, 1] = (W - 1) - lm_trus[:, 1]

        if random.random() < cfg['flip_h_prob']:
            mri  = torch.flip(mri,  [1])
            trus = torch.flip(trus, [1])
            lm_mri[:, 0]  = (H - 1) - lm_mri[:, 0]
            lm_trus[:, 0] = (H - 1) - lm_trus[:, 0]

        # ── 2. Random affine (rotation + scale, synchronized) ──────
        if cfg['affine_prob'] > 0 and random.random() < cfg['affine_prob']:
            mri_np  = mri[0].numpy()   # (H, W, D)
            trus_np = trus[0].numpy()

            mri_np, trus_np, lm_mri, lm_trus = _apply_random_affine(
                mri_np, trus_np, lm_mri, lm_trus,
                max_rot_deg=cfg['affine_rot_deg'],
                scale_range=cfg['affine_scale_range'],
            )
            mri  = torch.from_numpy(mri_np).unsqueeze(0)
            trus = torch.from_numpy(trus_np).unsqueeze(0)

        # ── 3. Elastic deformation (synchronized) ──────────────────
        if cfg['elastic_prob'] > 0 and random.random() < cfg['elastic_prob']:
            mri_np  = mri[0].numpy()
            trus_np = trus[0].numpy()

            mri_np, trus_np, lm_mri, lm_trus = _apply_elastic_deformation(
                mri_np, trus_np, lm_mri, lm_trus,
                alpha=cfg['elastic_alpha'],
                sigma=cfg['elastic_sigma'],
            )
            mri  = torch.from_numpy(mri_np).unsqueeze(0)
            trus = torch.from_numpy(trus_np).unsqueeze(0)

        # ── 4. Intensity augmentation (independent per modality) ───
        if cfg['intensity_prob'] > 0 and random.random() < cfg['intensity_prob']:
            mri  = _augment_intensity(mri,  cfg['brightness_range'],
                                      cfg['contrast_range'], cfg['gamma_range'])
            trus = _augment_intensity(trus, cfg['brightness_range'],
                                      cfg['contrast_range'], cfg['gamma_range'])

        # ── 5. Gaussian noise (independent per modality) ───────────
        if cfg['noise_std'] > 0:
            mri  = mri  + torch.randn_like(mri)  * cfg['noise_std']
            trus = trus + torch.randn_like(trus) * cfg['noise_std']

        # Clamp to [0, 1]
        mri  = mri.clamp(0, 1)
        trus = trus.clamp(0, 1)

        return mri, trus, lm_mri, lm_trus


# ──────────────────────────────────────────────────────────────────
# Augmentation configs & helper functions
# ──────────────────────────────────────────────────────────────────

_AUG_CONFIGS = {
    'light': {
        'flip_w_prob':    0.5,
        'flip_h_prob':    0.0,
        'affine_prob':    0.0,
        'affine_rot_deg': 0,
        'affine_scale_range': (1.0, 1.0),
        'elastic_prob':   0.0,
        'elastic_alpha':  0,
        'elastic_sigma':  0,
        'intensity_prob': 0.0,
        'brightness_range': (0, 0),
        'contrast_range':   (1, 1),
        'gamma_range':      (1, 1),
        'noise_std':      0.02,
    },
    'medium': {
        'flip_w_prob':    0.5,
        'flip_h_prob':    0.3,
        'affine_prob':    0.3,
        'affine_rot_deg': 5,
        'affine_scale_range': (0.95, 1.05),
        'elastic_prob':   0.3,
        'elastic_alpha':  4.0,
        'elastic_sigma':  8.0,
        'intensity_prob': 0.5,
        'brightness_range': (-0.05, 0.05),
        'contrast_range':   (0.9, 1.1),
        'gamma_range':      (0.8, 1.2),
        'noise_std':      0.03,
    },
    'heavy': {
        'flip_w_prob':    0.5,
        'flip_h_prob':    0.4,
        'affine_prob':    0.5,
        'affine_rot_deg': 10,
        'affine_scale_range': (0.90, 1.10),
        'elastic_prob':   0.5,
        'elastic_alpha':  8.0,
        'elastic_sigma':  6.0,
        'intensity_prob': 0.7,
        'brightness_range': (-0.08, 0.08),
        'contrast_range':   (0.85, 1.15),
        'gamma_range':      (0.7, 1.3),
        'noise_std':      0.04,
    },
}


def _apply_random_affine(mri_np:    np.ndarray,
                         trus_np:   np.ndarray,
                         lm_mri:    np.ndarray,
                         lm_trus:   np.ndarray,
                         max_rot_deg: float = 5,
                         scale_range: tuple = (0.95, 1.05),
                         ) -> Tuple:
    """
    Apply random 3D affine (rotation around D-axis + isotropic scale)
    to both images and update landmark coordinates.

    Rotation is around the volume center to avoid translations.
    Only rotates around D-axis (axial plane) — anatomically meaningful.
    """
    H, W, D = mri_np.shape

    # Random rotation angle (degrees → radians)
    angle = np.radians(random.uniform(-max_rot_deg, max_rot_deg))
    scale = random.uniform(*scale_range)

    # Center of volume
    ch, cw = (H - 1) / 2.0, (W - 1) / 2.0

    # 2D rotation matrix in HW plane (around D-axis)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    # Forward mapping: new_coord = R @ (old_coord - center) * scale + center
    # For map_coordinates we need inverse: old_coord = R_inv @ (new_coord - center) / scale + center

    # Build coordinate grids for sampling
    h_coords, w_coords, d_coords = np.mgrid[0:H, 0:W, 0:D].astype(np.float64)

    # Shift to center
    h_c = h_coords - ch
    w_c = w_coords - cw

    # Inverse transform (to sample from original)
    h_src = ( cos_a * h_c + sin_a * w_c) / scale + ch
    w_src = (-sin_a * h_c + cos_a * w_c) / scale + cw
    d_src = d_coords  # D-axis unchanged

    coords = [h_src, w_src, d_src]

    # Warp images
    mri_out  = map_coordinates(mri_np,  coords, order=1, mode='nearest').astype(np.float32)
    trus_out = map_coordinates(trus_np, coords, order=1, mode='nearest').astype(np.float32)

    # Forward transform landmarks: new = R @ (old - center) * scale + center
    for lm in [lm_mri, lm_trus]:
        h_old = lm[:, 0] - ch
        w_old = lm[:, 1] - cw
        lm[:, 0] = (cos_a * h_old - sin_a * w_old) * scale + ch
        lm[:, 1] = (sin_a * h_old + cos_a * w_old) * scale + cw
        # Clamp to valid range
        lm[:, 0] = np.clip(lm[:, 0], 0, H - 1)
        lm[:, 1] = np.clip(lm[:, 1], 0, W - 1)
        lm[:, 2] = np.clip(lm[:, 2], 0, D - 1)

    return mri_out, trus_out, lm_mri, lm_trus


def _apply_elastic_deformation(mri_np:  np.ndarray,
                               trus_np: np.ndarray,
                               lm_mri:  np.ndarray,
                               lm_trus: np.ndarray,
                               alpha:   float = 4.0,
                               sigma:   float = 8.0,
                               ) -> Tuple:
    """
    Apply random elastic deformation to both images with landmark tracking.

    Uses a smooth random displacement field. Landmarks are updated by
    interpolating the forward displacement at their positions.

    Args:
        alpha: deformation magnitude (voxels)
        sigma: Gaussian smoothing sigma for displacement field
    """
    H, W, D = mri_np.shape

    # Generate smooth random displacement field
    dh = gaussian_filter(np.random.randn(H, W, D), sigma) * alpha
    dw = gaussian_filter(np.random.randn(H, W, D), sigma) * alpha
    dd = gaussian_filter(np.random.randn(H, W, D), sigma) * alpha * 0.5  # less D-axis deform

    # Build sampling coordinates (inverse mapping)
    h_coords, w_coords, d_coords = np.mgrid[0:H, 0:W, 0:D].astype(np.float64)
    h_src = h_coords + dh
    w_src = w_coords + dw
    d_src = d_coords + dd

    coords = [h_src, w_src, d_src]

    # Warp images
    mri_out  = map_coordinates(mri_np,  coords, order=1, mode='nearest').astype(np.float32)
    trus_out = map_coordinates(trus_np, coords, order=1, mode='nearest').astype(np.float32)

    # Update landmarks: interpolate displacement at landmark positions
    # The displacement field maps new_coord → old_coord (inverse).
    # For forward mapping of landmarks: new_lm = old_lm + displacement(old_lm)
    # But our field is defined as new_coord + disp = old_coord, so we need
    # to find where each old_lm maps to. Use the forward displacement:
    # Since src = orig + disp, a point at orig is now at a position where
    # src(new) = orig. We approximate by: new_lm ≈ old_lm + disp(old_lm)
    # (valid for small deformations).
    for lm in [lm_mri, lm_trus]:
        for i in range(len(lm)):
            hi, wi, di = int(round(lm[i, 0])), int(round(lm[i, 1])), int(round(lm[i, 2]))
            hi = np.clip(hi, 0, H - 1)
            wi = np.clip(wi, 0, W - 1)
            di = np.clip(di, 0, D - 1)
            # Forward displacement ≈ inverse of the sampling offset
            lm[i, 0] = np.clip(lm[i, 0] + dh[hi, wi, di], 0, H - 1)
            lm[i, 1] = np.clip(lm[i, 1] + dw[hi, wi, di], 0, W - 1)
            lm[i, 2] = np.clip(lm[i, 2] + dd[hi, wi, di], 0, D - 1)

    return mri_out, trus_out, lm_mri, lm_trus


def _augment_intensity(img:              torch.Tensor,
                       brightness_range: tuple = (-0.05, 0.05),
                       contrast_range:   tuple = (0.9, 1.1),
                       gamma_range:      tuple = (0.8, 1.2)) -> torch.Tensor:
    """
    Random intensity augmentation: brightness shift + contrast scale + gamma.
    Applied independently per modality to simulate cross-modal appearance variation.
    """
    # Brightness
    shift = random.uniform(*brightness_range)
    img = img + shift

    # Contrast (around mean)
    scale = random.uniform(*contrast_range)
    mean = img.mean()
    img = (img - mean) * scale + mean

    # Gamma correction (only for medium/heavy)
    if gamma_range != (1, 1):
        gamma = random.uniform(*gamma_range)
        img = img.clamp(0, 1).pow(gamma)

    return img


# ──────────────────────────────────────────────────────────────────
# 便捷函数
# ──────────────────────────────────────────────────────────────────

def build_dataloaders(
    batch_size: int = 2,
    num_workers: int = 2,
    crop_root: Optional[Path] = None,
    atlas_strategy_train: str = 'random',
    atlas_strategy_val: str = 'random',
    atlas_top_k: int = 5,
    similarity_map_path: Optional[str] = None,
    rag_atlas_map_path: Optional[str] = None,
    aug_level: str = 'light',
) -> Tuple[DataLoader, DataLoader]:
    """
    构建 train/val DataLoader。

    Args:
        atlas_strategy_train: train split 的 atlas 选择策略
        atlas_strategy_val:   val split 的 atlas 选择策略
        atlas_top_k:          similar_topk 时从 top-K 中采样
        aug_level:            'light' | 'medium' | 'heavy'

    Returns:
        (train_loader, val_loader)
    """
    train_ds = URegProModule2Dataset(
        'train', crop_root=crop_root, augment=True, aug_level=aug_level,
        atlas_strategy=atlas_strategy_train, atlas_top_k=atlas_top_k,
        similarity_map_path=similarity_map_path,
        rag_atlas_map_path=rag_atlas_map_path,
    )
    val_ds = URegProModule2Dataset(
        'val', crop_root=crop_root, augment=False,
        atlas_strategy=atlas_strategy_val, atlas_top_k=atlas_top_k,
        similarity_map_path=similarity_map_path,
        rag_atlas_map_path=rag_atlas_map_path,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)

    print(f'Train: {len(train_ds)} cases, Val: {len(val_ds)} cases')
    return train_loader, val_loader


# ──────────────────────────────────────────────────────────────────
# 单元测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    try:
        # 基本 random 策略测试
        train_ds = URegProModule2Dataset('train', augment=True,
                                         atlas_strategy='random')
        print(f'Train cases: {len(train_ds)}')

        sample = train_ds[0]
        print('Sample keys:', list(sample.keys()))
        for k, v in sample.items():
            if isinstance(v, torch.Tensor):
                print(f'  {k}: {v.shape} dtype={v.dtype}')
            else:
                print(f'  {k}: {v}')

        # DataLoader 测试
        loader = DataLoader(train_ds, batch_size=2, shuffle=True)
        batch  = next(iter(loader))
        print(f'\nBatch new_mri:    {batch["new_mri"].shape}')
        print(f'Batch gt_lm_mri:  {batch["gt_lm_mri"].shape}')
        print(f'Batch valid_mask: {batch["valid_mask"]}')

        # similar 策略测试（如果映射文件存在）
        sim_path = PROJECT_ROOT / 'data' / 'precomputed' / 'uregpro_atlas_similarity_train.json'
        if sim_path.exists():
            print('\n--- Testing similar strategy ---')
            ds_sim = URegProModule2Dataset('train', augment=False,
                                           atlas_strategy='similar',
                                           similarity_map_path=str(sim_path))
            s = ds_sim[0]
            print(f'  case={s["case_id"]}, atlas={s["atlas_id"]}')

            print('\n--- Testing similar_topk strategy ---')
            ds_topk = URegProModule2Dataset('train', augment=False,
                                            atlas_strategy='similar_topk',
                                            atlas_top_k=3,
                                            similarity_map_path=str(sim_path))
            for i in range(3):
                s = ds_topk[0]
                print(f'  trial {i}: case={s["case_id"]}, atlas={s["atlas_id"]}')

    except FileNotFoundError as e:
        print(f'数据目录不存在（正常，测试环境）: {e}')
