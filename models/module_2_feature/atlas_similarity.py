"""
atlas_similarity.py
====================
Track A 核心：uRegPro 内部前列腺形状相似度计算。

从 moving_mask.nii.gz 提取 9 维几何特征向量，z-score 归一化后
用 cosine similarity 计算两两相似度，为每个 case 排序最相似 atlas。

特征向量 (9,):
    [volume/100K, sphericity, elongation/5,
     axis_0/100, axis_1/100, axis_2/100,
     centroid_h/128, centroid_w/128, centroid_d/64]

使用示例：
    computer = ProstateSimilarityComputer()
    mapping = computer.compute_pairwise_similarity(case_dirs)
    computer.save_mapping(mapping, 'data/precomputed/uregpro_atlas_similarity.json')
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import ndimage
from sklearn.decomposition import PCA

import nibabel as nib


# ──────────────────────────────────────────────────────────────────
# 特征提取
# ──────────────────────────────────────────────────────────────────

def extract_features(mask_path: Union[str, Path],
                     meta_path: Union[str, Path]) -> np.ndarray:
    """
    从 moving_mask.nii.gz + meta.json 提取 9 维几何特征。

    Args:
        mask_path: moving_mask.nii.gz 路径
        meta_path: meta.json 路径

    Returns:
        features: (9,) float64 特征向量
    """
    # 加载 mask
    mask = nib.load(str(mask_path)).get_fdata(dtype=np.float32)
    mask = (mask > 0).astype(np.uint8)

    if mask.sum() == 0:
        raise ValueError(f"Mask is empty: {mask_path}")

    # 读 spacing
    with open(str(meta_path)) as f:
        meta = json.load(f)
    spacing = np.array(meta['unified_spacing'], dtype=np.float64)  # [H, W, D] mm

    # 前景体素坐标
    points = np.argwhere(mask > 0)  # (N, 3) in voxel [H, W, D]

    # ── 1. 体积 (mm^3) ────────────────────────────────────────────
    voxel_volume = float(np.prod(spacing))
    volume = float(mask.sum()) * voxel_volume

    # ── 2. 表面积 (梯度近似) ──────────────────────────────────────
    gx = np.abs(np.diff(mask.astype(np.float32), axis=0, prepend=0))
    gy = np.abs(np.diff(mask.astype(np.float32), axis=1, prepend=0))
    gz = np.abs(np.diff(mask.astype(np.float32), axis=2, prepend=0))
    area_yz = spacing[1] * spacing[2]
    area_xz = spacing[0] * spacing[2]
    area_xy = spacing[0] * spacing[1]
    surface_area = float(gx.sum() * area_yz + gy.sum() * area_xz + gz.sum() * area_xy)

    # ── 3. 球形度 ─────────────────────────────────────────────────
    if surface_area > 0:
        sphericity = (np.pi ** (1/3) * (6 * volume) ** (2/3)) / surface_area
        sphericity = min(sphericity, 1.0)
    else:
        sphericity = 0.0

    # ── 4. PCA 主轴 ───────────────────────────────────────────────
    points_phys = points * spacing  # 转物理坐标
    centroid_phys = points_phys.mean(axis=0)
    points_centered = points_phys - centroid_phys
    cov = np.cov(points_centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # 降序
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    axis_lengths = 2.0 * np.sqrt(np.maximum(eigenvalues, 1e-6))  # (3,) mm

    # ── 5. 伸长比 ─────────────────────────────────────────────────
    elongation = axis_lengths[0] / axis_lengths[2] if axis_lengths[2] > 0 else 1.0

    # ── 6. 质心 (体素空间) ────────────────────────────────────────
    centroid_vox = points.mean(axis=0)  # (3,) [H, W, D]

    # ── 组装特征向量 ──────────────────────────────────────────────
    H, W, D = mask.shape
    features = np.array([
        volume / 100000.0,        # 归一化体积
        sphericity,               # 0-1
        elongation / 5.0,         # 归一化伸长比
        axis_lengths[0] / 100.0,  # 归一化长轴 mm
        axis_lengths[1] / 100.0,  # 归一化中轴 mm
        axis_lengths[2] / 100.0,  # 归一化短轴 mm
        centroid_vox[0] / H,      # 归一化质心 H
        centroid_vox[1] / W,      # 归一化质心 W
        centroid_vox[2] / D,      # 归一化质心 D
    ], dtype=np.float64)

    return features


# ──────────────────────────────────────────────────────────────────
# 相似度计算
# ──────────────────────────────────────────────────────────────────

class ProstateSimilarityComputer:
    """
    uRegPro 内部前列腺形状相似度计算器。

    工作流程：
        1. 对每个 case 提取 9 维特征
        2. Z-score 归一化
        3. 计算 cosine similarity
        4. 为每个 case 排序最相似的 atlas
    """

    def __init__(self):
        self.feature_dim = 9

    def compute_pairwise_similarity(
        self,
        case_dirs: List[Path],
        verbose: bool = True
    ) -> Dict:
        """
        计算所有 case 之间的相似度。

        Args:
            case_dirs: 每个 case 目录（需包含 moving_mask.nii.gz + meta.json）
            verbose: 是否打印进度

        Returns:
            mapping: {
                "metadata": {...},
                "mappings": {
                    case_id: [{"atlas_id": str, "score": float}, ...],
                    ...
                }
            }
        """
        # Step 1: 提取所有特征
        case_ids = []
        feature_list = []

        for i, case_dir in enumerate(case_dirs):
            case_id = case_dir.name
            mask_path = case_dir / 'moving_mask.nii.gz'
            meta_path = case_dir / 'meta.json'

            if not mask_path.exists() or not meta_path.exists():
                if verbose:
                    print(f"  [SKIP] {case_id}: missing mask or meta")
                continue

            try:
                feat = extract_features(mask_path, meta_path)
                case_ids.append(case_id)
                feature_list.append(feat)
                if verbose and (i + 1) % 10 == 0:
                    print(f"  [{i+1}/{len(case_dirs)}] extracted {case_id}")
            except Exception as e:
                if verbose:
                    print(f"  [ERROR] {case_id}: {e}")
                continue

        if len(case_ids) < 2:
            raise RuntimeError(f"Need at least 2 cases, got {len(case_ids)}")

        n = len(case_ids)
        features = np.stack(feature_list, axis=0)  # (N, 9)
        if verbose:
            print(f"\nExtracted features: {features.shape}")

        # Step 2: Z-score 归一化
        mean = features.mean(axis=0)
        std = features.std(axis=0)
        std[std < 1e-8] = 1.0  # 避免除零
        features_norm = (features - mean) / std

        # Step 3: Cosine similarity
        # 归一化到单位向量
        norms = np.linalg.norm(features_norm, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        features_unit = features_norm / norms

        # 相似度矩阵
        sim_matrix = features_unit @ features_unit.T  # (N, N)

        # Step 4: 排序，排除自身
        mappings = {}
        for i in range(n):
            scores = sim_matrix[i].copy()
            scores[i] = -2.0  # 排除自身
            sorted_idx = np.argsort(scores)[::-1]  # 降序

            ranked = []
            for j in sorted_idx:
                if j == i:
                    continue
                ranked.append({
                    "atlas_id": case_ids[j],
                    "score": float(scores[j])
                })
            mappings[case_ids[i]] = ranked

        if verbose:
            # 打印一些统计
            all_top1 = [m[0]['score'] for m in mappings.values() if m]
            print(f"Top-1 similarity: mean={np.mean(all_top1):.4f}, "
                  f"min={np.min(all_top1):.4f}, max={np.max(all_top1):.4f}")

        result = {
            "metadata": {
                "n_cases": n,
                "feature_dim": self.feature_dim,
                "metric": "cosine",
                "normalization": "zscore",
                "feature_names": [
                    "volume/100K", "sphericity", "elongation/5",
                    "axis_0/100", "axis_1/100", "axis_2/100",
                    "centroid_h/H", "centroid_w/W", "centroid_d/D"
                ],
                "mean": mean.tolist(),
                "std": std.tolist(),
            },
            "mappings": mappings
        }

        return result

    @staticmethod
    def save_mapping(mapping: Dict, path: Union[str, Path]) -> None:
        """保存相似度映射到 JSON"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(mapping, f, indent=2)
        print(f"Saved similarity mapping to {path}")

    @staticmethod
    def load_mapping(path: Union[str, Path]) -> Dict:
        """加载相似度映射"""
        with open(str(path)) as f:
            return json.load(f)


# ──────────────────────────────────────────────────────────────────
# 便捷查询
# ──────────────────────────────────────────────────────────────────

def get_similar_atlases(mapping: Dict,
                        case_id: str,
                        top_k: int = 5) -> List[Dict]:
    """
    从预计算映射中获取最相似的 K 个 atlas。

    Args:
        mapping: load_mapping() 返回的字典
        case_id: 查询 case ID
        top_k: 返回数量

    Returns:
        [{"atlas_id": str, "score": float}, ...]
    """
    if case_id not in mapping['mappings']:
        raise KeyError(f"Case {case_id} not in mapping")
    return mapping['mappings'][case_id][:top_k]


# ──────────────────────────────────────────────────────────────────
# 测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    crop_root = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'train'

    if not crop_root.exists():
        print(f"Data dir not found: {crop_root}")
        sys.exit(1)

    case_dirs = sorted(d for d in crop_root.iterdir() if d.is_dir())
    print(f"Found {len(case_dirs)} cases in {crop_root}")

    computer = ProstateSimilarityComputer()
    mapping = computer.compute_pairwise_similarity(case_dirs)

    # 打印前 3 个 case 的 top-3
    for case_id in list(mapping['mappings'].keys())[:3]:
        top3 = get_similar_atlases(mapping, case_id, top_k=3)
        print(f"\n{case_id} top-3:")
        for r in top3:
            print(f"  {r['atlas_id']}: {r['score']:.4f}")
