"""
pseudo_landmark_generator.py
============================
Track B 核心：从 TCIA prostate mask 几何生成 pseudo-landmarks。

Landmark 提取算法：
    1. Apex:    mask 前景点在 PCA 第 1 主轴上投影最小值点
    2. Base:    PCA 第 1 主轴投影最大值点
    3. Lesion:  moving_lesion.nii.gz 质心（TCIA 100% 有 lesion mask）
    4. Urethra: prostate mask 质心（几何近似）

坐标系：与 uRegPro landmarks.json 格式完全一致，
         load_landmarks() 可直接加载。

坐标转换（TCIA → uRegPro 等效空间）：
    H, W: × 1.0（spacing 相同 0.75mm）
    D:    × (uregpro_d_spacing / tcia_d_spacing) = 1.25 / 0.46875 ≈ 2.6667

使用示例：
    gen = PseudoLandmarkGenerator()
    landmarks = gen.generate(case_dir)
    gen.save_landmarks(landmarks, case_dir / 'pseudo_landmarks.json')
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
from sklearn.decomposition import PCA
import nibabel as nib


# ──────────────────────────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────────────────────────

UREGPRO_SPACING = np.array([0.75, 0.75, 1.25])    # H, W, D mm/vox
TCIA_SPACING    = np.array([0.75, 0.75, 0.46875])  # H, W, D mm/vox (典型)

LANDMARK_TYPES = ['apex', 'base', 'lesion', 'urethra']


# ──────────────────────────────────────────────────────────────────
# 核心生成器
# ──────────────────────────────────────────────────────────────────

class PseudoLandmarkGenerator:
    """
    从 3D prostate mask 生成 pseudo-landmarks。

    生成的坐标与 uRegPro landmarks.json 格式一致，
    load_landmarks() 无需修改即可加载。
    """

    def __init__(self, convert_to_uregpro_space: bool = True):
        """
        Args:
            convert_to_uregpro_space: 是否将 TCIA 坐标转换为 uRegPro 等效空间
        """
        self.convert_to_uregpro_space = convert_to_uregpro_space

    def generate(self,
                 case_dir: Union[str, Path],
                 prostate_mask_name: str = 'moving_mask.nii.gz',
                 lesion_mask_name: str = 'moving_lesion.nii.gz',
                 ) -> Dict:
        """
        从 case 目录生成 pseudo-landmarks。

        Args:
            case_dir: 包含 mask 和 meta.json 的目录
            prostate_mask_name: 前列腺 mask 文件名
            lesion_mask_name: 病灶 mask 文件名

        Returns:
            landmarks dict 格式同 uRegPro landmarks.json
        """
        case_dir = Path(case_dir)
        case_id = case_dir.name

        # 加载 meta
        meta_path = case_dir / 'meta.json'
        with open(meta_path) as f:
            meta = json.load(f)
        tcia_spacing = np.array(meta['unified_spacing'], dtype=np.float64)

        # 加载 prostate mask
        mask_path = case_dir / prostate_mask_name
        mask = nib.load(str(mask_path)).get_fdata(dtype=np.float32)
        mask = (mask > 0).astype(np.uint8)

        if mask.sum() == 0:
            raise ValueError(f"Empty prostate mask: {mask_path}")

        # 前景点坐标 (voxel)
        points = np.argwhere(mask > 0)  # (N, 3) [H, W, D]

        # ── PCA ────────────────────────────────────────────────────
        centroid = points.mean(axis=0)  # (3,) voxel
        points_centered = points - centroid
        pca = PCA(n_components=3)
        pca.fit(points_centered)
        axes = pca.components_  # (3, 3)

        # 第 1 主轴投影 → Apex / Base
        proj1 = points_centered @ axes[0]
        apex_idx = np.argmin(proj1)
        base_idx = np.argmax(proj1)
        apex_vox = points[apex_idx].astype(np.float64)
        base_vox = points[base_idx].astype(np.float64)

        # 确保 apex D < base D（解剖约定：apex 在下方）
        if apex_vox[2] > base_vox[2]:
            apex_vox, base_vox = base_vox, apex_vox

        # ── Lesion ─────────────────────────────────────────────────
        lesion_path = case_dir / lesion_mask_name
        if lesion_path.exists():
            lesion_mask = nib.load(str(lesion_path)).get_fdata(dtype=np.float32)
            lesion_mask = (lesion_mask > 0).astype(np.uint8)
            if lesion_mask.sum() > 0:
                lesion_points = np.argwhere(lesion_mask > 0)
                lesion_vox = lesion_points.mean(axis=0).astype(np.float64)
            else:
                # 无病灶：用质心偏移
                lesion_vox = centroid.copy()
        else:
            lesion_vox = centroid.copy()

        # ── Urethra ───────────────────────────────────────────────
        # 几何近似：前列腺质心
        urethra_vox = centroid.copy()

        # ── 坐标转换 ──────────────────────────────────────────────
        # 将 voxel 坐标转为与 uRegPro landmarks.json 一致的坐标系
        landmarks_vox = {
            'apex': apex_vox,
            'base': base_vox,
            'lesion': lesion_vox,
            'urethra': urethra_vox,
        }

        if self.convert_to_uregpro_space:
            landmarks_converted = {}
            for name, vox in landmarks_vox.items():
                converted = self._convert_tcia_to_uregpro(vox, tcia_spacing)
                landmarks_converted[name] = converted
        else:
            # 直接用 voxel 坐标
            landmarks_converted = {k: v.copy() for k, v in landmarks_vox.items()}

        # ── 组装输出 ──────────────────────────────────────────────
        result = {
            "case_id": case_id,
            "split": "TCIA",
            "mr": {
                name: coord.tolist()
                for name, coord in landmarks_converted.items()
            },
            "us": {
                # TCIA 无 US landmarks，用 MR 坐标近似
                name: coord.tolist()
                for name, coord in landmarks_converted.items()
            },
            "paired_landmarks": {
                name: {
                    "mr": coord.tolist(),
                    "us": coord.tolist(),
                }
                for name, coord in landmarks_converted.items()
            },
            "n_paired_points": 4,
            "coordinate_system": "physical_mm",
            "source": "pseudo_landmark_generator",
            "note": "Pseudo-landmarks generated from prostate mask geometry. "
                    "US coordinates are copies of MR (TCIA has no US landmarks).",
        }

        return result

    @staticmethod
    def _convert_tcia_to_uregpro(vox_coord: np.ndarray,
                                  tcia_spacing: np.ndarray) -> np.ndarray:
        """
        将 TCIA voxel 坐标转换为 uRegPro 等效坐标系。

        转换逻辑：
            H, W: vox * (tcia_spacing / uregpro_spacing) = vox * 1.0
            D:    vox * (tcia_spacing_d / uregpro_spacing_d)
                  = vox * (0.46875 / 1.25) ≈ vox * 0.375

        注意：这会将 TCIA D 坐标压缩到 uRegPro D 范围内，
        因为 TCIA D spacing 更小（同样 64 voxels 覆盖更小的物理范围）。
        """
        scale = tcia_spacing / UREGPRO_SPACING  # [1.0, 1.0, ~0.375]
        return vox_coord * scale

    def validate_landmarks(self, landmarks: Dict,
                            volume_shape: Tuple[int, ...] = (128, 128, 64)
                            ) -> Dict:
        """
        验证 pseudo-landmarks 的合理性。

        Returns:
            validation dict with pass/fail status and details
        """
        mr = landmarks.get('mr', {})
        issues = []

        # 检查 apex D < base D
        apex_d = mr.get('apex', [0, 0, 0])[2]
        base_d = mr.get('base', [0, 0, 0])[2]
        if apex_d >= base_d:
            issues.append(f"apex D ({apex_d:.1f}) >= base D ({base_d:.1f})")

        # 检查坐标范围
        H, W, D = volume_shape
        for name, coord in mr.items():
            if name not in LANDMARK_TYPES:
                continue
            h, w, d = coord
            if not (0 <= h <= H):
                issues.append(f"{name} H={h:.1f} out of [0, {H}]")
            if not (0 <= w <= W):
                issues.append(f"{name} W={w:.1f} out of [0, {W}]")
            if not (0 <= d <= D):
                issues.append(f"{name} D={d:.1f} out of [0, {D}]")

        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'case_id': landmarks.get('case_id', 'unknown'),
        }

    @staticmethod
    def save_landmarks(landmarks: Dict, path: Union[str, Path]) -> None:
        """保存 landmarks 到 JSON"""
        with open(str(path), 'w') as f:
            json.dump(landmarks, f, indent=2)

    @staticmethod
    def load_landmarks(path: Union[str, Path]) -> Dict:
        """加载 landmarks"""
        with open(str(path)) as f:
            return json.load(f)


# ──────────────────────────────────────────────────────────────────
# 测试
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    tcia_root = PROJECT_ROOT / 'data' / 'crop_img' / 'TCIA' / 'train'

    if not tcia_root.exists():
        print(f"TCIA data not found: {tcia_root}")
        sys.exit(1)

    # 测试单个 case
    case_dirs = sorted(d for d in tcia_root.iterdir() if d.is_dir())
    print(f"Found {len(case_dirs)} TCIA cases")

    gen = PseudoLandmarkGenerator(convert_to_uregpro_space=True)

    for case_dir in case_dirs[:3]:
        print(f"\n--- {case_dir.name} ---")
        try:
            landmarks = gen.generate(case_dir)
            val = gen.validate_landmarks(landmarks)
            print(f"  MR landmarks:")
            for name in LANDMARK_TYPES:
                coord = landmarks['mr'].get(name, [0, 0, 0])
                print(f"    {name}: [{coord[0]:.2f}, {coord[1]:.2f}, {coord[2]:.2f}]")
            print(f"  Valid: {val['valid']}")
            if val['issues']:
                print(f"  Issues: {val['issues']}")
        except Exception as e:
            print(f"  ERROR: {e}")
