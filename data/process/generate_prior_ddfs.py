"""
generate_prior_ddfs.py
======================
为 μ-RegPro 每个 case 生成先验形变场（prior_ddf），
保存到 data/crop_img/uRegPro/{split}/{case_id}/prior_ddf.npy。

先验形变场策略（可选 3 种，由 --method 控制）：

  centroid  (默认)：
    平移场，将 MRI 前列腺 mask 质心对齐到 TRUS mask 质心。
    最简单，始终可用，适合做 warm-start。

  moments   ：
    质心平移 + 各向同性缩放（用 mask 二阶矩估计等效半径比）。
    比纯平移更好，但忽略旋转。

  rigid_itk  ：
    调用 SimpleITK Euler3D 配准（平移 + 旋转）。
    需要 SimpleITK 安装（pip install SimpleITK）。

输出格式：
    prior_ddf.npy — shape (3, 128, 128, 64), dtype float32
    通道顺序 (H, W, D)，单位：体素位移

使用：
    python data/process/generate_prior_ddfs.py               # centroid
    python data/process/generate_prior_ddfs.py --method moments
    python data/process/generate_prior_ddfs.py --split val   # 仅 val 集
    python data/process/generate_prior_ddfs.py --overwrite   # 强制覆盖
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.ndimage import center_of_mass

PROCESS_DIR  = Path(__file__).resolve().parent          # data/process/
DATA_DIR     = PROCESS_DIR.parent                       # data/
PROJECT_ROOT = DATA_DIR.parent                          # Project_miccai/
sys.path.insert(0, str(PROJECT_ROOT))

SPACING   = np.array([0.75, 0.75, 1.25])   # H, W, D mm/vx
IMG_SHAPE = (128, 128, 64)


# ──────────────────────────────────────────────────────────────────
# 位移场生成工具
# ──────────────────────────────────────────────────────────────────

def load_mask(path: Path) -> np.ndarray:
    """加载 NIfTI mask → (H, W, D) bool 数组"""
    return nib.load(str(path)).get_fdata() > 0.5


def centroid_vox(mask: np.ndarray) -> np.ndarray:
    """计算 mask 质心（体素坐标）"""
    if mask.sum() == 0:
        return np.array([s / 2 for s in mask.shape], dtype=np.float32)
    return np.array(center_of_mass(mask), dtype=np.float32)


def make_translation_ddf(translation_vox: np.ndarray,
                          shape: tuple = IMG_SHAPE) -> np.ndarray:
    """
    生成纯平移形变场。

    Args:
        translation_vox: (3,) [dh, dw, dd]（体素位移，moving → fixed）
        shape:           (H, W, D)

    Returns:
        ddf: (3, H, W, D) float32，各通道为常数平移量
    """
    H, W, D = shape
    ddf = np.zeros((3, H, W, D), dtype=np.float32)
    ddf[0] = translation_vox[0]   # H 方向
    ddf[1] = translation_vox[1]   # W 方向
    ddf[2] = translation_vox[2]   # D 方向
    return ddf


def radius_from_mask(mask: np.ndarray) -> float:
    """估计 mask 等效球半径（体素）"""
    vol = mask.sum()
    if vol == 0:
        return 1.0
    # V = (4/3)π r³  →  r = (3V/4π)^(1/3)
    return (3 * vol / (4 * np.pi)) ** (1 / 3)


def make_moments_ddf(moving_mask: np.ndarray,
                     fixed_mask:  np.ndarray,
                     shape: tuple = IMG_SHAPE) -> np.ndarray:
    """
    生成质心平移 + 各向同性缩放形变场。

    将 moving mask 缩放并平移以对齐 fixed mask 质心和大小。

    Args:
        moving_mask: (H, W, D) MRI mask
        fixed_mask:  (H, W, D) TRUS mask

    Returns:
        ddf: (3, H, W, D) float32
    """
    c_mv = centroid_vox(moving_mask)   # MRI 质心
    c_fx = centroid_vox(fixed_mask)    # TRUS 质心

    r_mv = radius_from_mask(moving_mask)
    r_fx = radius_from_mask(fixed_mask)
    scale = r_fx / max(r_mv, 1e-3)   # 等效半径比

    H, W, D = shape
    # 创建体素网格
    lin_h = np.arange(H, dtype=np.float32)
    lin_w = np.arange(W, dtype=np.float32)
    lin_d = np.arange(D, dtype=np.float32)
    grid_h, grid_w, grid_d = np.meshgrid(lin_h, lin_w, lin_d, indexing='ij')

    # 缩放后的新位置（以 moving 质心为缩放原点）
    new_h = c_mv[0] + (grid_h - c_mv[0]) * scale
    new_w = c_mv[1] + (grid_w - c_mv[1]) * scale
    new_d = c_mv[2] + (grid_d - c_mv[2]) * scale

    # 再平移到 fixed 质心
    trans = c_fx - c_mv
    new_h += trans[0]
    new_w += trans[1]
    new_d += trans[2]

    # DDF = new_pos - original_pos（即位移量）
    ddf = np.stack([new_h - grid_h,
                    new_w - grid_w,
                    new_d - grid_d], axis=0).astype(np.float32)
    return ddf


def make_rigid_itk_ddf(moving_mask: np.ndarray,
                        fixed_mask:  np.ndarray,
                        spacing: np.ndarray = SPACING,
                        shape: tuple = IMG_SHAPE) -> np.ndarray:
    """
    使用 SimpleITK Euler3D 刚体配准（平移 + 旋转）生成 prior DDF。

    需要 SimpleITK：  pip install SimpleITK

    Returns:
        ddf: (3, H, W, D) float32（体素位移）
    """
    try:
        import SimpleITK as sitk
    except ImportError:
        raise ImportError(
            'SimpleITK 未安装。请 pip install SimpleITK，或改用 --method centroid/moments'
        )

    sp = spacing[::-1].tolist()   # SimpleITK 顺序 (D, W, H) mm/vx

    # 转为 SimpleITK Image（float32，物理 spacing）
    mv_sitk = sitk.GetImageFromArray(moving_mask.astype(np.float32).transpose(2, 1, 0))
    fx_sitk = sitk.GetImageFromArray(fixed_mask.astype(np.float32).transpose(2, 1, 0))
    mv_sitk.SetSpacing(sp)
    fx_sitk.SetSpacing(sp)

    # 刚体配准
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=100)
    reg.SetInterpolator(sitk.sitkLinear)

    tx = sitk.Euler3DTransform()
    tx.SetFixedParameters(fx_sitk.TransformIndexToPhysicalPoint(
        [(s - 1) / 2 for s in fx_sitk.GetSize()]
    ))
    reg.SetInitialTransform(tx, inPlace=False)
    final_tx = reg.Execute(fx_sitk, mv_sitk)

    # 变换 → 位移场
    disp_filter = sitk.TransformToDisplacementFieldFilter()
    disp_filter.SetReferenceImage(fx_sitk)
    disp_field = disp_filter.Execute(final_tx)   # (D, W, H, 3) mm

    # 转为体素位移
    disp_np = sitk.GetArrayFromImage(disp_field)      # (D, W, H, 3)
    disp_np = disp_np.transpose(3, 2, 1, 0)           # (3, H, W, D) mm
    disp_np = disp_np / spacing[:, None, None, None]  # → 体素

    return disp_np.astype(np.float32)


# ──────────────────────────────────────────────────────────────────
# 单 case 处理
# ──────────────────────────────────────────────────────────────────

def process_case(case_dir: Path, method: str, overwrite: bool) -> dict:
    """
    为单个 case 生成并保存 prior_ddf.npy。

    Returns:
        dict: {'case_id', 'translation_mm', 'method', 'status'}
    """
    out_path = case_dir / 'prior_ddf.npy'
    if out_path.exists() and not overwrite:
        return {'case_id': case_dir.name, 'status': 'skip'}

    try:
        moving_mask = load_mask(case_dir / 'moving_mask.nii.gz')
        fixed_mask  = load_mask(case_dir / 'fixed_mask.nii.gz')

        c_mv = centroid_vox(moving_mask)
        c_fx = centroid_vox(fixed_mask)
        translation_vox = c_fx - c_mv
        translation_mm  = translation_vox * SPACING

        if method == 'centroid':
            ddf = make_translation_ddf(translation_vox)
        elif method == 'moments':
            ddf = make_moments_ddf(moving_mask, fixed_mask)
        elif method == 'rigid_itk':
            ddf = make_rigid_itk_ddf(moving_mask, fixed_mask)
        else:
            raise ValueError(f'Unknown method: {method}')

        np.save(str(out_path), ddf)

        return {
            'case_id':        case_dir.name,
            'status':         'ok',
            'method':         method,
            'translation_mm': translation_mm.tolist(),
            'trans_norm_mm':  float(np.linalg.norm(translation_mm)),
        }

    except Exception as e:
        return {'case_id': case_dir.name, 'status': 'error', 'error': str(e)}


# ──────────────────────────────────────────────────────────────────
# 主函数
# ──────────────────────────────────────────────────────────────────

def main(args):
    crop_root = DATA_DIR / 'crop_img' / 'uRegPro'
    splits = ['train', 'val'] if args.split == 'all' else [args.split]

    total_ok    = 0
    total_skip  = 0
    total_error = 0
    all_trans   = []

    for split in splits:
        split_dir = crop_root / split
        if not split_dir.exists():
            print(f'[WARN] {split_dir} not found, skip')
            continue

        cases = sorted(split_dir.glob('case*'))
        print(f'\n[{split}] 处理 {len(cases)} cases，method={args.method}')

        for i, case_dir in enumerate(cases):
            result = process_case(case_dir, args.method, args.overwrite)
            status = result['status']

            if status == 'ok':
                total_ok += 1
                t = result['trans_norm_mm']
                all_trans.append(t)
                if args.verbose or (i % 10 == 0):
                    print(f'  [{i+1:3d}/{len(cases)}] {case_dir.name}: '
                          f'trans={t:.1f}mm  [{result["translation_mm"][0]:.1f}, '
                          f'{result["translation_mm"][1]:.1f}, '
                          f'{result["translation_mm"][2]:.1f}] mm')
            elif status == 'skip':
                total_skip += 1
                if args.verbose:
                    print(f'  [{i+1:3d}] {case_dir.name}: skip (already exists)')
            else:
                total_error += 1
                print(f'  [{i+1:3d}] {case_dir.name}: ERROR — {result.get("error")}')

    print(f'\n完成：{total_ok} 生成 | {total_skip} 跳过 | {total_error} 错误')
    if all_trans:
        print(f'平移量统计（质心偏移 mm）：'
              f'mean={np.mean(all_trans):.1f}  '
              f'std={np.std(all_trans):.1f}  '
              f'max={np.max(all_trans):.1f}')
    print(f'\nprior_ddf.npy 保存到各 case 目录。')
    print(f'训练时启用：python trainer_module3.py --use_prior')


def parse_args():
    p = argparse.ArgumentParser(description='生成 prior DDF for Module 3 warm-start')
    p.add_argument('--method',    choices=['centroid', 'moments', 'rigid_itk'],
                   default='centroid',
                   help='生成方法：centroid（平移）/ moments（平移+缩放）/ rigid_itk（刚体）')
    p.add_argument('--split',     choices=['train', 'val', 'all'],
                   default='all', help='处理哪个 split')
    p.add_argument('--overwrite', action='store_true',
                   help='覆盖已有的 prior_ddf.npy')
    p.add_argument('--verbose',   action='store_true',
                   help='打印每个 case 详情')
    return p.parse_args()


if __name__ == '__main__':
    main(parse_args())
