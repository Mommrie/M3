"""
data/process/cropper.py
========================
物理 FOV 裁剪器 (D11 实现)

从 data/unified/ 中读取预处理好的数据，按照物理 FOV 进行中心裁剪并 resize，
保存到 data/crop_img/ 中（目录结构与 unified 相同）。

裁剪策略
--------
**μ-RegPro**（以 MR 物理尺度为基准）：
  - 基于 meta.json 中 original_shape_moving 和 original_spacing_moving 计算 MR 物理 FOV
  - 目标裁剪物理尺寸：crop_fov_mm = (96, 96, 80) mm
  - 在 unified 128×128×64 voxel 空间中，按 MR 物理比例确定裁剪 voxel 数
  - 以 fixed (US) mask 质心为裁剪中心（保持 MR-US 空间对应）
  - 裁剪后 resize 到 (128, 128, 64)
  - 等效新 spacing：~(0.75, 0.75, 1.25) mm/vx ← 统一且更合理

**TCIA**：
  - TCIA Z-FOV 仅 30mm，无法改善；对 H,W 做中心裁剪到 96mm 再 resize
  - 新 H,W spacing：96/128 = 0.75mm（原 1.0mm，聚焦前列腺区域）
  - Z 保持不变（64vx，对应 30mm）

Landmark 坐标变换（μ-RegPro）：
  new_vox = (old_vox - crop_start) * (target / crop_size)
  new_mm  = new_vox * new_spacing

用法
----
    # 生成全部 714 cases
    python data/process/cropper.py

    # 仅生成 μ-RegPro
    python data/process/cropper.py --dataset uRegPro

    # 快速测试（前 3 个 case）
    python data/process/cropper.py --dataset uRegPro --max_cases 3

输出目录结构
-----------
    data/crop_img/
    ├── TCIA/{train,val,test}/<case_id>/
    │   ├── fixed.nii.gz  moving.nii.gz
    │   ├── fixed_mask.nii.gz  moving_mask.nii.gz
    │   ├── fixed_lesion.nii.gz  moving_lesion.nii.gz
    │   └── meta.json     (新增 crop_offset_vox, crop_size_vox, crop_fov_mm)
    └── uRegPro/{train,val}/<case_id>/
        ├── ...
        └── landmarks.json  (坐标已变换到新空间)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

# ──────────────────────────────────────────────────────────────
# 路径配置
# ──────────────────────────────────────────────────────────────

PROJECT_ROOT  = Path(__file__).resolve().parent.parent.parent
DATA_ROOT     = PROJECT_ROOT / "data"
UNIFIED_ROOT  = DATA_ROOT / "unified"
CROP_ROOT     = DATA_ROOT / "crop_img"

TARGET_SHAPE  = (128, 128, 64)   # H × W × D

# 物理 FOV 目标（mm）
UREGPRO_CROP_FOV_MM = (96.0, 96.0, 80.0)   # H, W, D
TCIA_CROP_FOV_MM    = (96.0, 96.0, None)    # H, W 裁剪；D=None 保持不变

# 必要文件清单
REQUIRED_NIFTI = [
    "fixed.nii.gz", "moving.nii.gz",
    "fixed_mask.nii.gz", "moving_mask.nii.gz",
]
OPTIONAL_FILES = ["fixed_lesion.nii.gz", "moving_lesion.nii.gz"]
REQUIRED_FILES = REQUIRED_NIFTI + ["meta.json"]   # 完整性检查用


# ──────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────

def load_nii(path: Path) -> np.ndarray:
    return nib.load(str(path)).get_fdata(dtype=np.float32)


def save_nii(data: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(data.astype(np.float32), affine=np.eye(4))
    nib.save(img, str(path))


def resize_volume(data: np.ndarray,
                  target_shape: Tuple[int, int, int],
                  order: int = 1) -> np.ndarray:
    """双线性（order=1）或最近邻（order=0）重采样"""
    if data.shape == target_shape:
        return data
    factors = [t / s for t, s in zip(target_shape, data.shape)]
    resized = zoom(data, factors, order=order, prefilter=(order > 0))
    # 防止数值越界（label 专用）
    if resized.shape != target_shape:
        out = np.zeros(target_shape, dtype=data.dtype)
        sl = tuple(slice(0, min(r, t)) for r, t in zip(resized.shape, target_shape))
        out[sl] = resized[sl]
        resized = out
    return resized


def compute_centroid(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """计算 mask 质心（voxel 坐标，H×W×D 顺序）"""
    coords = np.array(np.where(mask > threshold))
    if coords.size == 0:
        H, W, D = mask.shape
        return np.array([H / 2, W / 2, D / 2])
    return coords.mean(axis=1)


def safe_crop(data: np.ndarray,
              start: np.ndarray,
              size: np.ndarray) -> np.ndarray:
    """
    安全裁剪：允许 start 为负或 end 超出边界，超出部分用 0 填充。

    Args:
        data:  (H, W, D) numpy array
        start: [sh, sw, sd] 裁剪起始 voxel（可为负）
        size:  [ch, cw, cd] 裁剪大小
    Returns:
        cropped: (ch, cw, cd) numpy array
    """
    H, W, D = data.shape
    sh, sw, sd = [int(round(s)) for s in start]
    ch, cw, cd = [int(round(s)) for s in size]

    out = np.zeros((ch, cw, cd), dtype=data.dtype)

    # 源区间（clamp 到 data 范围）
    src_h0, src_h1 = max(sh, 0), min(sh + ch, H)
    src_w0, src_w1 = max(sw, 0), min(sw + cw, W)
    src_d0, src_d1 = max(sd, 0), min(sd + cd, D)

    # 目标区间（偏移回 out 索引）
    dst_h0 = src_h0 - sh
    dst_w0 = src_w0 - sw
    dst_d0 = src_d0 - sd

    dh = src_h1 - src_h0
    dw = src_w1 - src_w0
    dd = src_d1 - src_d0

    if dh > 0 and dw > 0 and dd > 0:
        out[dst_h0:dst_h0+dh,
            dst_w0:dst_w0+dw,
            dst_d0:dst_d0+dd] = data[src_h0:src_h1,
                                      src_w0:src_w1,
                                      src_d0:src_d1]
    return out


# ──────────────────────────────────────────────────────────────
# μ-RegPro 裁剪逻辑
# ──────────────────────────────────────────────────────────────

def compute_uregpro_crop_params(meta: dict,
                                crop_fov_mm: Tuple[float, float, float] = UREGPRO_CROP_FOV_MM
                                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    计算 μ-RegPro case 在 unified voxel 空间中的裁剪参数。

    Returns:
        crop_size_vox  : [ch, cw, cd] 裁剪大小（voxel 数）
        new_spacing    : [sh, sw, sd] 裁剪后等效 spacing（mm/vx）
        mr_phys_size   : [ph, pw, pd] MR 物理 FOV（mm）
        mr_spacing_uni : [sh, sw, sd] MR 在 unified 空间的等效 spacing
    """
    # MR 物理 FOV
    orig_shape_mr  = np.array(meta["original_shape"]["moving"])   # (H, W, D) voxels
    orig_sp_mr     = float(meta["original_spacing"]["moving"][0]) # isotropic 0.8mm
    mr_phys_size   = orig_shape_mr * orig_sp_mr                   # mm per axis

    # MR 在 unified (128×128×64) 空间的等效 spacing
    tgt = np.array(TARGET_SHAPE, dtype=float)
    mr_spacing_uni = mr_phys_size / tgt                           # mm/vx in unified

    # 裁剪 voxel 数 = 目标物理尺寸 / MR unified spacing
    crop_mm  = np.array(crop_fov_mm, dtype=float)
    crop_vox = crop_mm / mr_spacing_uni                           # float voxels

    # clamp 到 target_shape（不能超出 unified 边界）
    crop_size_vox = np.clip(np.round(crop_vox), 1, tgt).astype(int)

    # 新 spacing（裁剪后 resize 到 128×128×64）
    # 用 MR 物理尺寸的裁剪比例，乘以 MR unified spacing
    actual_crop_mm = crop_size_vox * mr_spacing_uni
    new_spacing = actual_crop_mm / tgt                            # mm/vx after resize

    return crop_size_vox, new_spacing, mr_phys_size, mr_spacing_uni


def transform_landmark_uregpro(
        lm_mm: List[float],
        old_spacing: List[float],
        crop_start: np.ndarray,
        crop_size: np.ndarray,
        new_spacing: np.ndarray,
) -> List[float]:
    """
    将单个 landmark 从 unified 物理坐标变换到 crop 后的物理坐标。

    坐标变换链：
      old_mm → old_vox (÷ old_spacing)
      old_vox → crop_vox (- crop_start)
      crop_vox → new_vox (× TARGET / crop_size)
      new_vox → new_mm (× new_spacing)

    old_spacing 为 unified_spacing（US-based），即 meta['unified_spacing']
    """
    old_sp = np.array(old_spacing, dtype=float)
    old_vox = np.array(lm_mm, dtype=float) / old_sp
    crop_vox = old_vox - crop_start
    resize_factor = np.array(TARGET_SHAPE, dtype=float) / crop_size
    new_vox = crop_vox * resize_factor
    new_mm = new_vox * new_spacing
    return new_mm.tolist()


def process_uregpro_case(src_dir: Path, dst_dir: Path,
                         crop_fov_mm: Tuple = UREGPRO_CROP_FOV_MM) -> bool:
    """
    处理单个 μ-RegPro case。
    Returns True on success.
    """
    # ── 加载元数据 ────────────────────────────────────────────
    meta_path = src_dir / "meta.json"
    if not meta_path.exists():
        print(f"  [SKIP] {src_dir.name}: meta.json 不存在")
        return False

    with open(meta_path) as f:
        meta = json.load(f)

    # ── 计算裁剪参数 ──────────────────────────────────────────
    crop_size_vox, new_spacing, mr_phys, mr_sp_uni = compute_uregpro_crop_params(
        meta, crop_fov_mm
    )

    # ── 确定裁剪中心：用 fixed mask (US) 质心 ─────────────────
    fixed_mask_path = src_dir / "fixed_mask.nii.gz"
    fixed_mask = load_nii(fixed_mask_path)
    centroid = compute_centroid(fixed_mask)  # [H, W, D] voxel

    # 裁剪起始点（中心 - 半尺寸）
    crop_start = centroid - crop_size_vox / 2.0  # may be negative (safe_crop handles it)

    # ── 裁剪 + resize 所有 NIfTI 文件 ────────────────────────
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in REQUIRED_NIFTI + OPTIONAL_FILES:
        src_file = src_dir / fname
        if not src_file.exists():
            continue
        is_label = "mask" in fname or "lesion" in fname
        order    = 0 if is_label else 1
        data     = load_nii(src_file)
        cropped  = safe_crop(data, crop_start, crop_size_vox)
        resized  = resize_volume(cropped, TARGET_SHAPE, order=order)
        # 二值化 label（防止插值产生中间值）
        if is_label:
            resized = (resized > 0.5).astype(np.float32)
        save_nii(resized, dst_dir / fname)

    # ── 更新 meta.json ────────────────────────────────────────
    new_meta = dict(meta)
    new_meta["crop_fov_mm"]        = list(crop_fov_mm)
    new_meta["crop_size_vox"]      = crop_size_vox.tolist()
    new_meta["crop_start_vox"]     = crop_start.tolist()
    new_meta["crop_centroid_vox"]  = centroid.tolist()
    new_meta["unified_spacing"]    = new_spacing.tolist()   # 覆盖为新 spacing
    new_meta["mr_phys_size_mm"]    = mr_phys.tolist()
    new_meta["mr_spacing_unified"] = mr_sp_uni.tolist()
    new_meta["crop_applied"]       = True
    # 更新前列腺体积（用 moving_mask 重新计算）
    if (dst_dir / "moving_mask.nii.gz").exists():
        mv_mask = load_nii(dst_dir / "moving_mask.nii.gz")
        new_meta["prostate_volume_mm3"] = float(mv_mask.sum() * np.prod(new_spacing))

    with open(dst_dir / "meta.json", "w") as f:
        json.dump(new_meta, f, indent=2)

    # ── 变换 landmarks.json ───────────────────────────────────
    lm_src = src_dir / "landmarks.json"
    if lm_src.exists():
        with open(lm_src) as f:
            lm = json.load(f)

        old_sp = meta["unified_spacing"]  # US-based spacing in unified space

        def transform_lm_dict(lm_dict: dict) -> dict:
            return {
                k: transform_landmark_uregpro(
                    v, old_sp, crop_start, crop_size_vox, new_spacing
                )
                for k, v in lm_dict.items()
            }

        new_lm = dict(lm)
        if "mr" in lm:
            new_lm["mr"] = transform_lm_dict(lm["mr"])
        if "us" in lm:
            new_lm["us"] = transform_lm_dict(lm["us"])
        if "paired_landmarks" in lm:
            new_paired = {}
            for ltype, pair in lm["paired_landmarks"].items():
                new_paired[ltype] = {
                    "mr": transform_landmark_uregpro(
                        pair["mr"], old_sp, crop_start, crop_size_vox, new_spacing),
                    "us": transform_landmark_uregpro(
                        pair["us"], old_sp, crop_start, crop_size_vox, new_spacing),
                }
            new_lm["paired_landmarks"] = new_paired

        new_lm["coordinate_system"] = "physical_mm"
        new_lm["note"] = (
            f"Coordinates transformed after physical FOV crop "
            f"({list(crop_fov_mm)} mm) + resize to {TARGET_SHAPE}."
        )
        with open(dst_dir / "landmarks.json", "w") as f:
            json.dump(new_lm, f, indent=2)

    return True


# ──────────────────────────────────────────────────────────────
# TCIA 裁剪逻辑
# ──────────────────────────────────────────────────────────────

def process_tcia_case(src_dir: Path, dst_dir: Path,
                      crop_hw_mm: float = 96.0) -> bool:
    """
    处理单个 TCIA case。
    对 H,W 做中心裁剪到 crop_hw_mm mm，Z 不变。
    """
    meta_path = src_dir / "meta.json"
    if not meta_path.exists():
        return False

    with open(meta_path) as f:
        meta = json.load(f)

    # TCIA H,W spacing = 1.0mm/vx（original_spacing）
    orig_sp = float(meta.get("original_spacing", {}).get("fixed", [1.0, 1.0, 1.0])[0])
    # 在 unified 128×128×64 空间，H,W 的物理尺寸 = 128 * orig_sp = 128mm
    # 目标裁剪：96mm → 96 voxels（因为 1mm/vx）
    crop_hw_vox = round(crop_hw_mm / orig_sp)
    crop_hw_vox = min(crop_hw_vox, TARGET_SHAPE[0])  # clamp to 128

    # 以 fixed mask 质心为中心（H,W 方向），D 全量
    fixed_mask_path = src_dir / "fixed_mask.nii.gz"
    if not fixed_mask_path.exists():
        return False
    fixed_mask = load_nii(fixed_mask_path)
    centroid = compute_centroid(fixed_mask)  # [H, W, D]

    crop_start = np.array([
        centroid[0] - crop_hw_vox / 2.0,
        centroid[1] - crop_hw_vox / 2.0,
        0.0                              # D 不裁
    ])
    crop_size = np.array([crop_hw_vox, crop_hw_vox, TARGET_SHAPE[2]])

    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in REQUIRED_NIFTI + OPTIONAL_FILES:
        src_file = src_dir / fname
        if not src_file.exists():
            continue
        is_label = "mask" in fname or "lesion" in fname
        order    = 0 if is_label else 1
        data     = load_nii(src_file)
        cropped  = safe_crop(data, crop_start, crop_size)
        resized  = resize_volume(cropped, TARGET_SHAPE, order=order)
        if is_label:
            resized = (resized > 0.5).astype(np.float32)
        save_nii(resized, dst_dir / fname)

    # 新 spacing: H,W → 96mm/128vx = 0.75mm；D 保持 原始z物理尺寸/64
    orig_d_phys = float(meta.get("original_shape", {}).get("fixed", [128, 128, 30])[2]) * orig_sp
    new_spacing = [
        (crop_hw_vox * orig_sp) / TARGET_SHAPE[0],   # ≈ 0.75mm
        (crop_hw_vox * orig_sp) / TARGET_SHAPE[1],
        orig_d_phys / TARGET_SHAPE[2],                # same as before
    ]

    new_meta = dict(meta)
    new_meta["crop_fov_mm"]       = [crop_hw_mm, crop_hw_mm, None]
    new_meta["crop_size_vox"]     = crop_size.tolist()
    new_meta["crop_start_vox"]    = crop_start.tolist()
    new_meta["crop_centroid_vox"] = centroid.tolist()
    new_meta["unified_spacing"]   = new_spacing
    new_meta["crop_applied"]      = True
    if (dst_dir / "moving_mask.nii.gz").exists():
        mv_mask = load_nii(dst_dir / "moving_mask.nii.gz")
        new_meta["prostate_volume_mm3"] = float(mv_mask.sum() * np.prod(new_spacing))

    with open(dst_dir / "meta.json", "w") as f:
        json.dump(new_meta, f, indent=2)

    return True


# ──────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────

def run_crop(datasets: Optional[List[str]] = None,
             max_cases: Optional[int] = None,
             uregpro_crop_fov: Tuple = UREGPRO_CROP_FOV_MM,
             tcia_crop_hw: float = 96.0):
    """
    运行全量裁剪。

    Args:
        datasets:        None = 全部；或 ['TCIA'], ['uRegPro']
        max_cases:       每个 split 最多处理几个 case（调试用）
        uregpro_crop_fov: μ-RegPro 目标物理 FOV (H,W,D) mm
        tcia_crop_hw:    TCIA H,W 裁剪目标 mm
    """
    dataset_configs = {
        "TCIA":    {"splits": ["train", "val", "test"],  "is_uregpro": False},
        "uRegPro": {"splits": ["train", "val"],          "is_uregpro": True},
    }
    if datasets:
        dataset_configs = {k: v for k, v in dataset_configs.items() if k in datasets}

    total_ok, total_fail = 0, 0

    for ds_name, cfg in dataset_configs.items():
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}")
        print(f"{'='*60}")

        for split in cfg["splits"]:
            src_split = UNIFIED_ROOT / ds_name / split
            dst_split = CROP_ROOT   / ds_name / split

            if not src_split.exists():
                print(f"  [WARN] 跳过：{src_split} 不存在")
                continue

            case_dirs = sorted(src_split.iterdir())
            if max_cases:
                case_dirs = case_dirs[:max_cases]

            ok = fail = 0
            print(f"\n  [{split}]  {len(case_dirs)} cases")

            for case_dir in case_dirs:
                if not case_dir.is_dir():
                    continue
                dst = dst_split / case_dir.name
                try:
                    if cfg["is_uregpro"]:
                        success = process_uregpro_case(case_dir, dst, uregpro_crop_fov)
                    else:
                        success = process_tcia_case(case_dir, dst, tcia_crop_hw)

                    if success:
                        ok += 1
                    else:
                        fail += 1
                        print(f"    [FAIL] {case_dir.name}")
                except Exception as e:
                    fail += 1
                    print(f"    [ERROR] {case_dir.name}: {e}")

            total_ok   += ok
            total_fail += fail
            print(f"  [{split}] OK={ok}, FAIL={fail}")

    total = total_ok + total_fail
    print(f"\n{'='*60}")
    print(f"汇总: {total_ok}/{total} 成功，{total_fail} 失败")
    print(f"输出目录: {CROP_ROOT}")
    print(f"{'='*60}")


# ──────────────────────────────────────────────────────────────
# 验证函数
# ──────────────────────────────────────────────────────────────

def verify_crop_sample(case_id: str = "case000065",
                       split: str = "val",
                       dataset: str = "uRegPro"):
    """
    对比 unified 和 crop_img 中同一 case 的关键指标，验证裁剪是否正确。
    """
    from pathlib import Path

    u_dir = UNIFIED_ROOT / dataset / split / case_id
    c_dir = CROP_ROOT    / dataset / split / case_id

    if not c_dir.exists():
        print(f"[ERROR] crop_img case 不存在: {c_dir}")
        return

    u_meta = json.load(open(u_dir / "meta.json"))
    c_meta = json.load(open(c_dir / "meta.json"))

    print(f"\n=== Verification: {dataset}/{split}/{case_id} ===")
    print(f"  unified_spacing : {[f'{s:.4f}' for s in u_meta['unified_spacing']]}")
    print(f"  crop_spacing    : {[f'{s:.4f}' for s in c_meta['unified_spacing']]}")
    print(f"  crop_size_vox   : {c_meta.get('crop_size_vox')}")
    print(f"  crop_fov_mm     : {c_meta.get('crop_fov_mm')}")
    print(f"  MR phys FOV     : {[f'{x:.1f}' for x in c_meta.get('mr_phys_size_mm', [])]}")
    print(f"  Volume (unified): {u_meta['prostate_volume_mm3']:.0f} mm³ "
          f"= {u_meta['prostate_volume_mm3']/1000:.1f} cm³")
    print(f"  Volume (crop)   : {c_meta['prostate_volume_mm3']:.0f} mm³ "
          f"= {c_meta['prostate_volume_mm3']/1000:.1f} cm³")

    # 检查 NIfTI shapes
    for fname in ["fixed.nii.gz", "fixed_mask.nii.gz"]:
        p = c_dir / fname
        if p.exists():
            d = nib.load(str(p)).get_fdata()
            assert d.shape == TARGET_SHAPE, f"{fname} shape={d.shape} ≠ {TARGET_SHAPE}"
            print(f"  {fname}: shape={d.shape} ✓")

    # 验证 landmark 是否在 mask 范围内
    lm_path = c_dir / "landmarks.json"
    if lm_path.exists():
        lm = json.load(open(lm_path))
        sp = np.array(c_meta["unified_spacing"])
        mask = load_nii(c_dir / "moving_mask.nii.gz")
        print(f"  Landmarks (crop space, mm):")
        for ltype in ["apex", "base", "lesion", "urethra"]:
            if ltype in lm.get("mr", {}):
                pt_mm = np.array(lm["mr"][ltype])
                pt_vox = pt_mm / sp
                in_bounds = all(0 <= pt_vox[i] < TARGET_SHAPE[i] for i in range(3))
                # 与 mask 质心距离
                centroid_vox = compute_centroid(mask)
                dist = np.linalg.norm(pt_vox - centroid_vox)
                status = "✓" if in_bounds else "⚠️ OUT OF BOUNDS"
                print(f"    MR {ltype}: vox={[f'{v:.1f}' for v in pt_vox]} "
                      f"dist_to_centroid={dist:.1f}vx {status}")

    print("=== Done ===\n")


# ──────────────────────────────────────────────────────────────
# CLI 入口
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="物理 FOV 裁剪器 (D11)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", nargs="+", choices=["TCIA", "uRegPro"],
                        help="指定处理哪个数据集（默认：全部）")
    parser.add_argument("--max_cases", type=int, default=None,
                        help="每个 split 最多处理多少个 case（调试）")
    parser.add_argument("--verify", action="store_true",
                        help="处理完成后对 case000065 进行验证")
    parser.add_argument("--uregpro_fov", nargs=3, type=float,
                        default=list(UREGPRO_CROP_FOV_MM),
                        metavar=("H_MM", "W_MM", "D_MM"),
                        help=f"μ-RegPro 裁剪 FOV (mm)，默认 {UREGPRO_CROP_FOV_MM}")
    parser.add_argument("--tcia_hw", type=float, default=96.0,
                        help="TCIA H,W 裁剪目标 (mm)，默认 96.0")
    args = parser.parse_args()

    print(f"输入目录 : {UNIFIED_ROOT}")
    print(f"输出目录 : {CROP_ROOT}")
    print(f"μ-RegPro FOV: {args.uregpro_fov} mm")
    print(f"TCIA H,W    : {args.tcia_hw} mm")

    run_crop(
        datasets=args.dataset,
        max_cases=args.max_cases,
        uregpro_crop_fov=tuple(args.uregpro_fov),
        tcia_crop_hw=args.tcia_hw,
    )

    if args.verify:
        verify_crop_sample()


if __name__ == "__main__":
    main()
