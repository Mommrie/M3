"""
data/process/validate_unified.py
==================================
验证所有 unified cases（TCIA 641 + μ-RegPro 73）的数据完整性。

检查项：
  1. 必须文件存在（fixed.nii.gz, moving.nii.gz, fixed_mask.nii.gz,
                    moving_mask.nii.gz, meta.json）
  2. NIfTI 文件可读取，shape == (128, 128, 64)
  3. Mask 非空（sum > 0）
  4. meta.json 可解析，关键字段存在

μ-RegPro 额外检查：
  5. landmarks.json 存在且可解析
  6. paired_landmarks 中至少有 apex 和 base

用法：
    /root/miniconda3/envs/mic/bin/python data/process/validate_unified.py

    # 仅检查 μ-RegPro：
    /root/miniconda3/envs/mic/bin/python data/process/validate_unified.py --dataset uRegPro

    # 快速模式（只检查文件存在，跳过读取 NIfTI）：
    /root/miniconda3/envs/mic/bin/python data/process/validate_unified.py --fast
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import nibabel as nib
import numpy as np

# ============================================================
# 路径配置
# ============================================================

PROJECT_ROOT   = Path(__file__).resolve().parent.parent.parent
DATA_ROOT      = PROJECT_ROOT / "data"
UNIFIED_ROOT   = DATA_ROOT / "unified"

EXPECTED_SHAPE = (128, 128, 64)

REQUIRED_FILES = [
    "fixed.nii.gz",
    "moving.nii.gz",
    "fixed_mask.nii.gz",
    "moving_mask.nii.gz",
    "meta.json",
]

OPTIONAL_LESION = ["fixed_lesion.nii.gz", "moving_lesion.nii.gz"]


# ============================================================
# 验证函数
# ============================================================

def check_nifti(path: Path, check_nonzero: bool = False) -> Tuple[bool, str]:
    """
    验证单个 NIfTI 文件。
    Returns: (ok, error_message)
    """
    try:
        img = nib.load(str(path))
        data = img.get_fdata(dtype=np.float32)
    except Exception as e:
        return False, f"读取失败: {e}"

    if data.shape != EXPECTED_SHAPE:
        return False, f"shape 不符: {data.shape} != {EXPECTED_SHAPE}"

    if check_nonzero and data.sum() == 0:
        return False, "mask 全零（空 mask）"

    return True, ""


def validate_case(case_dir: Path, fast: bool, is_uregpro: bool) -> List[str]:
    """
    验证单个 case 目录。
    Returns: 错误列表（空列表 = 通过）
    """
    errors = []

    # ── 1. 必须文件存在 ────────────────────────────────────────
    for fname in REQUIRED_FILES:
        fp = case_dir / fname
        if not fp.exists():
            errors.append(f"缺少文件: {fname}")

    if fast:
        return errors  # 快速模式：只检查存在性

    # ── 2. NIfTI shape + mask 非空 ─────────────────────────────
    for fname in ["fixed.nii.gz", "moving.nii.gz"]:
        fp = case_dir / fname
        if fp.exists():
            ok, msg = check_nifti(fp, check_nonzero=False)
            if not ok:
                errors.append(f"{fname}: {msg}")

    for fname in ["fixed_mask.nii.gz", "moving_mask.nii.gz"]:
        fp = case_dir / fname
        if fp.exists():
            ok, msg = check_nifti(fp, check_nonzero=True)
            if not ok:
                errors.append(f"{fname}: {msg}")

    # ── 3. meta.json 字段 ──────────────────────────────────────
    meta_path = case_dir / "meta.json"
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            for key in ["case_id", "source_dataset", "unified_shape", "has_lesion"]:
                if key not in meta:
                    errors.append(f"meta.json 缺少字段: {key}")
        except Exception as e:
            errors.append(f"meta.json 解析失败: {e}")

    # ── 4. μ-RegPro 额外检查 ───────────────────────────────────
    if is_uregpro:
        lm_path = case_dir / "landmarks.json"
        if not lm_path.exists():
            errors.append("缺少文件: landmarks.json")
        else:
            try:
                with open(lm_path) as f:
                    lm = json.load(f)
                paired = lm.get("paired_landmarks", {})
                for required_lm in ["apex", "base"]:
                    if required_lm not in paired:
                        errors.append(f"landmarks.json: 缺少 {required_lm} landmark")
            except Exception as e:
                errors.append(f"landmarks.json 解析失败: {e}")

    return errors


# ============================================================
# 主函数
# ============================================================

def run_validation(datasets: Optional[List[str]], fast: bool):
    all_ok = 0
    all_fail = 0
    failed_cases = {}

    dataset_configs = {
        "TCIA":    {
            "splits": ["train", "val", "test"],
            "is_uregpro": False,
        },
        "uRegPro": {
            "splits": ["train", "val"],
            "is_uregpro": True,
        },
    }

    if datasets:
        dataset_configs = {k: v for k, v in dataset_configs.items() if k in datasets}

    mode_str = "快速模式（仅检查文件存在）" if fast else "完整模式（读取 NIfTI + 检查 mask）"
    print(f"验证模式：{mode_str}")
    print(f"目标数据集：{list(dataset_configs.keys())}")
    print()

    for dataset_name, cfg in dataset_configs.items():
        print(f"{'=' * 60}")
        print(f"Dataset: {dataset_name}")
        print(f"{'=' * 60}")

        dataset_dir = UNIFIED_ROOT / dataset_name
        if not dataset_dir.exists():
            print(f"  [ERROR] 目录不存在: {dataset_dir}")
            continue

        for split in cfg["splits"]:
            split_dir = dataset_dir / split
            if not split_dir.exists():
                print(f"  [WARN] split 目录不存在: {split_dir}")
                continue

            case_dirs = sorted(split_dir.iterdir())
            ok_count = 0
            fail_count = 0

            print(f"\n  [{split}]  共 {len(case_dirs)} cases")

            for case_dir in case_dirs:
                if not case_dir.is_dir():
                    continue
                errors = validate_case(case_dir, fast=fast, is_uregpro=cfg["is_uregpro"])
                if errors:
                    fail_count += 1
                    key = f"{dataset_name}/{split}/{case_dir.name}"
                    failed_cases[key] = errors
                    print(f"    [FAIL] {case_dir.name}")
                    for e in errors:
                        print(f"           - {e}")
                else:
                    ok_count += 1

            all_ok   += ok_count
            all_fail += fail_count
            status = "✓" if fail_count == 0 else "✗"
            print(f"  [{split}]  结果: {ok_count} OK, {fail_count} FAIL  {status}")

    # ── 汇总 ──────────────────────────────────────────────────
    total = all_ok + all_fail
    print()
    print(f"{'=' * 60}")
    print(f"汇总: {all_ok}/{total} cases 通过，{all_fail} 失败")
    print(f"{'=' * 60}")

    # 保存失败报告
    if failed_cases:
        report_path = DATA_ROOT / "process" / "validate_unified_failures.json"
        with open(report_path, "w") as f:
            json.dump(failed_cases, f, indent=2, ensure_ascii=False)
        print(f"\n失败报告已保存至：{report_path}")
        return False
    else:
        print("\n所有 cases 通过验证 ✅")
        return True


def main():
    parser = argparse.ArgumentParser(
        description="验证 unified 数据集完整性",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset", nargs="+", choices=["TCIA", "uRegPro"],
        help="指定验证哪个数据集（默认：全部）",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="快速模式：只检查文件存在，跳过 NIfTI 读取",
    )
    args = parser.parse_args()

    ok = run_validation(datasets=args.dataset, fast=args.fast)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
