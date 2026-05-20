"""
data/process/compute_baseline_tre.py
=====================================
计算 μ-RegPro val 集（8 cases）的初始 TRE 基线。

"初始" 含义：配准前的 MR-US Landmark 距离，仅经过质心对齐（centroid alignment），
无任何变形场配准。用于量化配准网络需要纠正的"初始误差"。

Landmark 坐标来源：unified/uRegPro/val/<case_id>/landmarks.json
坐标系：physical_mm（物理毫米空间，已经过 MR 质心对齐至 US）

用法：
    /root/miniconda3/envs/mic/bin/python data/process/compute_baseline_tre.py

输出：
    - 每个 case 的逐类型 TRE（mm）
    - val 集汇总：mean ± std（mm），按 Apex / Base / Lesion / Urethra
    - 整体 mean ± std
"""

import json
import numpy as np
from pathlib import Path

# ============================================================
# 路径配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT    = PROJECT_ROOT / "data"
VAL_DIR      = DATA_ROOT / "unified" / "uRegPro" / "val"

LANDMARK_TYPES = ["apex", "base", "lesion", "urethra"]


# ============================================================
# 核心函数
# ============================================================

def euclidean_mm(p1, p2) -> float:
    """计算两个 3D 点之间的欧氏距离（mm）"""
    a = np.array(p1, dtype=np.float64)
    b = np.array(p2, dtype=np.float64)
    return float(np.linalg.norm(a - b))


def compute_case_tre(landmarks_path: Path) -> dict:
    """
    计算单个 case 的逐 landmark TRE。

    Returns:
        dict: {landmark_type: distance_mm or None}
    """
    with open(landmarks_path) as f:
        lm = json.load(f)

    paired = lm.get("paired_landmarks", {})
    results = {}
    for ltype in LANDMARK_TYPES:
        if ltype in paired:
            mr_pt = paired[ltype]["mr"]
            us_pt = paired[ltype]["us"]
            results[ltype] = euclidean_mm(mr_pt, us_pt)
        else:
            results[ltype] = None  # 该 case 无此 landmark
    return results


# ============================================================
# 主函数
# ============================================================

def main():
    val_cases = sorted(VAL_DIR.iterdir())
    if not val_cases:
        print(f"[ERROR] Val 目录为空：{VAL_DIR}")
        return

    print(f"找到 {len(val_cases)} 个 val cases：{[c.name for c in val_cases]}")
    print()

    # 收集所有 case 的结果
    per_case = {}
    for case_dir in val_cases:
        lm_path = case_dir / "landmarks.json"
        if not lm_path.exists():
            print(f"  [WARN] {case_dir.name}: landmarks.json 不存在，跳过")
            continue
        per_case[case_dir.name] = compute_case_tre(lm_path)

    # ── 逐 Case 打印 ──────────────────────────────────────────
    print("=" * 60)
    print("Per-Case TRE (mm) — 初始误差（质心对齐后，无配准）")
    print("=" * 60)
    header = f"{'Case':<16}" + "".join(f"{t.capitalize():<12}" for t in LANDMARK_TYPES)
    print(header)
    print("-" * 60)

    for case_id, tres in per_case.items():
        row = f"{case_id:<16}"
        for ltype in LANDMARK_TYPES:
            v = tres[ltype]
            row += f"{v:>10.2f}  " if v is not None else f"{'N/A':>10}  "
        print(row)

    # ── 汇总统计 ─────────────────────────────────────────────
    print()
    print("=" * 60)
    print("Summary TRE (mm) — val 集汇总")
    print("=" * 60)

    all_valid = []
    for ltype in LANDMARK_TYPES:
        vals = [tres[ltype] for tres in per_case.values() if tres[ltype] is not None]
        n = len(vals)
        if n == 0:
            print(f"  {ltype.capitalize():<10}: N/A  (0 cases)")
            continue
        mean_v, std_v = np.mean(vals), np.std(vals)
        print(f"  {ltype.capitalize():<10}: {mean_v:6.2f} ± {std_v:5.2f} mm  (n={n})")
        all_valid.extend(vals)

    if all_valid:
        print()
        print(f"  {'Overall':<10}: {np.mean(all_valid):6.2f} ± {np.std(all_valid):5.2f} mm  "
              f"(n={len(all_valid)} landmarks × cases)")

    # ── JSON 输出 ─────────────────────────────────────────────
    output = {
        "description": "Initial TRE baseline (after centroid alignment, before registration)",
        "n_cases": len(per_case),
        "per_case": per_case,
        "summary": {}
    }
    for ltype in LANDMARK_TYPES:
        vals = [tres[ltype] for tres in per_case.values() if tres[ltype] is not None]
        if vals:
            output["summary"][ltype] = {
                "mean_mm": round(float(np.mean(vals)), 4),
                "std_mm":  round(float(np.std(vals)),  4),
                "n_cases": len(vals)
            }
    if all_valid:
        output["summary"]["overall"] = {
            "mean_mm": round(float(np.mean(all_valid)), 4),
            "std_mm":  round(float(np.std(all_valid)),  4),
            "n_samples": len(all_valid)
        }

    out_path = DATA_ROOT / "process" / "baseline_tre_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print()
    print(f"结果已保存至：{out_path}")


if __name__ == "__main__":
    main()
