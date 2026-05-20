#!/usr/bin/env python
"""
precompute_rag_atlas_mapping.py
================================
Track B：对每个 uRegPro training case 运行 Module 1 RAG 几何相似度检索，
找到最相似的 TCIA case 作为 atlas。

输出：data/precomputed/rag_atlas_mapping.json

用法：
    conda run -n mic python scripts/precompute_rag_atlas_mapping.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.module_2_feature.atlas_similarity import extract_features


def main():
    parser = argparse.ArgumentParser(
        description='Precompute RAG atlas mapping (uRegPro -> TCIA)')
    parser.add_argument('--uregpro_root', type=str, default=None,
                        help='Override uRegPro crop_img root')
    parser.add_argument('--tcia_root', type=str, default=None,
                        help='Override TCIA crop_img root')
    parser.add_argument('--tcia_splits', type=str, nargs='+',
                        default=['train', 'val'],
                        help='TCIA splits to include')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON path')
    parser.add_argument('--top_k', type=int, default=10,
                        help='Number of top matches to save per case')
    args = parser.parse_args()

    # 路径
    uregpro_root = Path(args.uregpro_root) if args.uregpro_root else \
        PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / 'train'
    tcia_base = Path(args.tcia_root) if args.tcia_root else \
        PROJECT_ROOT / 'data' / 'crop_img' / 'TCIA'
    output_path = Path(args.output) if args.output else \
        PROJECT_ROOT / 'data' / 'precomputed' / 'rag_atlas_mapping.json'

    # ── 1. 收集 TCIA cases ─────────────────────────────────────
    tcia_dirs = []
    for split in args.tcia_splits:
        split_dir = tcia_base / split
        if split_dir.exists():
            dirs = sorted(d for d in split_dir.iterdir() if d.is_dir())
            tcia_dirs.extend(dirs)
            print(f"TCIA {split}: {len(dirs)} cases")

    # ── 2. 提取 TCIA 特征 ──────────────────────────────────────
    print(f"\nExtracting features for {len(tcia_dirs)} TCIA cases...")
    tcia_ids = []
    tcia_features = []
    tcia_split_map = {}

    for i, d in enumerate(tcia_dirs):
        mask_path = d / 'moving_mask.nii.gz'
        meta_path = d / 'meta.json'
        if not mask_path.exists() or not meta_path.exists():
            continue
        try:
            feat = extract_features(mask_path, meta_path)
            tcia_ids.append(d.name)
            tcia_features.append(feat)
            # 记录在哪个 split
            tcia_split_map[d.name] = d.parent.name
            if (i + 1) % 100 == 0:
                print(f"  [{i+1}/{len(tcia_dirs)}] extracted")
        except Exception as e:
            print(f"  [ERROR] {d.name}: {e}")

    n_tcia = len(tcia_ids)
    print(f"TCIA features extracted: {n_tcia}")

    if n_tcia == 0:
        print("ERROR: No TCIA features extracted")
        sys.exit(1)

    tcia_feat_matrix = np.stack(tcia_features, axis=0)  # (N_tcia, 9)

    # ── 3. 收集 uRegPro cases ──────────────────────────────────
    if not uregpro_root.exists():
        print(f"ERROR: uRegPro root not found: {uregpro_root}")
        sys.exit(1)

    uregpro_dirs = sorted(d for d in uregpro_root.iterdir() if d.is_dir())
    print(f"\nuRegPro train: {len(uregpro_dirs)} cases")

    # ── 4. 提取 uRegPro 特征 ───────────────────────────────────
    print("Extracting features for uRegPro cases...")
    uregpro_ids = []
    uregpro_features = []

    for d in uregpro_dirs:
        mask_path = d / 'moving_mask.nii.gz'
        meta_path = d / 'meta.json'
        if not mask_path.exists() or not meta_path.exists():
            continue
        try:
            feat = extract_features(mask_path, meta_path)
            uregpro_ids.append(d.name)
            uregpro_features.append(feat)
        except Exception as e:
            print(f"  [ERROR] {d.name}: {e}")

    n_uregpro = len(uregpro_ids)
    print(f"uRegPro features extracted: {n_uregpro}")
    uregpro_feat_matrix = np.stack(uregpro_features, axis=0)  # (N_ureg, 9)

    # ── 5. Z-score + Cosine similarity ─────────────────────────
    # 用所有特征一起做 z-score
    all_features = np.concatenate([uregpro_feat_matrix, tcia_feat_matrix], axis=0)
    mean = all_features.mean(axis=0)
    std = all_features.std(axis=0)
    std[std < 1e-8] = 1.0

    ureg_norm = (uregpro_feat_matrix - mean) / std
    tcia_norm = (tcia_feat_matrix - mean) / std

    # 单位向量
    ureg_norms = np.linalg.norm(ureg_norm, axis=1, keepdims=True)
    ureg_norms[ureg_norms < 1e-8] = 1.0
    ureg_unit = ureg_norm / ureg_norms

    tcia_norms_v = np.linalg.norm(tcia_norm, axis=1, keepdims=True)
    tcia_norms_v[tcia_norms_v < 1e-8] = 1.0
    tcia_unit = tcia_norm / tcia_norms_v

    # Cosine similarity: (N_ureg, N_tcia)
    sim_matrix = ureg_unit @ tcia_unit.T

    # ── 6. 排序并保存 ──────────────────────────────────────────
    mappings = {}
    for i in range(n_uregpro):
        scores = sim_matrix[i]
        sorted_idx = np.argsort(scores)[::-1]

        ranked = []
        for j in sorted_idx[:args.top_k]:
            ranked.append({
                "atlas_id": tcia_ids[j],
                "score": float(scores[j]),
                "tcia_split": tcia_split_map.get(tcia_ids[j], "unknown"),
            })
        mappings[uregpro_ids[i]] = ranked

    result = {
        "metadata": {
            "n_uregpro_cases": n_uregpro,
            "n_tcia_cases": n_tcia,
            "feature_dim": 9,
            "metric": "cosine",
            "normalization": "zscore_joint",
            "top_k": args.top_k,
            "mean": mean.tolist(),
            "std": std.tolist(),
        },
        "mappings": mappings,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved RAG atlas mapping to {output_path}")

    # ── 验证 ──────────────────────────────────────────────────
    print("\n=== Validation: Top-3 TCIA atlas per uRegPro case ===")
    for uid in uregpro_ids[:5]:
        top3 = mappings[uid][:3]
        print(f"\n{uid}:")
        for r in top3:
            print(f"  -> {r['atlas_id']} (score={r['score']:.4f}, "
                  f"split={r['tcia_split']})")


if __name__ == '__main__':
    main()
