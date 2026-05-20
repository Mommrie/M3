#!/usr/bin/env python
"""
precompute_atlas_similarity.py
==============================
离线预计算 uRegPro 65 训练 cases 之间的前列腺形状相似度。

输出：data/precomputed/uregpro_atlas_similarity.json

用法：
    conda run -n mic python scripts/precompute_atlas_similarity.py
    conda run -n mic python scripts/precompute_atlas_similarity.py --split val
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.module_2_feature.atlas_similarity import ProstateSimilarityComputer


def main():
    parser = argparse.ArgumentParser(
        description='Precompute atlas similarity for uRegPro cases')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'val'],
                        help='Which split to compute (default: train)')
    parser.add_argument('--data_root', type=str, default=None,
                        help='Override crop_img/uRegPro root')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON path')
    args = parser.parse_args()

    # 路径
    if args.data_root:
        split_dir = Path(args.data_root) / args.split
    else:
        split_dir = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro' / args.split

    if not split_dir.exists():
        print(f"ERROR: Data directory not found: {split_dir}")
        sys.exit(1)

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = (PROJECT_ROOT / 'data' / 'precomputed' /
                       f'uregpro_atlas_similarity_{args.split}.json')

    # 扫描 cases
    case_dirs = sorted(d for d in split_dir.iterdir() if d.is_dir())
    print(f"Found {len(case_dirs)} cases in {split_dir}")

    # 计算
    computer = ProstateSimilarityComputer()
    mapping = computer.compute_pairwise_similarity(case_dirs, verbose=True)

    # 保存
    computer.save_mapping(mapping, output_path)

    # 验证：打印 top-3 for first 5 cases
    print("\n=== Validation: Top-3 similar atlases ===")
    for case_id in list(mapping['mappings'].keys())[:5]:
        top3 = mapping['mappings'][case_id][:3]
        print(f"\n{case_id}:")
        for r in top3:
            print(f"  -> {r['atlas_id']}: score={r['score']:.4f}")

    print(f"\nDone. Output: {output_path}")


if __name__ == '__main__':
    main()
