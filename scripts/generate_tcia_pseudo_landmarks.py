#!/usr/bin/env python
"""
generate_tcia_pseudo_landmarks.py
=================================
批量为 TCIA cases 生成 pseudo-landmarks。

输出：每个 TCIA case 目录下的 pseudo_landmarks.json

用法：
    conda run -n mic python scripts/generate_tcia_pseudo_landmarks.py
    conda run -n mic python scripts/generate_tcia_pseudo_landmarks.py --split val
    conda run -n mic python scripts/generate_tcia_pseudo_landmarks.py --split train --no-convert
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.module_2_feature.pseudo_landmark_generator import PseudoLandmarkGenerator


def main():
    parser = argparse.ArgumentParser(
        description='Generate pseudo-landmarks for TCIA cases')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'val', 'test'],
                        help='TCIA split to process (default: train)')
    parser.add_argument('--data_root', type=str, default=None,
                        help='Override crop_img/TCIA root')
    parser.add_argument('--output_name', type=str, default='pseudo_landmarks.json',
                        help='Output filename per case (default: pseudo_landmarks.json)')
    parser.add_argument('--no-convert', action='store_true',
                        help='Do NOT convert to uRegPro coordinate space')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing pseudo_landmarks.json')
    args = parser.parse_args()

    # 路径
    if args.data_root:
        split_dir = Path(args.data_root) / args.split
    else:
        split_dir = PROJECT_ROOT / 'data' / 'crop_img' / 'TCIA' / args.split

    if not split_dir.exists():
        print(f"ERROR: Data directory not found: {split_dir}")
        sys.exit(1)

    # 扫描 cases
    case_dirs = sorted(d for d in split_dir.iterdir() if d.is_dir())
    print(f"Found {len(case_dirs)} cases in {split_dir}")

    # 生成
    gen = PseudoLandmarkGenerator(
        convert_to_uregpro_space=not args.no_convert
    )

    n_success = 0
    n_skip = 0
    n_error = 0
    n_invalid = 0

    for i, case_dir in enumerate(case_dirs):
        output_path = case_dir / args.output_name

        # 跳过已存在
        if output_path.exists() and not args.overwrite:
            n_skip += 1
            continue

        try:
            landmarks = gen.generate(case_dir)
            val = gen.validate_landmarks(landmarks)

            if not val['valid']:
                n_invalid += 1
                print(f"  [{i+1}] {case_dir.name}: INVALID - {val['issues']}")

            gen.save_landmarks(landmarks, output_path)
            n_success += 1

            if (i + 1) % 50 == 0:
                print(f"  [{i+1}/{len(case_dirs)}] {case_dir.name}: OK")

        except Exception as e:
            n_error += 1
            print(f"  [{i+1}] {case_dir.name}: ERROR - {e}")

    print(f"\nDone. Success={n_success}, Skip={n_skip}, "
          f"Invalid={n_invalid}, Error={n_error}")
    print(f"Total cases: {len(case_dirs)}")


if __name__ == '__main__':
    main()
