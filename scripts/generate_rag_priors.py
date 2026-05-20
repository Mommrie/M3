"""
generate_rag_priors.py
======================
Generate RAG-guided prior deformation fields for uRegPro cases.

Pipeline:
    1. Load rag_atlas_mapping.json (uRegPro → TCIA similarity mapping)
    2. For each uRegPro case, retrieve top-K similar TCIA cases
    3. Load their pre-computed DDFs (from generate_tcia_ddfs.py)
    4. Apply spatial adaptation (Z-spacing correction)
    5. Weighted average by similarity score
    6. Save as prior_ddf.npy in each uRegPro case directory

Spacing correction:
    TCIA crop_img:    (0.75, 0.75, 0.46875) mm/vx
    uRegPro crop_img: (0.75, 0.75, 1.25) mm/vx
    H,W: same spacing → no correction needed
    D: TCIA→uRegPro scale = 0.46875 / 1.25 = 0.375

Usage:
    python scripts/generate_rag_priors.py
    python scripts/generate_rag_priors.py --top_k 3 --split val
    python scripts/generate_rag_priors.py --method mean  # Population mean DDF
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# ── Path setup ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

UREGPRO_ROOT = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro'
DDF_DIR = PROJECT_ROOT / 'data' / 'processed_rag_db' / 'deformation_fields'
MAPPING_PATH = PROJECT_ROOT / 'data' / 'precomputed' / 'rag_atlas_mapping.json'
TEST_MAPPING_PATH = PROJECT_ROOT / 'data' / 'precomputed' / 'uregpro_atlas_similarity_test_from_train.json'

# Spacing constants
TCIA_SPACING = np.array([0.75, 0.75, 0.46875])   # H, W, D mm/vx
UREGPRO_SPACING = np.array([0.75, 0.75, 1.25])    # H, W, D mm/vx
Z_SCALE = TCIA_SPACING[2] / UREGPRO_SPACING[2]    # 0.375
IMG_SHAPE = (128, 128, 64)


# ──────────────────────────────────────────────────────────────────
# Core functions
# ──────────────────────────────────────────────────────────────────

def load_rag_mapping(mapping_path=MAPPING_PATH):
    """Load the uRegPro→TCIA similarity mapping."""
    with open(mapping_path) as f:
        data = json.load(f)
    return data['mappings'], data.get('metadata', {})


def get_default_mapping_path(split: str) -> Path:
    """Choose default mapping file based on split."""
    if split == 'test' and TEST_MAPPING_PATH.exists():
        return TEST_MAPPING_PATH
    return MAPPING_PATH


def load_tcia_ddf(case_id, ddf_dir=DDF_DIR, suffix='.npy'):
    """Load a pre-computed TCIA DDF and apply Z-spacing correction."""
    ddf_path = ddf_dir / f'{case_id}{suffix}'
    if not ddf_path.exists():
        return None

    ddf = np.load(str(ddf_path))  # (3, H, W, D) in TCIA voxel units

    # Apply Z-spacing correction: scale D component
    # Physical displacement = ddf_D_tcia * 0.46875 mm
    # In uRegPro voxels: ddf_D_uregpro = ddf_D_tcia * 0.46875 / 1.25 = ddf_D_tcia * 0.375
    ddf_corrected = ddf.copy()
    ddf_corrected[2] *= Z_SCALE  # Scale D channel

    return ddf_corrected


def generate_rag_prior(case_id, mappings, top_k=5, ddf_dir=DDF_DIR, ddf_suffix='.npy'):
    """
    Generate a RAG-guided prior DDF for a uRegPro case.

    Steps:
        1. Look up top-K similar TCIA cases from mapping
        2. Load their DDFs
        3. Weighted average by similarity score

    Returns:
        prior_ddf: (3, H, W, D) float32, or None if no DDFs available
        info: dict with metadata
    """
    if case_id not in mappings:
        return None, {'case_id': case_id, 'status': 'no_mapping'}

    atlas_list = mappings[case_id][:top_k]

    ddfs = []
    scores = []
    used_cases = []

    for atlas in atlas_list:
        atlas_id = atlas['atlas_id']
        score = atlas.get('score', atlas.get('similarity'))
        if score is None:
            continue
        ddf = load_tcia_ddf(atlas_id, ddf_dir, suffix=ddf_suffix)
        if ddf is not None:
            ddfs.append(ddf)
            scores.append(score)
            used_cases.append(atlas_id)

    if len(ddfs) == 0:
        return None, {'case_id': case_id, 'status': 'no_ddfs_found'}

    # Weighted average by similarity score
    scores = np.array(scores, dtype=np.float32)
    score_sum = float(scores.sum())
    if abs(score_sum) < 1e-8:
        weights = np.ones_like(scores) / len(scores)
    else:
        weights = scores / score_sum  # Normalize

    prior_ddf = np.zeros((3,) + IMG_SHAPE, dtype=np.float32)
    for ddf, w in zip(ddfs, weights):
        prior_ddf += w * ddf

    # Compute statistics
    ddf_mag = np.sqrt((prior_ddf ** 2).sum(axis=0))

    info = {
        'case_id': case_id,
        'status': 'ok',
        'n_atlas_used': len(ddfs),
        'atlas_cases': used_cases,
        'atlas_scores': scores.tolist(),
        'weights': weights.tolist(),
        'ddf_mean_vox': float(ddf_mag.mean()),
        'ddf_max_vox': float(ddf_mag.max()),
        'z_scale_applied': Z_SCALE,
    }

    return prior_ddf, info


def generate_population_mean_prior(ddf_dir=DDF_DIR, max_cases=500):
    """
    Generate a population mean DDF from all available TCIA DDFs.

    This represents the "average" MRI→TRUS deformation pattern.
    Less specific than RAG-guided, but provides a universal fallback.
    """
    ddf_files = sorted(ddf_dir.glob('case_*.npy'))[:max_cases]
    if len(ddf_files) == 0:
        return None, {'status': 'no_ddfs'}

    mean_ddf = np.zeros((3,) + IMG_SHAPE, dtype=np.float64)  # Use float64 for accumulation
    count = 0

    for ddf_path in ddf_files:
        ddf = np.load(str(ddf_path))
        # Apply Z-scaling
        ddf[2] *= Z_SCALE
        mean_ddf += ddf
        count += 1

    mean_ddf = (mean_ddf / count).astype(np.float32)

    ddf_mag = np.sqrt((mean_ddf ** 2).sum(axis=0))
    info = {
        'status': 'ok',
        'n_cases': count,
        'ddf_mean_vox': float(ddf_mag.mean()),
        'ddf_max_vox': float(ddf_mag.max()),
    }

    return mean_ddf, info


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────

def main(args):
    mapping_path = Path(args.mapping_path) if args.mapping_path else get_default_mapping_path(args.split)
    mappings, meta = load_rag_mapping(mapping_path)
    print(f'Loaded RAG mapping from: {mapping_path}')
    print(f'Loaded RAG mapping: {meta.get("n_uregpro_cases", meta.get("n_query_cases", "?"))} uRegPro → '
          f'{meta.get("n_tcia_cases", meta.get("n_atlas_cases", "?"))} TCIA, top-{meta.get("top_k", "?")} stored')

    # Check DDF availability
    n_ddfs = len(list(DDF_DIR.glob('case_*.npy')))
    print(f'Available TCIA DDFs: {n_ddfs}')
    print(f'Z-scale factor: {Z_SCALE:.4f} (TCIA→uRegPro D-axis)')

    # Handle population mean method
    if args.method == 'mean':
        print(f'\nGenerating population mean DDF...')
        mean_ddf, mean_info = generate_population_mean_prior(DDF_DIR)
        if mean_ddf is not None:
            mean_path = DDF_DIR / 'population_mean_ddf.npy'
            np.save(str(mean_path), mean_ddf)
            print(f'Saved to {mean_path}')
            print(f'Stats: mean={mean_info["ddf_mean_vox"]:.4f}vx, '
                  f'max={mean_info["ddf_max_vox"]:.4f}vx, '
                  f'from {mean_info["n_cases"]} cases')

    # Process uRegPro cases
    splits = ['train', 'val', 'test'] if args.split == 'all' else [args.split]

    total_ok = 0
    total_skip = 0
    total_err = 0
    all_info = []

    for split in splits:
        split_dir = UREGPRO_ROOT / split
        if not split_dir.exists():
            print(f'[WARN] {split_dir} not found, skip')
            continue

        cases = sorted([d for d in split_dir.iterdir()
                        if d.is_dir() and d.name.startswith('case')])
        print(f'\n[{split}] Processing {len(cases)} cases, method={args.method}, top_k={args.top_k}')

        for i, case_dir in enumerate(cases):
            case_id = case_dir.name
            out_path = case_dir / 'prior_ddf.npy'

            if out_path.exists() and not args.overwrite:
                total_skip += 1
                continue

            if args.method == 'rag':
                prior_ddf, info = generate_rag_prior(
                    case_id, mappings, top_k=args.top_k, ddf_dir=DDF_DIR,
                    ddf_suffix=args.ddf_suffix
                )
            elif args.method == 'mean':
                # Use population mean for all cases
                if mean_ddf is not None:
                    prior_ddf = mean_ddf.copy()
                    info = {'case_id': case_id, 'status': 'ok', 'method': 'mean'}
                else:
                    prior_ddf = None
                    info = {'case_id': case_id, 'status': 'no_mean'}
            else:
                raise ValueError(f'Unknown method: {args.method}')

            if prior_ddf is not None:
                np.save(str(out_path), prior_ddf.astype(np.float32))
                total_ok += 1
                all_info.append(info)

                if (i + 1) % 10 == 0 or i == 0 or len(cases) <= 10:
                    disp = info.get('ddf_mean_vox', 0)
                    n_atlas = info.get('n_atlas_used', 0)
                    print(f'  [{i+1:3d}/{len(cases)}] {case_id}: '
                          f'mean_disp={disp:.3f}vx, '
                          f'n_atlas={n_atlas}, '
                          f'top_score={info.get("atlas_scores", [0])[0]:.3f}')
            else:
                total_err += 1
                print(f'  [{i+1:3d}/{len(cases)}] {case_id}: {info.get("status", "error")}')

    print(f'\nDone: {total_ok} generated, {total_skip} skipped, {total_err} errors')

    # Summary statistics
    if all_info:
        ok_info = [i for i in all_info if i.get('status') == 'ok']
        if ok_info:
            disps = [i.get('ddf_mean_vox', 0) for i in ok_info]
            print(f'Prior DDF stats: mean={np.mean(disps):.4f}vx, '
                  f'std={np.std(disps):.4f}vx, '
                  f'max={np.max(disps):.4f}vx')

    # Save generation log
    log_path = DDF_OUTPUT_DIR = PROJECT_ROOT / 'data' / 'precomputed' / 'rag_prior_generation_log.json'
    log = {
        'method': args.method,
        'top_k': args.top_k,
        'z_scale': Z_SCALE,
        'n_generated': total_ok,
        'n_skipped': total_skip,
        'case_info': all_info,
    }
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)
    print(f'Log saved to {log_path}')


def parse_args():
    p = argparse.ArgumentParser(description='Generate RAG-guided prior DDFs for uRegPro')
    p.add_argument('--method', choices=['rag', 'mean'], default='rag',
                   help='Prior generation method: rag (per-case retrieval) or mean (population average)')
    p.add_argument('--top_k', type=int, default=5,
                   help='Number of similar TCIA cases to average (for rag method)')
    p.add_argument('--split', choices=['train', 'val', 'test', 'all'], default='all',
                   help='Which uRegPro split to process')
    p.add_argument('--overwrite', action='store_true',
                   help='Overwrite existing prior_ddf.npy files')
    p.add_argument('--ddf_suffix', type=str, default='.npy',
                   help='Suffix for TCIA DDF files (e.g., .npy for M3, _mask.npy for mask-based)')
    p.add_argument('--mapping_path', type=str, default=None,
                   help='Override mapping JSON path; if omitted, choose split-aware default')
    return p.parse_args()


if __name__ == '__main__':
    main(parse_args())
