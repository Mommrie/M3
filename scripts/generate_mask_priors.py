"""
generate_mask_priors.py
=======================
Generate mask-to-mask registration DDFs as prior deformation fields.

Registers moving_mask.nii.gz → fixed_mask.nii.gz using ANTs SyN (MeanSquares).
This captures the prostate shape deformation (probe compression, position shift)
without requiring cross-modal image similarity.

Two modes:
    1. self  — uRegPro self-priors (each case's own masks → training use)
    2. tcia  — TCIA mask-to-mask DDFs → RAG knowledge base
    3. rag   — Generate RAG priors for uRegPro using TCIA mask DDFs

Output:
    self: data/crop_img/uRegPro/{split}/{case_id}/prior_ddf.npy
    tcia: data/processed_rag_db/deformation_fields/{case_id}_mask.npy
    rag:  data/crop_img/uRegPro/{split}/{case_id}/prior_ddf.npy (from TCIA)

Usage:
    # Step 1: Generate self-priors for uRegPro training
    python scripts/generate_mask_priors.py --mode self

    # Step 2: Generate TCIA mask DDFs for RAG knowledge base
    python scripts/generate_mask_priors.py --mode tcia

    # Step 3: Build RAG priors from TCIA mask DDFs
    python scripts/generate_mask_priors.py --mode rag --top_k 3
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

UREGPRO_ROOT = PROJECT_ROOT / 'data' / 'crop_img' / 'uRegPro'
TCIA_ROOT = PROJECT_ROOT / 'data' / 'crop_img' / 'TCIA'
DDF_DIR = PROJECT_ROOT / 'data' / 'processed_rag_db' / 'deformation_fields'
MAPPING_PATH = PROJECT_ROOT / 'data' / 'precomputed' / 'rag_atlas_mapping.json'

UREGPRO_SPACING = [0.75, 0.75, 1.25]
TCIA_SPACING = [0.75, 0.75, 0.46875]
Z_SCALE = TCIA_SPACING[2] / UREGPRO_SPACING[2]  # 0.375


def register_masks_ants(moving_mask_path, fixed_mask_path, spacing):
    """
    Register binary masks using ANTs SyN + MeanSquares metric.

    Returns:
        ddf: (3, H, W, D) float32, voxel displacement
        dsc: float, Dice score after registration
        elapsed: float, seconds
    """
    import ants

    mv_np = nib.load(str(moving_mask_path)).get_fdata().astype(np.float32)
    fx_np = nib.load(str(fixed_mask_path)).get_fdata().astype(np.float32)

    mv_ants = ants.from_numpy(mv_np, spacing=spacing)
    fx_ants = ants.from_numpy(fx_np, spacing=spacing)

    t0 = time.time()
    result = ants.registration(
        fixed=fx_ants,
        moving=mv_ants,
        type_of_transform='SyN',
        syn_metric='MeanSquares',
        reg_iterations=(40, 20, 10),
        verbose=False,
    )
    elapsed = time.time() - t0

    # Extract DDF
    warp_path = result['fwdtransforms'][0]
    warp_img = ants.image_read(warp_path, pixeltype='float')
    warp_np = warp_img.numpy()  # (H, W, D, 3) in mm
    ddf_mm = warp_np.transpose(3, 0, 1, 2)  # (3, H, W, D)
    sp = np.array(spacing)[:, None, None, None]
    ddf_vox = (ddf_mm / sp).astype(np.float32)

    # Compute DSC
    moved_mask = ants.apply_transforms(
        fixed=fx_ants, moving=mv_ants,
        transformlist=result['fwdtransforms'],
        interpolator='nearestNeighbor'
    )
    pred = (moved_mask.numpy() > 0.5).astype(float)
    gt = (fx_np > 0.5).astype(float)
    dsc = 2 * (pred * gt).sum() / max(pred.sum() + gt.sum(), 1e-8)

    return ddf_vox, float(dsc), elapsed


def mode_self(args):
    """Generate self-priors for uRegPro using own masks."""
    splits = ['train', 'val'] if args.split == 'all' else [args.split]
    results = []

    for split in splits:
        split_dir = UREGPRO_ROOT / split
        cases = sorted([d for d in split_dir.iterdir()
                        if d.is_dir() and d.name.startswith('case')])
        print(f'\n[{split}] Processing {len(cases)} cases')

        for i, case_dir in enumerate(cases):
            out_path = case_dir / 'prior_ddf.npy'
            if out_path.exists() and not args.overwrite:
                continue

            try:
                ddf, dsc, elapsed = register_masks_ants(
                    case_dir / 'moving_mask.nii.gz',
                    case_dir / 'fixed_mask.nii.gz',
                    UREGPRO_SPACING,
                )
                np.save(str(out_path), ddf)

                mag = np.sqrt((ddf ** 2).sum(0))
                results.append({
                    'case': case_dir.name, 'split': split,
                    'dsc': dsc, 'mean_ddf': float(mag.mean()),
                    'max_ddf': float(mag.max()), 'time': round(elapsed, 1),
                })

                if (i + 1) % 10 == 0 or i == 0 or len(cases) <= 10:
                    print(f'  [{i+1}/{len(cases)}] {case_dir.name}: '
                          f'DSC={dsc:.3f}, mean={mag.mean():.2f}vx, '
                          f'{elapsed:.0f}s')

            except Exception as e:
                print(f'  [{i+1}/{len(cases)}] {case_dir.name}: ERROR — {e}')

    if results:
        dscs = [r['dsc'] for r in results]
        disps = [r['mean_ddf'] for r in results]
        print(f'\nSummary: {len(results)} cases, '
              f'DSC={np.mean(dscs):.3f}±{np.std(dscs):.3f}, '
              f'mean_ddf={np.mean(disps):.3f}±{np.std(disps):.3f}vx')

    return results


def mode_tcia(args):
    """Generate mask DDFs for TCIA cases (for RAG knowledge base)."""
    # Find needed cases from mapping
    if MAPPING_PATH.exists():
        with open(MAPPING_PATH) as f:
            mapping = json.load(f)
        needed = set()
        for atlases in mapping['mappings'].values():
            for a in atlases[:args.top_k]:
                needed.add(a['atlas_id'])
        print(f'Need {len(needed)} unique TCIA cases (top-{args.top_k})')
    else:
        # Process all TCIA cases
        needed = set()
        for split in ['train', 'val', 'test']:
            split_dir = TCIA_ROOT / split
            if split_dir.exists():
                for d in split_dir.iterdir():
                    if d.is_dir():
                        needed.add(d.name)
        print(f'Processing all {len(needed)} TCIA cases')

    DDF_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for i, case_id in enumerate(sorted(needed)):
        out_path = DDF_DIR / f'{case_id}_mask.npy'
        if out_path.exists() and not args.overwrite:
            continue

        # Find case directory
        case_dir = None
        for split in ['train', 'val', 'test']:
            d = TCIA_ROOT / split / case_id
            if d.exists():
                case_dir = d
                break

        if case_dir is None:
            print(f'  {case_id}: NOT FOUND')
            continue

        try:
            ddf, dsc, elapsed = register_masks_ants(
                case_dir / 'moving_mask.nii.gz',
                case_dir / 'fixed_mask.nii.gz',
                TCIA_SPACING,
            )
            np.save(str(out_path), ddf)

            mag = np.sqrt((ddf ** 2).sum(0))
            results.append({
                'case': case_id, 'dsc': dsc,
                'mean_ddf': float(mag.mean()), 'time': round(elapsed, 1),
            })

            print(f'  [{i+1}/{len(needed)}] {case_id}: '
                  f'DSC={dsc:.3f}, mean={mag.mean():.2f}vx, {elapsed:.0f}s')

        except Exception as e:
            print(f'  [{i+1}/{len(needed)}] {case_id}: ERROR — {e}')

    if results:
        dscs = [r['dsc'] for r in results]
        disps = [r['mean_ddf'] for r in results]
        print(f'\nSummary: {len(results)} cases, '
              f'DSC={np.mean(dscs):.3f}±{np.std(dscs):.3f}, '
              f'mean_ddf={np.mean(disps):.3f}±{np.std(disps):.3f}vx')

    return results


def mode_rag(args):
    """Build RAG priors for uRegPro using TCIA mask DDFs."""
    with open(MAPPING_PATH) as f:
        mapping = json.load(f)
    mappings = mapping['mappings']

    splits = ['train', 'val'] if args.split == 'all' else [args.split]
    results = []

    for split in splits:
        split_dir = UREGPRO_ROOT / split
        cases = sorted([d for d in split_dir.iterdir()
                        if d.is_dir() and d.name.startswith('case')])
        print(f'\n[{split}] Processing {len(cases)} cases')

        for i, case_dir in enumerate(cases):
            case_id = case_dir.name
            out_path = case_dir / 'prior_ddf.npy'

            if out_path.exists() and not args.overwrite:
                continue

            if case_id not in mappings:
                print(f'  {case_id}: no mapping')
                continue

            atlas_list = mappings[case_id][:args.top_k]
            ddfs = []
            scores = []

            for atlas in atlas_list:
                ddf_path = DDF_DIR / f'{atlas["atlas_id"]}_mask.npy'
                if ddf_path.exists():
                    ddf = np.load(str(ddf_path))
                    # Apply Z-spacing correction
                    ddf_corrected = ddf.copy()
                    ddf_corrected[2] *= Z_SCALE
                    ddfs.append(ddf_corrected)
                    scores.append(atlas['score'])

            if len(ddfs) == 0:
                print(f'  {case_id}: no TCIA DDFs found')
                continue

            # Weighted average
            scores_arr = np.array(scores)
            weights = scores_arr / scores_arr.sum()
            prior_ddf = sum(w * d for w, d in zip(weights, ddfs))

            np.save(str(out_path), prior_ddf.astype(np.float32))

            mag = np.sqrt((prior_ddf ** 2).sum(0))
            results.append({
                'case': case_id, 'n_atlas': len(ddfs),
                'mean_ddf': float(mag.mean()),
            })

            if (i + 1) % 10 == 0 or i == 0 or len(cases) <= 10:
                print(f'  [{i+1}/{len(cases)}] {case_id}: '
                      f'mean={mag.mean():.3f}vx, n_atlas={len(ddfs)}')

    if results:
        disps = [r['mean_ddf'] for r in results]
        print(f'\nSummary: {len(results)} cases, '
              f'mean_ddf={np.mean(disps):.4f}±{np.std(disps):.4f}vx')

    return results


def main(args):
    print(f'Mode: {args.mode}')
    print(f'Z-scale: {Z_SCALE:.4f}')

    if args.mode == 'self':
        mode_self(args)
    elif args.mode == 'tcia':
        mode_tcia(args)
    elif args.mode == 'rag':
        mode_rag(args)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['self', 'tcia', 'rag'], required=True)
    p.add_argument('--split', choices=['train', 'val', 'all'], default='all')
    p.add_argument('--top_k', type=int, default=5)
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


if __name__ == '__main__':
    main(parse_args())
