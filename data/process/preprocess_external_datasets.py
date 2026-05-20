"""
preprocess_external_datasets.py
================================
Preprocess external datasets (MSD Prostate, BraTS 2021) for SSL backbone pretraining.

Converts to standard format compatible with our VICReg pretraining pipeline:
- Output shape: (128, 128, 64) per volume
- Normalized to [0, 1]
- Saved as NIfTI with eye(4) affine

MSD Prostate: 48 cases × 2 modalities (T2 + ADC) → cross-modal pairs
BraTS 2021: ~1250 cases × 4 modalities (FLAIR, T1, T1ce, T2) → cross-modal pairs

Usage:
    conda run -n mic python data/process/preprocess_external_datasets.py --dataset msd_prostate
    conda run -n mic python data/process/preprocess_external_datasets.py --dataset brats2021
    conda run -n mic python data/process/preprocess_external_datasets.py --dataset all
"""

import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def resample_volume(vol: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Resample 3D volume to target shape using trilinear interpolation."""
    factors = [t / s for t, s in zip(target_shape, vol.shape)]
    return zoom(vol, factors, order=1)  # order=1 = linear


def normalize_01(vol: np.ndarray) -> np.ndarray:
    """Normalize volume to [0, 1]."""
    lo, hi = vol.min(), vol.max()
    if hi - lo < 1e-8:
        return np.zeros_like(vol)
    return (vol - lo) / (hi - lo)


def center_crop_or_pad(vol: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Center crop or zero-pad volume to target shape."""
    result = np.zeros(target_shape, dtype=vol.dtype)
    for d in range(3):
        if vol.shape[d] > target_shape[d]:
            # Crop
            start = (vol.shape[d] - target_shape[d]) // 2
            slc = [slice(None)] * 3
            slc[d] = slice(start, start + target_shape[d])
            vol = vol[tuple(slc)]
        elif vol.shape[d] < target_shape[d]:
            # Pad (handled by zero-init result)
            pass
    # Copy into result with centering
    slices_src = []
    slices_dst = []
    for d in range(3):
        sz = min(vol.shape[d], target_shape[d])
        src_start = (vol.shape[d] - sz) // 2
        dst_start = (target_shape[d] - sz) // 2
        slices_src.append(slice(src_start, src_start + sz))
        slices_dst.append(slice(dst_start, dst_start + sz))
    result[tuple(slices_dst)] = vol[tuple(slices_src)]
    return result


def save_nifti(data: np.ndarray, path: Path):
    """Save as NIfTI with identity affine."""
    img = nib.Nifti1Image(data.astype(np.float32), affine=np.eye(4))
    nib.save(img, str(path))


# ──────────────────────────────────────────────────────────────
# MSD Prostate: T2 + ADC dual-modality
# ──────────────────────────────────────────────────────────────

def process_msd_prostate(raw_dir: Path, output_dir: Path, target_shape=(128, 128, 64)):
    """
    MSD Prostate: 4D NIfTI (H, W, D, 2) → separate T2 and ADC volumes.
    T2 ↔ ADC forms natural cross-modal pair for VICReg pretraining.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    task_dir = raw_dir / 'Task05_Prostate'

    processed = 0
    for split_name, img_dir in [('imagesTr', task_dir / 'imagesTr'),
                                 ('imagesTs', task_dir / 'imagesTs')]:
        if not img_dir.exists():
            continue
        for fn in sorted(img_dir.iterdir()):
            if fn.name.startswith('.') or not fn.name.endswith('.nii.gz'):
                continue

            case_id = fn.stem.replace('.nii', '')  # e.g., "prostate_00"
            case_dir = output_dir / case_id
            case_dir.mkdir(exist_ok=True)

            img = nib.load(str(fn))
            data = img.get_fdata(dtype=np.float32)  # (H, W, D, 2)
            spacing = img.header.get_zooms()[:3]

            # Split modalities
            t2 = data[..., 0]   # T2-weighted
            adc = data[..., 1]  # ADC map

            # Resample to target shape
            t2_resampled = resample_volume(t2, target_shape)
            adc_resampled = resample_volume(adc, target_shape)

            # Normalize
            t2_norm = normalize_01(t2_resampled)
            adc_norm = normalize_01(adc_resampled)

            # Save as cross-modal pair (matching TCIA format: moving=MRI-like, fixed=other)
            save_nifti(t2_norm, case_dir / 'moving.nii.gz')    # T2 as "MRI"
            save_nifti(adc_norm, case_dir / 'fixed.nii.gz')    # ADC as "TRUS-proxy"

            # Save metadata
            meta = {
                'source': 'MSD_Prostate',
                'case_id': case_id,
                'split': split_name.replace('images', '').lower(),
                'original_shape': list(data.shape[:3]),
                'original_spacing': [float(s) for s in spacing],
                'target_shape': list(target_shape),
                'modalities': {'moving': 'T2', 'fixed': 'ADC'},
            }
            with open(case_dir / 'meta.json', 'w') as f:
                json.dump(meta, f, indent=2)

            processed += 1
            if processed % 10 == 0:
                print(f'  MSD Prostate: {processed} cases processed')

    print(f'MSD Prostate: {processed} total cases → {output_dir}')

    # Also process labels (for potential multi-task pretraining)
    label_dir = task_dir / 'labelsTr'
    if label_dir.exists():
        n_labels = 0
        for fn in sorted(label_dir.iterdir()):
            if fn.name.startswith('.') or not fn.name.endswith('.nii.gz'):
                continue
            case_id = fn.stem.replace('.nii', '')
            case_dir = output_dir / case_id
            if not case_dir.exists():
                continue

            lbl = nib.load(str(fn))
            lbl_data = lbl.get_fdata(dtype=np.float32)  # (H, W, D), values: 0=bg, 1=PZ, 2=TZ
            # Binary prostate mask (PZ + TZ)
            mask = (lbl_data > 0).astype(np.float32)
            mask_resampled = resample_volume(mask, target_shape)
            mask_binary = (mask_resampled > 0.5).astype(np.float32)
            save_nifti(mask_binary, case_dir / 'moving_mask.nii.gz')
            n_labels += 1
        print(f'  Labels processed: {n_labels} masks')

    return processed


# ──────────────────────────────────────────────────────────────
# BraTS 2021: 4 MRI modalities
# ──────────────────────────────────────────────────────────────

def process_brats2021(raw_dir: Path, output_dir: Path, target_shape=(128, 128, 64),
                      max_cases: int = 0):
    """
    BraTS 2021: Each case has 4 modalities (flair, t1, t1ce, t2) + segmentation.
    Use T1 ↔ T2 as cross-modal pair (most distinct contrast mechanisms).

    Brain data is resampled and center-cropped to simulate prostate-like FOV.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find case directories
    case_dirs = []
    for d in sorted(raw_dir.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith('.'):
            continue
        # Check for BraTS naming pattern
        if 'BraTS' in d.name:
            case_dirs.append(d)

    if max_cases > 0:
        case_dirs = case_dirs[:max_cases]

    print(f'BraTS 2021: Found {len(case_dirs)} cases')

    processed = 0
    skipped = 0
    for case_src in case_dirs:
        case_id = case_src.name
        case_dst = output_dir / case_id
        case_dst.mkdir(exist_ok=True)

        # Find modality files
        t1_file = None
        t2_file = None
        flair_file = None
        seg_file = None

        for f in case_src.iterdir():
            name = f.name.lower()
            if name.endswith('_t1.nii.gz') or name.endswith('_t1.nii'):
                t1_file = f
            elif name.endswith('_t2.nii.gz') or name.endswith('_t2.nii'):
                t2_file = f
            elif name.endswith('_flair.nii.gz') or name.endswith('_flair.nii'):
                flair_file = f
            elif name.endswith('_seg.nii.gz') or name.endswith('_seg.nii'):
                seg_file = f

        if t1_file is None or t2_file is None:
            skipped += 1
            continue

        try:
            t1_data = nib.load(str(t1_file)).get_fdata(dtype=np.float32)
            t2_data = nib.load(str(t2_file)).get_fdata(dtype=np.float32)
        except Exception as e:
            print(f'  WARN: Failed to load {case_id}: {e}')
            skipped += 1
            continue

        # BraTS is typically (240, 240, 155) at 1mm isotropic
        # Center-crop in Z to ~64 slices, then resample H,W
        # This simulates a small organ FOV similar to prostate

        # Step 1: Find brain content region to avoid empty space
        brain_mask = (t1_data > 0) | (t2_data > 0)
        if brain_mask.sum() == 0:
            skipped += 1
            continue

        # Get Z range of brain content
        z_profile = brain_mask.sum(axis=(0, 1))
        z_nonzero = np.where(z_profile > 0)[0]
        z_center = (z_nonzero[0] + z_nonzero[-1]) // 2

        # Take 64 slices centered on brain center
        z_start = max(0, z_center - 32)
        z_end = min(t1_data.shape[2], z_start + 64)
        z_start = z_end - 64  # ensure exactly 64

        t1_crop = t1_data[:, :, z_start:z_end]
        t2_crop = t2_data[:, :, z_start:z_end]

        # Step 2: Resample to target shape
        t1_resampled = resample_volume(t1_crop, target_shape)
        t2_resampled = resample_volume(t2_crop, target_shape)

        # Step 3: Normalize
        t1_norm = normalize_01(t1_resampled)
        t2_norm = normalize_01(t2_resampled)

        # Save as cross-modal pair
        save_nifti(t1_norm, case_dst / 'moving.nii.gz')   # T1 as "MRI"
        save_nifti(t2_norm, case_dst / 'fixed.nii.gz')    # T2 as "other modality"

        # Process brain mask if segmentation available
        if seg_file is not None:
            try:
                seg_data = nib.load(str(seg_file)).get_fdata(dtype=np.float32)
                seg_crop = seg_data[:, :, z_start:z_end]
                brain_binary = (seg_crop > 0).astype(np.float32)
                brain_resampled = resample_volume(brain_binary, target_shape)
                brain_mask_final = (brain_resampled > 0.5).astype(np.float32)
                save_nifti(brain_mask_final, case_dst / 'moving_mask.nii.gz')
            except Exception:
                pass

        # Save metadata
        meta = {
            'source': 'BraTS2021',
            'case_id': case_id,
            'original_shape': list(t1_data.shape),
            'z_crop': [int(z_start), int(z_end)],
            'target_shape': list(target_shape),
            'modalities': {'moving': 'T1', 'fixed': 'T2'},
        }
        with open(case_dst / 'meta.json', 'w') as f:
            json.dump(meta, f, indent=2)

        processed += 1
        if processed % 50 == 0:
            print(f'  BraTS 2021: {processed} cases processed')

    print(f'BraTS 2021: {processed} processed, {skipped} skipped → {output_dir}')
    return processed


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description='Preprocess external datasets for SSL pretraining')
    p.add_argument('--dataset', type=str, default='all',
                   choices=['msd_prostate', 'brats2021', 'all'])
    p.add_argument('--raw_dir', type=str,
                   default=str(PROJECT_ROOT / 'data' / 'raw_images_dataset'))
    p.add_argument('--output_dir', type=str,
                   default=str(PROJECT_ROOT / 'data' / 'ssl_pretrain'))
    p.add_argument('--target_shape', type=int, nargs=3, default=[128, 128, 64])
    p.add_argument('--brats_max_cases', type=int, default=0,
                   help='Max BraTS cases to process (0=all)')
    args = p.parse_args()

    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    target_shape = tuple(args.target_shape)

    print(f'Target shape: {target_shape}')

    if args.dataset in ('msd_prostate', 'all'):
        msd_dir = raw_dir / 'MSD_Prostate'
        if msd_dir.exists():
            print('\n=== Processing MSD Prostate ===')
            process_msd_prostate(msd_dir, output_dir / 'MSD_Prostate', target_shape)
        else:
            print(f'WARN: MSD Prostate not found at {msd_dir}')

    if args.dataset in ('brats2021', 'all'):
        # BraTS extracted structure: may be nested
        brats_dir = raw_dir / 'BraTS2021'
        # Check for nested structure
        possible_dirs = [
            brats_dir,
            brats_dir / 'BraTS2021_Training_Data',
            brats_dir / 'training_data',
        ]
        actual_dir = None
        for d in possible_dirs:
            if d.exists() and any(d.iterdir()):
                # Check if contains BraTS case directories
                subdirs = [x for x in d.iterdir() if x.is_dir() and 'BraTS' in x.name]
                if subdirs:
                    actual_dir = d
                    break

        if actual_dir is not None:
            print(f'\n=== Processing BraTS 2021 (from {actual_dir}) ===')
            process_brats2021(actual_dir, output_dir / 'BraTS2021', target_shape,
                              max_cases=args.brats_max_cases)
        else:
            print(f'WARN: BraTS 2021 case directories not found under {brats_dir}')
            print('  (BraTS may still be extracting. Run with --dataset msd_prostate first.)')

    print('\nDone!')


if __name__ == '__main__':
    main()
