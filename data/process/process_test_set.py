"""
process_test_set.py
===================
处理 μ-RegPro holdout test set，生成带 landmarks 的 crop_img

步骤：
1. 将 holdout 数据链接到 raw_images/uRegPro/test/
2. 运行 unifier 处理 test split（提取 landmarks）
3. 运行 cropper 处理 test split（物理裁剪 + 坐标变换）

用法：
    conda run -n mic python data/process/process_test_set.py
"""

import sys
from pathlib import Path
import shutil

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.process.unifier import DatasetUnifier
from data.process.config import PATHS

print("=" * 70)
print("μ-RegPro Test Set Processing Pipeline")
print("=" * 70)

# ============================================
# Step 1: Link holdout data to raw_images/uRegPro/test/
# ============================================

holdout_dir = PROJECT_ROOT / 'data' / 'raw_images_dataset' / 'holdout'
test_dir = PROJECT_ROOT / 'data' / 'raw_images' / 'uRegPro' / 'test'

print(f"\n[Step 1] Linking holdout data to test split")
print(f"  Source: {holdout_dir}")
print(f"  Target: {test_dir}")

if not holdout_dir.exists():
    print(f"  ❌ Error: {holdout_dir} does not exist!")
    sys.exit(1)

# Create test directory structure
test_dir.mkdir(parents=True, exist_ok=True)

# Link the 4 subdirectories
for subdir in ['mr_images', 'mr_labels', 'us_images', 'us_labels']:
    src = holdout_dir / subdir
    dst = test_dir / subdir

    if dst.exists():
        if dst.is_symlink():
            print(f"  ✓ {subdir} already linked")
        else:
            print(f"  ⚠️  {subdir} exists but is not a symlink, skipping")
    else:
        dst.symlink_to(src)
        print(f"  ✓ Linked {subdir}")

# Verify
mr_images = list((test_dir / 'mr_images').glob('*.nii.gz'))
print(f"\n  ✓ Found {len(mr_images)} cases in test set")

# ============================================
# Step 2: Run unifier on test split
# ============================================

print(f"\n[Step 2] Running unifier on test split")
print(f"  This will extract landmarks from mr_labels/us_labels")
print(f"  Output: data/unified/uRegPro/test/")

unified_output = PROJECT_ROOT / 'data' / 'unified'
unifier = DatasetUnifier(output_dir=unified_output)

# Process only test split
unifier.process_uregpro(splits=['test'], max_cases=None)

# Check output
unified_test_dir = unified_output / 'uRegPro' / 'test'
if unified_test_dir.exists():
    cases = list(unified_test_dir.iterdir())
    print(f"  ✓ Unified {len(cases)} cases")

    # Check if landmarks.json exists
    sample_case = cases[0] if cases else None
    if sample_case:
        lm_file = sample_case / 'landmarks.json'
        if lm_file.exists():
            print(f"  ✓ landmarks.json generated (sample: {sample_case.name})")
        else:
            print(f"  ⚠️  landmarks.json NOT found in {sample_case.name}")
else:
    print(f"  ❌ Error: {unified_test_dir} not created!")
    sys.exit(1)

# ============================================
# Step 3: Run cropper on test split
# ============================================

print(f"\n[Step 3] Running cropper on test split")
print(f"  This will apply physical FOV crop and transform landmarks")
print(f"  Output: data/crop_img/uRegPro/test/")

# Import cropper functions
from data.process.cropper import (
    CROP_ROOT, UNIFIED_ROOT, TARGET_SHAPE,
    UREGPRO_CROP_FOV_MM, process_uregpro_case
)

crop_test_dir = CROP_ROOT / 'uRegPro' / 'test'
crop_test_dir.mkdir(parents=True, exist_ok=True)

# Process all test cases
from tqdm import tqdm

unified_cases = sorted(unified_test_dir.iterdir())
print(f"  Processing {len(unified_cases)} cases...")

success_count = 0
for case_dir in tqdm(unified_cases, desc="Cropping"):
    if not case_dir.is_dir():
        continue

    case_id = case_dir.name
    dst_dir = crop_test_dir / case_id

    # Skip if already processed
    if (dst_dir / 'landmarks.json').exists():
        success_count += 1
        continue

    # Run cropper
    try:
        result = process_uregpro_case(
            src_dir=case_dir,
            dst_dir=dst_dir,
            crop_fov_mm=UREGPRO_CROP_FOV_MM
        )
        if result:
            success_count += 1
    except Exception as e:
        print(f"\n  ❌ Error processing {case_id}: {e}")

print(f"\n  ✓ Successfully cropped {success_count}/{len(unified_cases)} cases")

# ============================================
# Step 4: Verify final output
# ============================================

print(f"\n[Step 4] Verifying final output")

# Check a sample case
sample_cases = list(crop_test_dir.iterdir())[:3]
for case_dir in sample_cases:
    if not case_dir.is_dir():
        continue

    required_files = [
        'fixed.nii.gz', 'moving.nii.gz',
        'fixed_mask.nii.gz', 'moving_mask.nii.gz',
        'landmarks.json', 'meta.json'
    ]

    missing = [f for f in required_files if not (case_dir / f).exists()]

    if missing:
        print(f"  ⚠️  {case_dir.name}: Missing {missing}")
    else:
        print(f"  ✓ {case_dir.name}: All files present")

        # Check landmarks.json content
        import json
        with open(case_dir / 'landmarks.json') as f:
            lm = json.load(f)

        if 'paired_landmarks' in lm:
            n_landmarks = len(lm['paired_landmarks'])
            print(f"      → {n_landmarks} paired landmarks")
        else:
            print(f"      → No paired_landmarks found!")

print("\n" + "=" * 70)
print("✅ Test set processing complete!")
print("=" * 70)
print(f"\nFinal output: {crop_test_dir}")
print(f"Total cases: {len(list(crop_test_dir.iterdir()))}")
print("\nYou can now run evaluation with landmarks:")
print("  conda run -n mic python scripts/eval_m2_m3_pipeline.py --split test")
