#!/usr/bin/env python
"""
SAMmorph framework: evaluate VoxelMorph / TransMorph / CorrMLP / SAMmorph
on the mu-RegPro holdout test set (35 cases).

Outputs both:
1. Legacy test-set metrics (TRE + DSC + HD95) used in earlier sessions
2. Official μ-RegPro metrics (DSC / RDSC / TRE / RTRE / RTs / HD95 / Score)

Usage:
    cd /root/autodl-tmp/Project_miccai/pipelines/SAMmorph
    conda run -n mic python eval_tre_testset.py --method voxelmorph
    conda run -n mic python eval_tre_testset.py --method transmorph
    conda run -n mic python eval_tre_testset.py --method corrmlp
    conda run -n mic python eval_tre_testset.py --method sammorph
    conda run -n mic python eval_tre_testset.py --method all
"""

import argparse
import json
import os
import sys
from glob import glob
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.metrics import compute_hausdorff_distance
from scipy.ndimage import binary_erosion, center_of_mass, distance_transform_edt, generate_binary_structure

# ── paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path("/root/autodl-tmp/Project_miccai")
SAMMORPH_ROOT = PROJECT_ROOT / "pipelines" / "SAMmorph"
HOLDOUT_ROOT = PROJECT_ROOT / "data" / "raw_images_dataset" / "holdout"
LEGACY_RESULTS_DIR = PROJECT_ROOT / "results" / "test_set" / "baselines"
OFFICIAL_RESULTS_ROOT = PROJECT_ROOT / "results" / "test"
LEGACY_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OFFICIAL_RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

# Add SAMmorph root to path for model loading
sys.path.insert(0, str(SAMMORPH_ROOT))

# Checkpoints
CKPTS = {
    "voxelmorph": SAMMORPH_ROOT / "logs/Mureg/voxelmorph_mureg/checkpoints",
    "transmorph": SAMMORPH_ROOT / "logs/Mureg/transmorph_mureg/checkpoints",
    "corrmlp": SAMMORPH_ROOT / "logs/Mureg/corrmlp_mureg/checkpoints",
    "sammorph": SAMMORPH_ROOT / "logs/Mureg/segmet_cycle_full/checkpoints",
}

# mu-RegPro raw data uses 0.8 mm isotropic spacing
SPACING_MM = 0.8
LM_NAMES = ["apex", "base", "lesion", "urethra"]
CH_NAMES = ["prostate", "lesion", "zonal", "urethra", "ch4", "ch5"]

# Padding for raw data → (128, 128, 128)
# MR: (120, 128, 128) → pad ((4,4), (0,0), (0,0))
# US: (81, 118, 88) → pad ((23,24), (5,5), (20,20))
MR_PAD = ((0, 0), (4, 4), (0, 0), (0, 0))
US_PAD = ((0, 0), (23, 24), (5, 5), (20, 20))
MR_PAD_OFFSET = np.array([4, 0, 0], dtype=np.float64)
US_PAD_OFFSET = np.array([23, 5, 20], dtype=np.float64)
PADDED_SHAPE = (128, 128, 128)


# ── helpers ────────────────────────────────────────────────────────────────

def get_reference_grid3d(shape, device):
    mesh = [torch.linspace(-1, 1, s, device=device) for s in shape]
    grid = torch.stack(torch.meshgrid(*mesh, indexing="ij"))
    return grid.unsqueeze(0).float()


def warp3d(img, ddf):
    """Warp img with DDF using SAMmorph pulling convention."""
    grid = get_reference_grid3d(img.shape[-3:], img.device)
    new_grid = grid + ddf
    new_grid = new_grid.permute(0, 2, 3, 4, 1)
    new_grid = new_grid[..., [2, 1, 0]]
    return F.grid_sample(img, new_grid, mode="bilinear", align_corners=False)


def dice_score(pred, target):
    pred_b = (pred > 0.5).astype(np.float32)
    tgt_b = (target > 0.5).astype(np.float32)
    intersection = (pred_b * tgt_b).sum()
    if pred_b.sum() + tgt_b.sum() == 0:
        return 1.0
    return 2.0 * intersection / (pred_b.sum() + tgt_b.sum())


def compute_hd95_mm(pred, target, spacing):
    pred_t = torch.from_numpy((pred > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    tgt_t = torch.from_numpy((target > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    try:
        hd95 = compute_hausdorff_distance(
            pred_t,
            tgt_t,
            include_background=False,
            percentile=95,
            spacing=spacing,
        ).item()
    except Exception:
        hd95 = float("nan")
    return hd95


def compute_hd95_vox(mask_true, mask_pred):
    t = (mask_true > 0.5).astype(np.uint8)
    p = (mask_pred > 0.5).astype(np.uint8)
    if t.sum() == 0 or p.sum() == 0:
        return 0.0
    struct = generate_binary_structure(3, 1)
    t_border = np.argwhere(t ^ binary_erosion(t, structure=struct))
    p_border = np.argwhere(p ^ binary_erosion(p, structure=struct))
    if len(t_border) == 0 or len(p_border) == 0:
        return 0.0
    dt_t = distance_transform_edt(~(t.astype(bool)))
    dt_p = distance_transform_edt(~(p.astype(bool)))
    sds1 = dt_t[p_border[:, 0], p_border[:, 1], p_border[:, 2]]
    sds2 = dt_p[t_border[:, 0], t_border[:, 1], t_border[:, 2]]
    sds = np.concatenate([sds1, sds2])
    return float(np.percentile(sds, 95))


def make_gaussian_blob(shape, center_voxel, sigma=2.0):
    coords = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]].astype(np.float64)
    diff = coords - np.array(center_voxel)[:, None, None, None]
    blob = np.exp(-0.5 * np.sum(diff ** 2, axis=0) / sigma ** 2)
    return blob.astype(np.float32)


def warp_landmark_blob(ddf_tensor, lm_voxel_padded, padded_shape, sigma=2.0):
    blob = make_gaussian_blob(padded_shape, lm_voxel_padded, sigma=sigma)
    blob_t = torch.from_numpy(blob).unsqueeze(0).unsqueeze(0).float().to(ddf_tensor.device)
    warped = warp3d(blob_t, ddf_tensor)
    warped_np = warped[0, 0].detach().cpu().numpy()
    if warped_np.max() <= 0:
        return None
    warped_np[warped_np < 0.01 * warped_np.max()] = 0
    if warped_np.sum() < 1e-8:
        return None
    return np.array(center_of_mass(warped_np))


def compute_neg_jac(ddf_np):
    """Compute |J|<0 percentage from DDF (3, H, W, D)."""
    d0 = np.gradient(ddf_np[0], axis=0) + 1
    d1 = np.gradient(ddf_np[0], axis=1)
    d2 = np.gradient(ddf_np[0], axis=2)
    d3 = np.gradient(ddf_np[1], axis=0)
    d4 = np.gradient(ddf_np[1], axis=1) + 1
    d5 = np.gradient(ddf_np[1], axis=2)
    d6 = np.gradient(ddf_np[2], axis=0)
    d7 = np.gradient(ddf_np[2], axis=1)
    d8 = np.gradient(ddf_np[2], axis=2) + 1
    j = d0 * (d4 * d8 - d5 * d7) - d1 * (d3 * d8 - d5 * d6) + d2 * (d3 * d7 - d4 * d6)
    return float((j < 0).sum() / j.size * 100)


def compute_centroid(mask):
    if mask.sum() < 10:
        return None
    return np.array(center_of_mass(mask > 0.5), dtype=np.float64)


def centroid_mae_vox(c_true, c_pred):
    diff_vox = c_true - c_pred
    return float(np.mean(np.abs(diff_vox)))


def official_rms(values):
    return float(np.sqrt(np.mean(np.array(values, dtype=np.float64) ** 2)))


def compute_official_score(dsc, rdsc, tre_norm, rtre_norm, rts_norm, hd95_norm):
    return (
        0.2 * dsc
        + 0.1 * rdsc
        + 0.3 * (1 - tre_norm)
        + 0.1 * (1 - rtre_norm)
        + 0.1 * (1 - rts_norm)
        + 0.2 * (1 - hd95_norm)
    )


def extract_landmarks_from_raw_labels(mr_labels, us_labels):
    """Extract landmarks (voxel coords) from raw 6-channel label maps."""
    lm = {"mr": {}, "us": {}}
    for modality, labels in [("mr", mr_labels), ("us", us_labels)]:
        prostate = labels[..., 0]
        z_profile = prostate.sum(axis=(0, 1))
        z_indices = np.where(z_profile > 0)[0]
        if len(z_indices) >= 2:
            z_min, z_max = z_indices[0], z_indices[-1]
            apex_slice = prostate[:, :, z_min]
            if apex_slice.sum() > 0:
                com = center_of_mass(apex_slice)
                lm[modality]["apex"] = np.array([com[0], com[1], z_min], dtype=np.float64)
            base_slice = prostate[:, :, z_max]
            if base_slice.sum() > 0:
                com = center_of_mass(base_slice)
                lm[modality]["base"] = np.array([com[0], com[1], z_max], dtype=np.float64)
        if labels.shape[-1] > 1:
            lesion = labels[..., 1]
            if lesion.sum() >= 10:
                lm[modality]["lesion"] = np.array(center_of_mass(lesion > 0.5), dtype=np.float64)
        if labels.shape[-1] > 3:
            urethra = labels[..., 3]
            if urethra.sum() >= 10:
                lm[modality]["urethra"] = np.array(center_of_mass(urethra > 0.5), dtype=np.float64)
    return lm


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ── model loading ──────────────────────────────────────────────────────────

def load_model(method):
    ckpt_dir = CKPTS[method]
    best_ckpts = sorted(glob(str(ckpt_dir / "best*.pt")))
    assert best_ckpts, f"No best checkpoint in {ckpt_dir}"
    ckpt_path = best_ckpts[0]
    print(f"Loading {method} from {ckpt_path}")
    model = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
    model.eval()
    model.cuda()
    return model


def run_inference(model, method, fx_img, mv_img, fx_preseg=None, mv_preseg=None):
    with torch.no_grad():
        if method in ["voxelmorph", "transmorph"]:
            input_cat = torch.cat([fx_img, mv_img], dim=1)
            _, ddf = model(input_cat)
        elif method == "corrmlp":
            _, ddf = model(fx_img, mv_img)
        elif method == "sammorph":
            input_tensors = [fx_img, mv_img, fx_preseg, mv_preseg]
            input_cat = torch.cat(input_tensors, dim=1)
            input_seg = [fx_preseg, mv_preseg]
            ddf_fwd, ddf_rev = model(input_cat, input_seg)
            ddf = (ddf_fwd - ddf_rev) / 2.0
        else:
            raise ValueError(f"Unknown method: {method}")
    return ddf


# ── main evaluation ────────────────────────────────────────────────────────

def evaluate_method(method, max_cases=0):
    print("=" * 60)
    print(f"Evaluating {method.upper()} on mu-RegPro test set")
    print("=" * 60)

    model = load_model(method)

    mr_paths = sorted(glob(str(HOLDOUT_ROOT / "mr_images" / "*.nii.gz")))
    assert len(mr_paths) == 35, f"Expected 35 test cases, got {len(mr_paths)}"
    if max_cases > 0:
        mr_paths = mr_paths[:max_cases]
        print(f"Smoke test mode: evaluating first {len(mr_paths)} case(s)")

    results = {
        "method": method,
        "split": "test",
        "n_cases": len(mr_paths),
        "per_case": [],
        "summary": {},
    }

    all_dsc = []
    all_dsc_prereg = []
    all_hd95_mm = []
    all_hd95_vox = []
    all_hd95_prereg_vox = []
    all_jac = []
    all_tre_pre = []
    all_tre_post = []
    all_label_maes = []
    all_label_maes_prereg = []
    per_lm_tre = {n: [] for n in LM_NAMES}
    per_lm_tre_pre = {n: [] for n in LM_NAMES}

    for i, mr_path in enumerate(mr_paths):
        case_id = Path(mr_path).stem.replace(".nii", "")
        print(f"\n{'─' * 50}")
        print(f"Case {i + 1}/{len(mr_paths)}: {case_id}")

        mr_img = np.squeeze(nib.load(mr_path).get_fdata()).astype(np.float32)
        us_img = np.squeeze(nib.load(str(HOLDOUT_ROOT / "us_images" / f"{case_id}.nii.gz")).get_fdata()).astype(np.float32)
        mr_labels = (nib.load(str(HOLDOUT_ROOT / "mr_labels" / f"{case_id}.nii.gz")).get_fdata() > 127).astype(np.float32)
        us_labels = (nib.load(str(HOLDOUT_ROOT / "us_labels" / f"{case_id}.nii.gz")).get_fdata() > 127).astype(np.float32)

        mr_prostate = mr_labels[..., 0]
        us_prostate = us_labels[..., 0]

        mr_data = np.pad(mr_img[None, ...], MR_PAD, mode="constant")
        us_data = np.pad(us_img[None, ...], US_PAD, mode="constant")
        mr_mask_data = np.pad(mr_prostate[None, ...], MR_PAD, mode="constant")
        us_mask_data = np.pad(us_prostate[None, ...], US_PAD, mode="constant")

        mr_labels_t = np.pad(np.transpose(mr_labels, (3, 0, 1, 2)), MR_PAD, mode="constant")
        us_labels_t = np.pad(np.transpose(us_labels, (3, 0, 1, 2)), US_PAD, mode="constant")

        fx_img_t = torch.from_numpy(us_data).unsqueeze(0).float().cuda()
        mv_img_t = torch.from_numpy(mr_data).unsqueeze(0).float().cuda()
        fx_mask_t = torch.from_numpy(us_mask_data).unsqueeze(0).float().cuda()
        mv_mask_t = torch.from_numpy(mr_mask_data).unsqueeze(0).float().cuda()
        mr_labels_tensor = torch.from_numpy(mr_labels_t).unsqueeze(0).float().cuda()

        fx_preseg = fx_mask_t if method == "sammorph" else None
        mv_preseg = mv_mask_t if method == "sammorph" else None
        ddf = run_inference(model, method, fx_img_t, mv_img_t, fx_preseg, mv_preseg)

        print(f"  DDF range: [{ddf.min():.4f}, {ddf.max():.4f}]")

        wp_mask = warp3d(mv_mask_t, ddf)
        dsc_val = dice_score(wp_mask[0, 0].detach().cpu().numpy(), fx_mask_t[0, 0].detach().cpu().numpy())
        dsc_pre = dice_score(mv_mask_t[0, 0].detach().cpu().numpy(), fx_mask_t[0, 0].detach().cpu().numpy())
        all_dsc.append(dsc_val)
        all_dsc_prereg.append(dsc_pre)
        print(f"  DSC: {dsc_val:.4f} (pre: {dsc_pre:.4f})")

        hd95_mm = compute_hd95_mm(
            wp_mask[0, 0].detach().cpu().numpy(),
            fx_mask_t[0, 0].detach().cpu().numpy(),
            [SPACING_MM] * 3,
        )
        hd95_vox = compute_hd95_vox(
            fx_mask_t[0, 0].detach().cpu().numpy(),
            wp_mask[0, 0].detach().cpu().numpy(),
        )
        hd95_prereg_vox = compute_hd95_vox(
            fx_mask_t[0, 0].detach().cpu().numpy(),
            mv_mask_t[0, 0].detach().cpu().numpy(),
        )
        all_hd95_mm.append(hd95_mm)
        all_hd95_vox.append(hd95_vox)
        all_hd95_prereg_vox.append(hd95_prereg_vox)
        print(f"  HD95: {hd95_mm:.2f} mm | {hd95_vox:.2f} vox (pre: {hd95_prereg_vox:.2f})")

        neg_jac = compute_neg_jac(ddf[0].detach().cpu().numpy())
        all_jac.append(neg_jac)
        print(f"  |J|<0: {neg_jac:.2f}%")

        wp_labels = warp3d(mr_labels_tensor, ddf)[0].detach().cpu().numpy()
        case_maes = []
        case_maes_prereg = []
        for ch in range(6):
            fx_ch = us_labels_t[ch]
            mv_ch = mr_labels_t[ch]
            wp_ch = wp_labels[ch]

            if fx_ch.sum() < 10:
                continue
            if mv_ch.sum() < 10 and wp_ch.sum() < 10:
                continue

            c_fx = compute_centroid(fx_ch)
            c_wp = compute_centroid(wp_ch)
            c_mv = compute_centroid(mv_ch)
            if c_fx is not None and c_wp is not None:
                case_maes.append(centroid_mae_vox(c_fx, c_wp))
            if c_fx is not None and c_mv is not None:
                case_maes_prereg.append(centroid_mae_vox(c_fx, c_mv))

        lm = extract_landmarks_from_raw_labels(mr_labels, us_labels)
        lm_mr = lm["mr"]
        lm_us = lm["us"]

        case_tre_pre = []
        case_tre_post = []
        case_pt_tres = []
        case_info = {
            "case_id": case_id,
            "dsc": dsc_val,
            "dsc_prereg": dsc_pre,
            "hd95_mm": hd95_mm,
            "hd95_vox": hd95_vox,
            "hd95_prereg_vox": hd95_prereg_vox,
            "neg_jac": neg_jac,
        }

        for lm_name in LM_NAMES:
            if lm_name not in lm_mr or lm_name not in lm_us:
                continue

            mr_vox = lm_mr[lm_name] + MR_PAD_OFFSET
            us_vox = lm_us[lm_name] + US_PAD_OFFSET

            tre_pre = float(np.linalg.norm((mr_vox - us_vox) * SPACING_MM))
            case_tre_pre.append(tre_pre)
            per_lm_tre_pre[lm_name].append(tre_pre)

            warped = warp_landmark_blob(ddf, mr_vox, PADDED_SHAPE, sigma=2.0)
            if warped is None:
                print(f"    {lm_name}: warp failed")
                continue

            tre = float(np.linalg.norm((warped - us_vox) * SPACING_MM))
            case_tre_post.append(tre)
            per_lm_tre[lm_name].append(tre)
            case_pt_tres.append({"lm": lm_name, "tre_mm": tre})
            case_info[f"tre_{lm_name}"] = tre
            print(f"    {lm_name}: TRE={tre:.2f}mm (pre={tre_pre:.2f}mm)")

        if case_tre_post:
            mean_tre = float(np.mean(case_tre_post))
            mean_tre_pre = float(np.mean(case_tre_pre))
            all_tre_post.append(mean_tre)
            all_tre_pre.append(mean_tre_pre)
            case_info["tre_mean"] = mean_tre
            case_info["tre_pre_mean"] = mean_tre_pre
            print(f"  Case mean TRE: {mean_tre:.2f}mm (pre: {mean_tre_pre:.2f}mm)")

        if case_maes:
            case_info["official_tre_rms_vox"] = official_rms(case_maes)
            all_label_maes.append(case_maes)
        if case_maes_prereg:
            case_info["official_tre_prereg_rms_vox"] = official_rms(case_maes_prereg)
            all_label_maes_prereg.append(case_maes_prereg)
        case_info["pt_tres"] = case_pt_tres
        results["per_case"].append(case_info)

        del fx_img_t, mv_img_t, fx_mask_t, mv_mask_t, mr_labels_tensor, ddf, wp_mask, wp_labels
        if fx_preseg is not None:
            del fx_preseg, mv_preseg
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print(f"SUMMARY: {method.upper()} on mu-RegPro test")
    print("=" * 60)

    results["summary"] = {
        "dsc_mean": float(np.mean(all_dsc)),
        "dsc_std": float(np.std(all_dsc)),
        "hd95_mean": float(np.nanmean(all_hd95_mm)),
        "hd95_std": float(np.nanstd(all_hd95_mm)),
        "neg_jac_mean": float(np.mean(all_jac)),
        "neg_jac_std": float(np.std(all_jac)),
    }

    if all_tre_post:
        results["summary"]["tre_mean"] = float(np.mean(all_tre_post))
        results["summary"]["tre_std"] = float(np.std(all_tre_post))
        results["summary"]["tre_pre_mean"] = float(np.mean(all_tre_pre))

    results["per_landmark_tre"] = {}
    for lm_name in LM_NAMES:
        if per_lm_tre[lm_name]:
            results["per_landmark_tre"][lm_name] = {
                "mean": float(np.mean(per_lm_tre[lm_name])),
                "std": float(np.std(per_lm_tre[lm_name])),
                "n": len(per_lm_tre[lm_name]),
                "pre_mean": float(np.mean(per_lm_tre_pre[lm_name])) if per_lm_tre_pre[lm_name] else None,
            }

    print(f"  DSC:  {results['summary']['dsc_mean']:.4f} ± {results['summary']['dsc_std']:.4f}")
    print(f"  HD95: {results['summary']['hd95_mean']:.2f} ± {results['summary']['hd95_std']:.2f} mm")
    if all_tre_post:
        print(
            f"  TRE:  {results['summary']['tre_mean']:.2f} ± {results['summary']['tre_std']:.2f} mm "
            f"(pre: {results['summary']['tre_pre_mean']:.2f})"
        )
    for lm_name in LM_NAMES:
        if lm_name in results["per_landmark_tre"]:
            d = results["per_landmark_tre"][lm_name]
            print(f"    {lm_name}: {d['mean']:.2f} ± {d['std']:.2f} mm (n={d['n']})")

    n = len(all_dsc)
    n68 = max(1, int(round(n * 0.68)))

    dscs = np.array(all_dsc)
    fin_dsc = float(np.mean(dscs))
    fin_rdsc = float(np.mean(np.sort(dscs)[::-1][:n68]))

    per_case_rms = [official_rms(maes) for maes in all_label_maes]
    per_case_rms_prereg = [official_rms(maes) for maes in all_label_maes_prereg]
    fin_tre = float(np.mean(per_case_rms))
    fin_rtre = float(np.mean(np.sort(np.array(per_case_rms))[:n68]))
    fin_tre_prereg = float(np.mean(per_case_rms_prereg))
    fin_rtre_prereg = float(np.mean(np.sort(np.array(per_case_rms_prereg))[:n68]))

    rts_per_case = []
    rts_prereg_per_case = []
    for maes in all_label_maes:
        n_labels_68 = max(1, int(round(len(maes) * 0.68)))
        rts_per_case.append(official_rms(np.sort(maes)[:n_labels_68]))
    for maes in all_label_maes_prereg:
        n_labels_68 = max(1, int(round(len(maes) * 0.68)))
        rts_prereg_per_case.append(official_rms(np.sort(maes)[:n_labels_68]))
    fin_rts = float(np.mean(rts_per_case))
    fin_rts_prereg = float(np.mean(rts_prereg_per_case))

    fin_hd95_vox = float(np.mean(np.array(all_hd95_vox)))
    fin_hd95_prereg_vox = float(np.mean(np.array(all_hd95_prereg_vox)))

    def norm(val, lim):
        return float(np.clip(val / lim, 0.0, 1.0)) if lim not in (None, 0) else None

    tre_norm = norm(fin_tre, fin_tre_prereg)
    rtre_norm = norm(fin_rtre, fin_rtre_prereg)
    rts_norm = norm(fin_rts, fin_rts_prereg)
    hd95_norm = norm(fin_hd95_vox, fin_hd95_prereg_vox)
    fin_score = compute_official_score(fin_dsc, fin_rdsc, tre_norm, rtre_norm, rts_norm, hd95_norm)

    official_results = {
        "method": method,
        "split": "test",
        "n_cases": n,
        "official_metrics": {
            "dsc": fin_dsc,
            "rdsc": fin_rdsc,
            "tre_vox": fin_tre,
            "tre_prereg_vox": fin_tre_prereg,
            "rtre_vox": fin_rtre,
            "rtre_prereg_vox": fin_rtre_prereg,
            "rts_vox": fin_rts,
            "rts_prereg_vox": fin_rts_prereg,
            "hd95_vox": fin_hd95_vox,
            "hd95_prereg_vox": fin_hd95_prereg_vox,
            "tre_norm": tre_norm,
            "rtre_norm": rtre_norm,
            "rts_norm": rts_norm,
            "hd95_norm": hd95_norm,
            "score": fin_score,
        },
        "point_landmark_tre": {
            "mean_mm": float(np.mean([x for x in all_tre_post])) if all_tre_post else None,
            "per_landmark": {
                name: float(np.mean(per_lm_tre[name])) if per_lm_tre[name] else None
                for name in LM_NAMES
            },
        },
        "per_case": [
            {
                "case_id": pc["case_id"],
                "dsc": pc["dsc"],
                "official_tre_rms_vox": pc.get("official_tre_rms_vox"),
                "hd95_vox": pc["hd95_vox"],
                "pt_tres": pc.get("pt_tres", []),
            }
            for pc in results["per_case"]
        ],
    }

    results["official_metrics"] = official_results["official_metrics"]
    results["point_landmark_tre"] = official_results["point_landmark_tre"]

    print("\n" + "=" * 60)
    print(f"OFFICIAL μ-RegPro METRICS — {method.upper()}")
    print("=" * 60)
    print(f"  n_cases = {n}, n68 = {n68}")
    print(f"  DSC            = {fin_dsc:.4f}")
    print(f"  RDSC           = {fin_rdsc:.4f}")
    print(f"  TRE (vox)      = {fin_tre:.3f} (pre: {fin_tre_prereg:.3f})")
    print(f"  RTRE (vox)     = {fin_rtre:.3f} (pre: {fin_rtre_prereg:.3f})")
    print(f"  RTs (vox)      = {fin_rts:.3f} (pre: {fin_rts_prereg:.3f})")
    print(f"  HD95 (vox)     = {fin_hd95_vox:.2f} (pre: {fin_hd95_prereg_vox:.2f})")
    print(f"  Official Score = {fin_score:.4f}")

    legacy_out_path = LEGACY_RESULTS_DIR / f"test_{method}.json"
    with open(legacy_out_path, "w") as f:
        json.dump(results, f, indent=2, cls=NpEncoder)
    print(f"\nLegacy results saved to {legacy_out_path}")

    official_dir = OFFICIAL_RESULTS_ROOT / f"official_{method}"
    official_dir.mkdir(parents=True, exist_ok=True)
    official_out_path = official_dir / "official_metrics.json"
    with open(official_out_path, "w") as f:
        json.dump(official_results, f, indent=2, cls=NpEncoder)
    print(f"Official results saved to {official_out_path}")

    return results, official_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["voxelmorph", "transmorph", "corrmlp", "sammorph", "all"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max_cases", type=int, default=0, help="Evaluate only the first N cases for smoke testing")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.method == "all":
        for m in ["voxelmorph", "transmorph", "corrmlp", "sammorph"]:
            evaluate_method(m, max_cases=args.max_cases)
    else:
        evaluate_method(args.method, max_cases=args.max_cases)
