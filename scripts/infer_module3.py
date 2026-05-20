"""
infer_module3.py
================
Batch inference script for Module 3 registration.

Features:
    - Load trained checkpoint (any arch: single/cascade, any depth)
    - Run inference on val split (8 cases)
    - Optionally apply test-time instance optimization
    - Compute all metrics (DSC / HD95 / MSD / TRE / |J|<0%)
    - Save per-case: registered images + DDFs + metrics
    - Print comparison table (pre-reg vs model vs model+IO)

Usage:
    # Basic inference with best NCC+MIND checkpoint
    python scripts/infer_module3.py \
        --checkpoint checkpoints/module3_ncc_mind/best.pth

    # With instance optimization (20 steps)
    python scripts/infer_module3.py \
        --checkpoint checkpoints/module3_ncc_mind/best.pth \
        --io_steps 20

    # Depth-4 model
    python scripts/infer_module3.py \
        --checkpoint checkpoints/module3_depth4_ncc_mind/best.pth \
        --depth 4

    # Save outputs (NIfTI + DDF)
    python scripts/infer_module3.py \
        --checkpoint checkpoints/module3_ncc_mind/best.pth \
        --io_steps 20 --save_outputs
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import nibabel as nib

# ── Path setup ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.module_3_reg import (
    build_reg_net,
    evaluate_single, RegistrationEvaluator,
    URegProModule3Dataset,
    LANDMARK_TYPES, SPACING,
)
from models.module_3_reg.warp import warp_image, warp_label, warp_points, compose_ddfs
from models.module_3_reg.instance_optimize import build_instance_optimizer
from models.module_3_reg.losses import MIND_SSC


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────

def batch_to_device(batch: dict, device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def compute_pre_reg_tre(lm_moving, lm_fixed, valid_mask, spacing=SPACING):
    """Compute pre-registration TRE (mm) from raw landmark positions."""
    sp = torch.tensor(spacing, dtype=torch.float32, device=lm_moving.device)
    diff = (lm_moving - lm_fixed) * sp  # (B, N, 3) mm
    tre_per = diff.norm(dim=-1)  # (B, N)
    if valid_mask is not None:
        v = valid_mask.float()
        n_v = v.sum(dim=-1).clamp(min=1.0)
        tre_mean = (tre_per * v).sum(dim=-1) / n_v
    else:
        tre_mean = tre_per.mean(dim=-1)
    return tre_mean.item(), tre_per.squeeze(0).tolist()


def save_nifti(data_np, path, affine=np.eye(4)):
    """Save numpy array as NIfTI."""
    img = nib.Nifti1Image(data_np.astype(np.float32), affine)
    nib.save(img, str(path))


# ──────────────────────────────────────────────────────────────────
# Main Inference
# ──────────────────────────────────────────────────────────────────

def run_inference(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ── Dataset ───────────────────────────────────────────────────
    val_ds = URegProModule3Dataset(
        split='val', augment=False,
        use_prior_ddf=args.use_prior,
        use_tps_prior=args.use_tps_prior,
        tps_smoothing=args.tps_smoothing,
    )
    print(f'Val cases: {len(val_ds)}')

    # ── Model ─────────────────────────────────────────────────────
    # MIND input: override in_channels
    mind_preprocessor = None
    if args.mind_input:
        args.in_channels = 24
        mind_preprocessor = MIND_SSC(delta=1, sigma=0.8).to(device)
        print(f'MIND input mode: in_channels=24')

    model = build_reg_net(config={
        'arch': args.arch,
        'in_channels': args.in_channels,
        'num_channel_initial': args.nci,
        'depth': args.depth,
        'depth_stage1': args.depth,
        'depth_stage2': args.depth,
        'extract_levels': list(range(args.depth + 1)),
        'use_prior': args.use_prior or args.use_tps_prior,
        'mask_fusion': getattr(args, 'mask_fusion', 'concat'),
    }).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    ckpt_epoch = ckpt.get('epoch', '?')
    ckpt_dsc = ckpt.get('best_dsc', '?')
    print(f'Model: {args.arch}, depth={args.depth}, params={n_params/1e6:.2f}M')
    print(f'Checkpoint: {args.checkpoint} (epoch={ckpt_epoch}, DSC={ckpt_dsc})')

    # ── Instance Optimizer ────────────────────────────────────────
    io_optimizer = None
    if args.io_steps > 0:
        io_optimizer = build_instance_optimizer({
            'io_steps': args.io_steps,
            'io_lr': args.io_lr,
            'io_lambda_ncc': args.io_lambda_ncc,
            'io_lambda_mind': args.io_lambda_mind,
            'io_lambda_dice': args.io_lambda_dice,
            'io_lambda_smooth': args.io_lambda_smooth,
            'io_lambda_jac': args.io_lambda_jac,
            'io_lambda_lm': args.io_lambda_lm,
            'io_lambda_prior': args.io_lambda_prior,
            'spacing': SPACING,
            'io_ncc_win': args.io_ncc_win,
            'io_verbose': args.verbose,
            'io_cosine_lr': args.cosine_lr,
            'io_grad_clip': args.io_grad_clip,
            'io_lm_loss_type': args.lm_loss_type,
            'io_lm_robust_c': args.lm_robust_c,
            'io_irls_interval': args.irls_interval,
            'io_irls_type': args.irls_type,
            'io_irls_c': args.irls_c,
        })
        lm_str = f', lambda_lm={args.io_lambda_lm}' if args.io_lambda_lm > 0 else ''
        print(f'Instance optimization: {args.io_steps} steps, lr={args.io_lr}{lm_str}')

    # ── Output dir ────────────────────────────────────────────────
    out_dir = Path(args.output_dir) if args.output_dir else None
    if args.save_outputs and out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    # ── Evaluators ────────────────────────────────────────────────
    eval_model = RegistrationEvaluator()
    eval_io = RegistrationEvaluator() if io_optimizer else None
    eval_prereg = RegistrationEvaluator()

    all_results = []

    # ── Inference loop ────────────────────────────────────────────
    print(f'\n{"="*70}')
    print(f'Running inference on {len(val_ds)} val cases...')
    print(f'{"="*70}')

    for idx in range(len(val_ds)):
        batch = val_ds[idx]
        case_id = batch['case_id']

        # Add batch dimension
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.unsqueeze(0).to(device)

        moving = batch['moving']
        fixed = batch['fixed']
        moving_mask = batch['moving_mask']
        fixed_mask = batch['fixed_mask']
        lm_moving = batch['lm_moving']
        lm_fixed = batch['lm_fixed']
        valid_mask = batch['valid_mask']
        prior_ddf = batch['prior_ddf']

        # ── Pre-registration TRE ──────────────────────────────────
        prereg_tre_mean, prereg_tre_per = compute_pre_reg_tre(
            lm_moving, lm_fixed, valid_mask)

        prereg_result = {
            'dsc': 0.0, 'hd95': 0.0, 'msd': 0.0, 'neg_jac_pct': 0.0,
            'tre_mean': prereg_tre_mean,
            'tre_per_lm': prereg_tre_per,
        }
        eval_prereg.add(prereg_result, case_id)

        # ── Model forward ─────────────────────────────────────────
        t0 = time.time()
        with torch.no_grad():
            # First pass
            fwd_kwargs = {}
            if args.use_prior or args.use_tps_prior:
                fwd_kwargs['prior_ddf'] = prior_ddf
            if args.in_channels == 4 and not args.mind_input:
                fwd_kwargs['moving_mask'] = moving_mask
                fwd_kwargs['fixed_mask'] = fixed_mask
            elif getattr(args, 'mask_fusion', 'concat') == 'enhance':
                fwd_kwargs['moving_mask'] = moving_mask
                fwd_kwargs['fixed_mask'] = fixed_mask

            # MIND input preprocessing
            if mind_preprocessor is not None:
                mind_mov = mind_preprocessor.compute_descriptor(moving)
                mind_fix = mind_preprocessor.compute_descriptor(fixed)
                fwd_kwargs['raw_moving'] = moving
                output = model(mind_mov, mind_fix, **fwd_kwargs)
            else:
                output = model(moving, fixed, **fwd_kwargs)

            ddf = output['ddf']

            # Recursive passes (if --recursive_iters > 1)
            for rec_i in range(1, args.recursive_iters):
                # Warp original moving image with accumulated DDF
                moved_rec = warp_image(moving, ddf)
                # Run M3 again on (warped_moving, fixed) → residual correction
                output_rec = model(moved_rec, fixed)
                delta_ddf = output_rec['ddf'] * args.recursive_scale
                # Compose DDFs strictly: ddf_total = ddf ∘ delta_ddf
                ddf = compose_ddfs(ddf, delta_ddf)

            moved = warp_image(moving, ddf)
            moved_mask = warp_label(moving_mask, ddf)

            # Warp landmarks
            warped_lm = warp_points(lm_moving, ddf)

        t_model = time.time() - t0

        # ── Evaluate model output ─────────────────────────────────
        model_result = evaluate_single(
            moved_image=moved, fixed_image=fixed,
            moved_mask=moved_mask, fixed_mask=fixed_mask,
            ddf=ddf,
            pred_lm_mri=warped_lm, gt_lm_trus=lm_fixed,
            valid_mask=valid_mask,
        )
        eval_model.add(model_result, case_id)

        case_info = {
            'case_id': case_id,
            'pre_reg_tre': prereg_tre_mean,
            'model_dsc': model_result['dsc'],
            'model_hd95': model_result['hd95'],
            'model_msd': model_result['msd'],
            'model_tre': model_result['tre_mean'],
            'model_neg_jac': model_result['neg_jac_pct'],
            'model_time': t_model,
            'model_tre_per_lm': model_result['tre_per_lm'],
        }

        # ── Instance optimization ─────────────────────────────────
        if io_optimizer:
            t1 = time.time()
            io_kwargs = dict(
                initial_ddf=ddf,
                moving=moving,
                fixed=fixed,
                moving_mask=moving_mask,
                fixed_mask=fixed_mask,
                lm_mri=lm_moving,
                lm_trus=lm_fixed,
                lm_valid=valid_mask,
            )
            # Pass prior DDF to IO if available and lambda_prior > 0
            if args.use_prior and prior_ddf.abs().max() > 0:
                io_kwargs['prior_ddf'] = prior_ddf
            io_result = io_optimizer.optimize(**io_kwargs)
            t_io = time.time() - t1

            ddf_io = io_result['ddf']
            moved_io = io_result['moved_image']
            moved_mask_io = io_result['moved_mask']

            # Warp landmarks with refined DDF
            with torch.no_grad():
                warped_lm_io = warp_points(lm_moving, ddf_io)

            io_eval_result = evaluate_single(
                moved_image=moved_io, fixed_image=fixed,
                moved_mask=moved_mask_io, fixed_mask=fixed_mask,
                ddf=ddf_io,
                pred_lm_mri=warped_lm_io, gt_lm_trus=lm_fixed,
                valid_mask=valid_mask,
            )
            eval_io.add(io_eval_result, case_id)

            case_info['io_dsc'] = io_eval_result['dsc']
            case_info['io_hd95'] = io_eval_result['hd95']
            case_info['io_msd'] = io_eval_result['msd']
            case_info['io_tre'] = io_eval_result['tre_mean']
            case_info['io_neg_jac'] = io_eval_result['neg_jac_pct']
            case_info['io_time'] = t_io
            case_info['io_tre_per_lm'] = io_eval_result['tre_per_lm']
            case_info['io_loss_history'] = io_result['loss_history']

            # Use IO DDF for saving
            ddf_save = ddf_io
            moved_save = moved_io
            moved_mask_save = moved_mask_io
        else:
            ddf_save = ddf
            moved_save = moved
            moved_mask_save = moved_mask

        all_results.append(case_info)

        # ── Print per-case ────────────────────────────────────────
        tre_str = f"pre={prereg_tre_mean:.2f} → model={model_result['tre_mean']:.2f}mm"
        dsc_str = f"DSC={model_result['dsc']:.4f}"
        if io_optimizer:
            tre_str += f" → IO={io_eval_result['tre_mean']:.2f}mm"
            dsc_str += f" → IO={io_eval_result['dsc']:.4f}"
        print(f"  [{idx+1}/{len(val_ds)}] {case_id}: {tre_str}  {dsc_str}")

        # ── Save outputs ──────────────────────────────────────────
        if args.save_outputs and out_dir:
            case_out = out_dir / case_id
            case_out.mkdir(parents=True, exist_ok=True)

            with torch.no_grad():
                save_nifti(moved_save[0, 0].cpu().numpy(), case_out / 'moved.nii.gz')
                save_nifti(moved_mask_save[0, 0].cpu().numpy(), case_out / 'moved_mask.nii.gz')
                np.save(str(case_out / 'ddf.npy'),
                        ddf_save[0].cpu().numpy())  # (3, H, W, D)

    # ── Summary ───────────────────────────────────────────────────
    print(f'\n{"="*70}')
    print('PRE-REGISTRATION:')
    print(f'{"="*70}')
    prereg_summary = eval_prereg.summarize()
    print(f'  Mean TRE: {prereg_summary.get("tre_mean_mean", 0):.2f} '
          f'± {prereg_summary.get("tre_mean_std", 0):.2f} mm')

    print(f'\n{"="*70}')
    print(f'MODEL ({args.arch}, depth={args.depth}):')
    print(f'{"="*70}')
    model_summary = eval_model.print_summary()

    io_summary = None
    if eval_io:
        print(f'\n{"="*70}')
        print(f'MODEL + INSTANCE OPTIMIZATION ({args.io_steps} steps):')
        print(f'{"="*70}')
        io_summary = eval_io.print_summary()

    # ── Comparison table ──────────────────────────────────────────
    print(f'\n{"="*70}')
    print('PER-CASE COMPARISON:')
    print(f'{"="*70}')

    header = f'{"Case":<12} {"Pre-TRE":>8} {"M-TRE":>8} {"M-DSC":>7} {"M-|J|<0":>8}'
    if io_optimizer:
        header += f' {"IO-TRE":>8} {"IO-DSC":>7} {"IO-|J|<0":>8}'
    print(header)
    print('-' * len(header))

    for r in all_results:
        line = (f'{r["case_id"]:<12} '
                f'{r["pre_reg_tre"]:>8.2f} '
                f'{r["model_tre"]:>8.2f} '
                f'{r["model_dsc"]:>7.4f} '
                f'{r["model_neg_jac"]:>7.2f}%')
        if io_optimizer:
            line += (f' {r["io_tre"]:>8.2f} '
                     f'{r["io_dsc"]:>7.4f} '
                     f'{r["io_neg_jac"]:>7.2f}%')
        print(line)

    # ── Per-landmark TRE breakdown ────────────────────────────────
    print(f'\n{"="*70}')
    print('PER-LANDMARK TRE (mm):')
    print(f'{"="*70}')

    lm_header = f'{"Landmark":<10} {"Pre-reg":>8} {"Model":>8}'
    if io_optimizer:
        lm_header += f' {"IO":>8} {"Improve":>8}'
    print(lm_header)
    print('-' * len(lm_header))

    for i, lm_name in enumerate(LANDMARK_TYPES):
        # Average across cases
        pre_vals = [r['model_tre_per_lm'][i] for r in all_results
                    if r['model_tre_per_lm'][i] is not None]
        model_vals = [r['model_tre_per_lm'][i] for r in all_results
                      if r['model_tre_per_lm'][i] is not None]

        pre_mean_key = f'tre_{lm_name}_mean'
        m_mean = model_summary.get(pre_mean_key, float('nan'))

        # Pre-reg per-landmark
        pre_lm_vals = []
        for r in all_results:
            # Pre-reg TRE per landmark from raw distance
            pass

        line = f'{lm_name:<10} {"—":>8} {m_mean:>8.2f}'
        if io_optimizer and io_summary:
            io_mean = io_summary.get(pre_mean_key, float('nan'))
            if not np.isnan(m_mean) and not np.isnan(io_mean):
                improve = m_mean - io_mean
                line += f' {io_mean:>8.2f} {improve:>+7.2f}'
            else:
                line += f' {io_mean:>8.2f} {"—":>8}'
        print(line)

    # ── Save results JSON ─────────────────────────────────────────
    if args.save_outputs and out_dir:
        results_dict = {
            'config': {
                'checkpoint': args.checkpoint,
                'arch': args.arch,
                'depth': args.depth,
                'io_steps': args.io_steps,
                'io_lr': args.io_lr,
            },
            'model_summary': model_summary,
            'io_summary': io_summary,
            'per_case': all_results,
        }
        json_path = out_dir / 'results.json'
        with open(str(json_path), 'w') as f:
            json.dump(results_dict, f, indent=2, default=str)
        print(f'\nResults saved to: {json_path}')

    return model_summary, io_summary


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Module 3 Batch Inference + Instance Optimization')

    # Model
    p.add_argument('--checkpoint', type=str, required=True,
                   help='Path to trained checkpoint (.pth)')
    p.add_argument('--arch', type=str, default='single',
                   choices=['single', 'cascade'])
    p.add_argument('--depth', type=int, default=3)
    p.add_argument('--nci', type=int, default=32,
                   help='num_channel_initial')
    p.add_argument('--in_channels', type=int, default=2,
                   help='Input channels (2=moving+fixed, 4=+masks)')
    p.add_argument('--mind_input', action='store_true',
                   help='Use MIND-SSC descriptors as network input (24ch)')
    p.add_argument('--mask_fusion', type=str, default='concat',
                   choices=['concat', 'enhance'],
                   help='Mask fusion mode: concat (4ch) or enhance (multiplicative 2ch)')
    p.add_argument('--use_tps_prior', action='store_true',
                   help='Use TPS prior from GT landmarks')
    p.add_argument('--use_prior', action='store_true',
                   help='Use prior_ddf.npy files')
    p.add_argument('--tps_smoothing', type=float, default=10.0)

    # Instance optimization
    p.add_argument('--io_steps', type=int, default=0,
                   help='Instance optimization steps (0=disabled)')
    p.add_argument('--io_lr', type=float, default=1e-3)
    p.add_argument('--io_lambda_ncc', type=float, default=1.0)
    p.add_argument('--io_lambda_mind', type=float, default=2.0)
    p.add_argument('--io_lambda_dice', type=float, default=1.0)
    p.add_argument('--io_lambda_smooth', type=float, default=0.03)
    p.add_argument('--io_lambda_jac', type=float, default=0.1)
    p.add_argument('--io_lambda_lm', type=float, default=0.0,
                   help='Landmark loss weight in IO (0=disabled, >0 uses GT landmarks)')
    p.add_argument('--io_lambda_prior', type=float, default=0.0,
                   help='Prior DDF regularization weight in IO')
    p.add_argument('--io_ncc_win', type=int, default=9)

    # Robust landmark loss & IRLS
    p.add_argument('--lm_loss_type', type=str, default='l2',
                   choices=['l2', 'huber', 'geman_mcclure', 'tukey'],
                   help='Robust loss function for landmarks in IO')
    p.add_argument('--lm_robust_c', type=float, default=5.0,
                   help='Scale parameter for robust landmark loss (mm)')
    p.add_argument('--irls_interval', type=int, default=0,
                   help='IRLS reweight every N steps (0=disabled)')
    p.add_argument('--irls_type', type=str, default='geman_mcclure',
                   choices=['geman_mcclure', 'huber', 'tukey'],
                   help='IRLS weight function')
    p.add_argument('--irls_c', type=float, default=5.0,
                   help='IRLS scale parameter (mm)')
    p.add_argument('--cosine_lr', action='store_true',
                   help='Use cosine annealing LR schedule for IO')
    p.add_argument('--io_grad_clip', type=float, default=0.0,
                   help='Gradient clipping for IO (0=disabled)')

    # Output
    p.add_argument('--output_dir', type=str, default=None,
                   help='Directory to save outputs (default: results/module3_infer/)')
    p.add_argument('--save_outputs', action='store_true',
                   help='Save registered images and DDFs')
    p.add_argument('--recursive_iters', type=int, default=1,
                   help='Number of recursive M3 forward passes (1=single pass, 2-3=recursive)')
    p.add_argument('--recursive_scale', type=float, default=1.0,
                   help='Scale factor for residual DDF in recursive passes (0.0-1.0)')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--verbose', action='store_true')

    args = p.parse_args()

    if args.output_dir is None:
        args.output_dir = str(PROJECT_ROOT / 'results' / 'module3_infer')

    return args


if __name__ == '__main__':
    run_inference(parse_args())
