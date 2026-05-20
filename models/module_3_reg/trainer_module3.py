"""
trainer_module3.py
==================
Module 3 配准网络训练脚本。

训练策略：
    optimizer:   AdamW  (lr=1e-4, weight_decay=1e-4)
    scheduler:   CosineAnnealingLR (T_max=epochs, eta_min=1e-6)
    loss:        Module3Loss  (NCC + Landmark + BendingEnergy + Jacobian，权重调度)
    val metric:  DSC + TRE (均以 DSC 最高保存 best checkpoint)
    checkpoint:  每 val_freq epoch 保存，保留 best / 每 10 epoch 保留 last

使用：
    # 完整训练（无先验形变场）
    python models/module_3_reg/trainer_module3.py

    # 使用 RAG 先验形变场
    python models/module_3_reg/trainer_module3.py --use_prior

    # 快速调试（5 epochs）
    python models/module_3_reg/trainer_module3.py --epochs 5 --val_freq 1

    # 断点续训
    python models/module_3_reg/trainer_module3.py --resume checkpoints/module3/last.pth

训练流程：
    1. 加载 moving (MRI) + fixed (TRUS) + masks + landmarks + [prior_ddf]
    2. 若有先验：moving_warped = Warp(moving, prior_ddf)，网络预测残差 Δφ
    3. ddf_final = compose(prior_ddf, Δφ) 或近似 prior + Δφ
    4. 损失 = λ_sim * NCC + λ_lm * LandmarkL2 + λ_reg * BendingEnergy + λ_jac * JacReg
    5. landmark warp：warped_lm = warp_points(lm_moving, ddf_final)
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ──────────────────────────────────────────────────────────────────
# 路径设置
# ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.module_3_reg import (
    build_reg_net, Module3Loss, InverseConsistencyLoss,
    evaluate_single, RegistrationEvaluator,
    URegProModule3Dataset,
    LANDMARK_TYPES, SPACING,
)
from models.module_3_reg.warp import warp_points
from models.module_3_reg.losses import MIND_SSC

N_LM = 4


# ──────────────────────────────────────────────────────────────────
# 工具
# ──────────────────────────────────────────────────────────────────

def batch_to_device(batch: dict, device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def compute_tre(pred_vox: torch.Tensor,
                gt_vox:   torch.Tensor,
                spacing:  tuple = SPACING,
                valid:    torch.Tensor = None) -> torch.Tensor:
    """
    计算 per-landmark TRE (mm)。

    Returns:
        tre_per_lm: (N,) 各 landmark 平均 TRE
    """
    sp = torch.tensor(spacing, dtype=torch.float32, device=pred_vox.device)
    diff_mm  = (pred_vox - gt_vox) * sp       # (B, N, 3) mm
    tre_bxn  = diff_mm.norm(dim=-1)            # (B, N)
    if valid is not None:
        n_valid = valid.float().sum(dim=0).clamp(min=1.0)
        return (tre_bxn * valid.float()).sum(dim=0) / n_valid
    return tre_bxn.mean(dim=0)


# ──────────────────────────────────────────────────────────────────
# 验证
# ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(model, val_loader, device, criterion, use_mask_input=False,
             mind_preprocessor=None, in_channels=2, mask_fusion='concat') -> dict:
    model.eval()
    evaluator  = RegistrationEvaluator()
    loss_list  = []
    tre_per_lm = []

    for batch in val_loader:
        batch = batch_to_device(batch, device)

        moving      = batch['moving']
        fixed       = batch['fixed']
        moving_mask = batch['moving_mask']
        fixed_mask  = batch['fixed_mask']
        lm_moving   = batch['lm_moving']    # (B, N, 3) 体素
        lm_fixed    = batch['lm_fixed']
        valid       = batch['valid_mask']   # (B, N) bool
        prior_ddf   = batch['prior_ddf']    # (B, 3, H, W, D)

        # 前向传播
        fwd_kwargs = dict(prior_ddf=prior_ddf if prior_ddf.abs().max() > 0 else None)
        if use_mask_input:
            fwd_kwargs['moving_mask'] = moving_mask
            if in_channels == 4 or mask_fusion == 'enhance':
                fwd_kwargs['fixed_mask'] = fixed_mask

        if mind_preprocessor is not None:
            mind_moving = mind_preprocessor.compute_descriptor(moving)
            mind_fixed = mind_preprocessor.compute_descriptor(fixed)
            out = model(mind_moving, mind_fixed, raw_moving=moving, **fwd_kwargs)
        else:
            out = model(moving, fixed, **fwd_kwargs)

        ddf_final   = out['ddf']
        moved_image = out['moved_image']

        # 变换 mask 和 landmark
        moved_mask_out = model.warp_label(moving_mask, ddf_final)
        warped_lm      = warp_points(lm_moving, ddf_final)  # (B, N, 3)

        # 损失（验证不需要梯度）
        losses = criterion(
            moved          = moved_image,
            fixed          = fixed,
            ddf            = out['delta_ddf'],
            warped_lm_mri  = warped_lm,
            target_lm_trus = lm_fixed,
            valid_mask     = valid,
            roi_mask       = fixed_mask,
            moved_mask     = moved_mask_out,
            fixed_mask     = fixed_mask,
        )
        loss_list.append(losses['total'].item())

        # 指标（evaluate_single 需要 batch=1）
        result = evaluate_single(
            moved_image  = moved_image,
            fixed_image  = fixed,
            moved_mask   = moved_mask_out,
            fixed_mask   = fixed_mask,
            ddf          = ddf_final,
            pred_lm_mri  = warped_lm,
            gt_lm_trus   = lm_fixed,
            valid_mask   = valid,
        )
        evaluator.add(result, case_id=batch['case_id'][0])

        # per-landmark TRE
        tre = compute_tre(warped_lm, lm_fixed, valid=valid)  # (N,)
        tre_per_lm.append(tre.cpu())

    summary = evaluator.summarize()
    summary['val_loss'] = float(np.mean(loss_list))

    # per-landmark TRE
    tre_arr = torch.stack(tre_per_lm, dim=0)   # (C, N)
    for i, lm_name in enumerate(LANDMARK_TYPES):
        summary[f'tre_{lm_name}'] = float(tre_arr[:, i].mean())

    return summary


# ──────────────────────────────────────────────────────────────────
# 主训练函数
# ──────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'use_prior_ddf: {args.use_prior}')
    print(f'use_tps_prior: {args.use_tps_prior}')
    print(f'mind_input: {args.mind_input}')
    print(f'bidirectional: {args.bidirectional}')
    if args.bidirectional:
        print(f'  lambda_ic: {args.lambda_ic}')
    print(f'Loss weights: sim={args.lambda_sim}, mind={args.lambda_mind}, '
          f'dice={args.lambda_dice}, lm={args.lambda_lm}, reg={args.lambda_reg}')

    # ── 数据 ──────────────────────────────────────────────────────
    train_ds = URegProModule3Dataset('train', augment=True,
                                     use_prior_ddf=args.use_prior,
                                     use_tps_prior=args.use_tps_prior,
                                     tps_smoothing=args.tps_smoothing,
                                     tps_noise_std=args.tps_noise_std,
                                     prior_dropout=args.prior_dropout)
    val_ds   = URegProModule3Dataset('val',   augment=False,
                                     use_prior_ddf=args.use_prior,
                                     use_tps_prior=args.use_tps_prior,
                                     tps_smoothing=args.tps_smoothing)
    print(f'Train: {len(train_ds)} cases | Val: {len(val_ds)} cases')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=2,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, num_workers=2,
                              pin_memory=True)

    # ── 模型 ──────────────────────────────────────────────────────
    # TPS prior implies use_prior
    if args.use_tps_prior:
        args.use_prior = True

    # MIND input: override in_channels to 24 (12 MIND channels × 2 images)
    mind_preprocessor = None
    if args.mind_input:
        args.in_channels = 24
        mind_preprocessor = MIND_SSC(delta=1, sigma=0.8).to(device)
        print(f'MIND input mode: in_channels=24 (12ch MIND × 2)')

    model = build_reg_net(config={
        'arch':                args.arch,
        'in_channels':         args.in_channels,
        'num_channel_initial': args.nci,
        'depth':               args.depth,
        'depth_stage1':        args.depth,
        'depth_stage2':        args.depth,
        'extract_levels':      list(range(args.depth + 1)),
        'use_prior':           args.use_prior,
        'mask_fusion':         getattr(args, 'mask_fusion', 'concat'),
        'prior_ddf_input':     getattr(args, 'prior_ddf_input', False),
    }).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'ResidualRegNet 参数量: {n_params/1e6:.2f}M')
    if getattr(args, 'prior_ddf_input', False):
        print(f'  Prior DDF input: ENABLED (+3 channels → {args.in_channels}+3={args.in_channels+3} effective input channels)')

    # 断点续训 / 预训练加载
    start_epoch = 0
    best_dsc    = 0.0
    best_tre    = float('inf')
    ckpt        = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_dsc    = ckpt.get('best_dsc', 0.0)
        best_tre    = ckpt.get('best_tre', float('inf'))
        print(f'Resumed from epoch {start_epoch}, best DSC={best_dsc:.4f}, best TRE={best_tre:.2f}mm')
    elif args.pretrained:
        # Load only model weights, fresh optimizer (for fine-tuning)
        pt_ckpt = torch.load(args.pretrained, map_location=device, weights_only=False)
        state = pt_ckpt.get('model', pt_ckpt.get('model_state_dict', pt_ckpt))
        model.load_state_dict(state, strict=False)
        print(f'Loaded pretrained weights from {args.pretrained} (fresh optimizer)')

    # ── 优化器 & 调度器 ────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.wd
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    if ckpt is not None and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])

    # ── 损失函数 ──────────────────────────────────────────────────
    criterion = Module3Loss(
        lambda_sim  = args.lambda_sim,
        lambda_mind = args.lambda_mind,
        lambda_dice = args.lambda_dice,
        lambda_lm   = args.lambda_lm,
        lambda_reg  = args.lambda_reg,
        lambda_jac  = 0.0,   # 后半段由 update_weights 开启
        lambda_lm_min = args.lambda_lm_min,
        lambda_contour = getattr(args, 'lambda_contour', 0.0),
        spacing     = SPACING,
        ncc_win     = args.ncc_win,
        multiscale  = args.multiscale,
    ).to(device)

    # ── 逆一致性损失（双向训练时使用）────────────────────────────
    ic_loss_fn = InverseConsistencyLoss().to(device) if args.bidirectional else None

    # ── 输出目录 & 日志 ───────────────────────────────────────────
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    log_path = save_dir / 'train_log.csv'
    if not log_path.exists() or start_epoch == 0:
        lm_cols = ','.join(f'tre_{nm}' for nm in LANDMARK_TYPES)
        with open(log_path, 'w') as f:
            f.write('epoch,train_loss,val_loss,ncc,mind,dice,landmark,smooth,jacobian,'
                    'dsc,hd95,msd,neg_jac_pct,tre_mean,' + lm_cols + '\n')

    # ── 训练循环 ──────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        model.train()
        criterion.update_weights(epoch, args.epochs)

        epoch_losses = {'total': [], 'ncc': [], 'mind': [], 'dice': [],
                        'landmark': [], 'smooth': [], 'ic': []}
        t0 = time.time()

        for batch in train_loader:
            batch = batch_to_device(batch, device)

            moving      = batch['moving']
            fixed       = batch['fixed']
            moving_mask = batch['moving_mask']
            fixed_mask  = batch['fixed_mask']
            lm_moving   = batch['lm_moving']
            lm_fixed    = batch['lm_fixed']
            valid       = batch['valid_mask']
            prior_ddf   = batch['prior_ddf']

            # 前向传播参数
            fwd_kwargs = dict(prior_ddf=prior_ddf if prior_ddf.abs().max() > 0 else None)
            mask_fusion = getattr(args, 'mask_fusion', 'concat')
            use_mask_input = (args.in_channels in (3, 4) and not args.mind_input) or mask_fusion == 'enhance'
            if use_mask_input:
                fwd_kwargs['moving_mask'] = moving_mask
                if args.in_channels == 4 or mask_fusion == 'enhance':
                    fwd_kwargs['fixed_mask'] = fixed_mask

            # MIND input preprocessing
            if mind_preprocessor is not None:
                with torch.no_grad():
                    mind_moving = mind_preprocessor.compute_descriptor(moving)
                    mind_fixed = mind_preprocessor.compute_descriptor(fixed)
                out = model(mind_moving, mind_fixed, raw_moving=moving, **fwd_kwargs)
            else:
                out = model(moving, fixed, **fwd_kwargs)

            ddf_final   = out['ddf']
            moved_image = out['moved_image']

            # Warp mask（for Dice loss）和 landmark
            moved_mask_warped = model.warp_label(moving_mask, ddf_final)
            warped_lm = warp_points(lm_moving, ddf_final)  # (B, N, 3)

            # 前向损失（对 delta_ddf 做正则化，避免惩罚 prior）
            losses_fwd = criterion(
                moved          = moved_image,
                fixed          = fixed,
                ddf            = out['delta_ddf'],
                warped_lm_mri  = warped_lm,
                target_lm_trus = lm_fixed,
                valid_mask     = valid,
                roi_mask       = fixed_mask,
                moved_mask     = moved_mask_warped,
                fixed_mask     = fixed_mask,
            )

            # ── 双向训练：反方向 TRUS→MRI ──────────────────────────
            if args.bidirectional:
                # 反方向：swap moving/fixed, 无 prior (RAG only for fwd)
                bwd_kwargs = dict(prior_ddf=None)
                if use_mask_input:
                    bwd_kwargs['moving_mask'] = fixed_mask
                    if args.in_channels == 4 or mask_fusion == 'enhance':
                        bwd_kwargs['fixed_mask'] = moving_mask

                if mind_preprocessor is not None:
                    out_bwd = model(mind_fixed, mind_moving, raw_moving=fixed, **bwd_kwargs)
                else:
                    out_bwd = model(fixed, moving, **bwd_kwargs)

                ddf_bwd = out_bwd['ddf']
                moved_bwd = out_bwd['moved_image']

                # Warp mask and landmarks (反方向)
                moved_mask_bwd = model.warp_label(fixed_mask, ddf_bwd)
                warped_lm_bwd = warp_points(lm_fixed, ddf_bwd)  # TRUS lm → MRI space

                losses_bwd = criterion(
                    moved          = moved_bwd,
                    fixed          = moving,
                    ddf            = out_bwd['delta_ddf'],
                    warped_lm_mri  = warped_lm_bwd,
                    target_lm_trus = lm_moving,
                    valid_mask     = valid,
                    roi_mask       = moving_mask,
                    moved_mask     = moved_mask_bwd,
                    fixed_mask     = moving_mask,
                )

                # 逆一致性损失
                l_ic = ic_loss_fn(ddf_final, ddf_bwd)

                # 总损失 = (fwd + bwd) / 2 + λ_ic * IC
                total_loss = (losses_fwd['total'] + losses_bwd['total']) / 2 \
                           + args.lambda_ic * l_ic
                epoch_losses['ic'].append(l_ic.item())
            else:
                total_loss = losses_fwd['total']
                epoch_losses['ic'].append(0.0)

            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_losses['total'].append(total_loss.item())
            epoch_losses['ncc'].append(losses_fwd['ncc'].item())
            epoch_losses['mind'].append(losses_fwd['mind'].item())
            epoch_losses['dice'].append(losses_fwd['dice'].item())
            epoch_losses['landmark'].append(losses_fwd['landmark'].item())
            epoch_losses['smooth'].append(losses_fwd['smooth'].item())

        scheduler.step()
        train_loss = float(np.mean(epoch_losses['total']))
        elapsed    = time.time() - t0

        # ── 权重日志 ──────────────────────────────────────────────
        if (epoch + 1) % args.val_freq == 0:
            val_metrics = validate(model, val_loader, device, criterion,
                                   use_mask_input=use_mask_input,
                                   mind_preprocessor=mind_preprocessor,
                                   in_channels=args.in_channels,
                                   mask_fusion=mask_fusion)

            dsc  = val_metrics.get('dsc_mean',        float('nan'))
            hd95 = val_metrics.get('hd95_mean',       float('nan'))
            msd  = val_metrics.get('msd_mean',        float('nan'))
            jac  = val_metrics.get('neg_jac_pct_mean', float('nan'))
            tre  = val_metrics.get('tre_mean_mean',   float('nan'))
            vloss= val_metrics.get('val_loss',         float('nan'))

            ic_info = f' IC={float(np.mean(epoch_losses["ic"])):.4f}' if args.bidirectional else ''
            print(f'[Ep {epoch+1:4d}/{args.epochs}] '
                  f'loss={train_loss:.4f} | val={vloss:.4f} | '
                  f'DSC={dsc:.4f} HD95={hd95:.2f} MSD={msd:.2f} '
                  f'TRE={tre:.2f}mm |J|={jac:.3f}%{ic_info} | {elapsed:.0f}s')

            # per-landmark TRE
            for nm in LANDMARK_TYPES:
                t = val_metrics.get(f'tre_{nm}', float('nan'))
                print(f'      {nm:8s}: {t:.2f}mm')

            # Best checkpoint (DSC 最优)
            if dsc > best_dsc:
                best_dsc = dsc
                torch.save({
                    'epoch':     epoch,
                    'model':     model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_dsc':  best_dsc,
                    'val_metrics': val_metrics,
                }, save_dir / 'best.pth')
                print(f'      >>> best DSC (DSC={best_dsc:.4f})')

            # Best checkpoint (TRE 最优)
            if not math.isnan(tre) and tre < best_tre:
                best_tre = tre
                torch.save({
                    'epoch':     epoch,
                    'model':     model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_dsc':  best_dsc,
                    'best_tre':  best_tre,
                    'val_metrics': val_metrics,
                }, save_dir / 'best_tre.pth')
                print(f'      >>> best TRE (TRE={best_tre:.2f}mm)')

            # CSV
            lm_vals = ','.join(
                f'{val_metrics.get(f"tre_{nm}", float("nan")):.4f}'
                for nm in LANDMARK_TYPES
            )
            ncc_v = float(np.mean(epoch_losses['ncc']))
            mind_v = float(np.mean(epoch_losses['mind']))
            lm_v  = float(np.mean(epoch_losses['landmark']))
            sm_v  = float(np.mean(epoch_losses['smooth']))
            dc_v  = float(np.mean(epoch_losses['dice']))
            with open(log_path, 'a') as f:
                f.write(f'{epoch+1},{train_loss:.4f},{vloss:.4f},'
                        f'{ncc_v:.4f},{mind_v:.6f},{dc_v:.4f},{lm_v:.4f},{sm_v:.4f},0.0,'
                        f'{dsc:.4f},{hd95:.4f},{msd:.4f},{jac:.4f},{tre:.4f},'
                        + lm_vals + '\n')
        else:
            print(f'[Ep {epoch+1:4d}/{args.epochs}] '
                  f'loss={train_loss:.4f} | {elapsed:.0f}s')

        # Last checkpoint（每 10 epoch）
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch':     epoch,
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_dsc':  best_dsc,
                'best_tre':  best_tre,
            }, save_dir / 'last.pth')

    print(f'\n训练完成。Best val DSC: {best_dsc:.4f}, Best val TRE: {best_tre:.2f}mm')
    print(f'Checkpoints: {save_dir}')


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Train Module 3 ResidualRegNet')
    # 训练控制
    p.add_argument('--epochs',     type=int,   default=200)
    p.add_argument('--batch_size', type=int,   default=2)
    p.add_argument('--lr',         type=float, default=1e-4)
    p.add_argument('--wd',         type=float, default=1e-4)
    p.add_argument('--val_freq',   type=int,   default=10)
    p.add_argument('--resume',     type=str,   default=None)
    p.add_argument('--pretrained', type=str,   default=None,
                   help='Load pretrained weights (fresh optimizer, for fine-tuning)')
    # 模型结构
    p.add_argument('--nci',        type=int,   default=32,
                   help='num_channel_initial')
    p.add_argument('--in_channels', type=int,  default=2,
                   help='Input channels (2=moving+fixed, 4=+masks)')
    p.add_argument('--depth',      type=int,   default=3)
    p.add_argument('--arch',       type=str,   default='single',
                   choices=['single', 'cascade'],
                   help='Network architecture: single (default) or cascade')
    p.add_argument('--use_prior',  action='store_true',
                   help='使用 prior_ddf.npy（来自 generate_prior_ddfs.py）')
    p.add_argument('--use_tps_prior', action='store_true',
                   help='Use TPS prior from GT landmarks (trains M3 to handle landmark-based priors)')
    p.add_argument('--tps_smoothing', type=float, default=10.0,
                   help='TPS smoothing parameter')
    p.add_argument('--tps_noise_std', type=float, default=5.0,
                   help='Noise std (voxels) added to landmarks during TPS prior training')
    p.add_argument('--prior_dropout', type=float, default=0.0,
                   help='Probability of zeroing prior DDF during training (0.0-1.0)')
    p.add_argument('--mind_input', action='store_true',
                   help='Use MIND-SSC descriptors as network input (24ch, mono-modal)')
    p.add_argument('--mask_fusion', type=str, default='concat',
                   choices=['concat', 'enhance'],
                   help='Mask fusion mode: concat (4ch stack) or enhance (multiplicative 2ch)')
    p.add_argument('--prior_ddf_input', action='store_true',
                   help='Concatenate prior DDF (3ch) as explicit network input channels')
    # 双向训练
    p.add_argument('--bidirectional', action='store_true',
                   help='Enable bidirectional training (forward + backward + inverse consistency)')
    p.add_argument('--lambda_ic', type=float, default=1.0,
                   help='Inverse consistency loss weight for bidirectional training')
    # 损失权重
    p.add_argument('--lambda_sim',  type=float, default=1.0)
    p.add_argument('--lambda_mind', type=float, default=0.0,
                   help='MIND-SSC loss weight (0=off, >0 enables cross-modal loss)')
    p.add_argument('--lambda_dice', type=float, default=1.0)
    p.add_argument('--lambda_lm',   type=float, default=2.0)
    p.add_argument('--lambda_lm_min', type=float, default=0.5,
                   help='Minimum landmark loss weight after decay (default: 0.5)')
    p.add_argument('--lambda_reg',  type=float, default=0.01)
    p.add_argument('--lambda_contour', type=float, default=0.0,
                   help='Contour awareness loss weight (0=off, >0 enables boundary alignment)')
    p.add_argument('--ncc_win',     type=int,   default=9)
    p.add_argument('--multiscale',  action='store_true', default=False,
                   help='Enable multi-scale NCC+MIND loss (1/4, 1/2, full resolution)')
    # 路径
    p.add_argument('--save_dir',   type=str,
                   default=str(PROJECT_ROOT / 'checkpoints' / 'module3'))
    return p.parse_args()


if __name__ == '__main__':
    train(parse_args())
