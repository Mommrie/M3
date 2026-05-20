"""
trainer_module2.py
==================
Module 2 LandmarkPredictor 训练脚本。

训练策略：
    optimizer:   AdamW  (lr=1e-4, weight_decay=1e-4)
    scheduler:   CosineAnnealingLR (T_max=epochs, eta_min=1e-6)
    loss:        Module2Loss  (LandmarkL2 + HeatmapFocal，权重随 epoch 衰减)
    atlas:       训练时从 train split 随机选择另一病例
    val metric:  per-landmark TRE (mm)
    checkpoint:  每 val_freq epoch 保存，保留 best_val_TRE 模型

使用：
    # 完整训练
    conda run -n mic python models/module_2_feature/trainer_module2.py

    # 快速调试（5 epochs）
    conda run -n mic python models/module_2_feature/trainer_module2.py --epochs 5 --val_freq 1

    # 断点续训
    conda run -n mic python models/module_2_feature/trainer_module2.py --resume checkpoints/module2/last.pth
"""

import argparse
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

from models.module_2_feature import (
    build_landmark_predictor, Module2Loss,
    URegProModule2Dataset, LANDMARK_TYPES,
)

SPACING = (0.75, 0.75, 1.25)   # μ-RegPro H, W, D mm/vx
N_LM    = 4


# ──────────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────────

def compute_tre(pred_vox: torch.Tensor,
                gt_vox:   torch.Tensor,
                spacing:  tuple = SPACING,
                valid:    torch.Tensor = None) -> torch.Tensor:
    """
    计算 TRE（mm），逐 landmark 返回。

    Args:
        pred_vox: (B, N, 3) 预测体素坐标
        gt_vox:   (B, N, 3) GT 体素坐标
        spacing:  (H_mm, W_mm, D_mm)
        valid:    (B, N) bool，None = 全部有效

    Returns:
        tre_per_lm: (N,) 各 landmark 平均 TRE（mm）
    """
    sp = torch.tensor(spacing, dtype=torch.float32, device=pred_vox.device)
    diff_mm  = (pred_vox - gt_vox) * sp          # (B, N, 3) mm
    tre_bxn  = diff_mm.norm(dim=-1)              # (B, N)

    if valid is not None:
        n_valid   = valid.float().sum(dim=0).clamp(min=1.0)  # (N,)
        tre_per_lm = (tre_bxn * valid.float()).sum(dim=0) / n_valid
    else:
        tre_per_lm = tre_bxn.mean(dim=0)         # (N,)

    return tre_per_lm                             # (N,)


def batch_to_device(batch: dict, device) -> dict:
    """将 batch 中所有 Tensor 移到 device"""
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def mixup_batch(batch: dict, alpha: float = 1.0) -> dict:
    """Feature-level mixup: mix images and landmarks with random lambda.

    Args:
        batch: dict with keys ['new_mri', 'new_trus', 'atlas_mri', 'atlas_lm_mri',
                                'gt_lm_mri', 'gt_lm_trus', 'valid_mask', ...]
        alpha: Beta distribution parameter (alpha=1.0 → uniform [0,1])

    Returns:
        Mixed batch with same structure
    """
    if alpha <= 0:
        return batch

    B = batch['new_mri'].size(0)
    if B < 2:
        return batch

    # Sample lambda from Beta(alpha, alpha)
    lam = np.random.beta(alpha, alpha)

    # Random permutation
    indices = torch.randperm(B, device=batch['new_mri'].device)

    # Mix images
    mixed_batch = {}
    for key in ['new_mri', 'new_trus', 'atlas_mri']:
        if key in batch:
            mixed_batch[key] = lam * batch[key] + (1 - lam) * batch[key][indices]

    # Mix landmarks (weighted average in voxel space)
    for key in ['atlas_lm_mri', 'gt_lm_mri', 'gt_lm_trus']:
        if key in batch:
            mixed_batch[key] = lam * batch[key] + (1 - lam) * batch[key][indices]

    # Valid mask: intersection (only valid if both samples have valid landmark)
    if 'valid_mask' in batch:
        mixed_batch['valid_mask'] = batch['valid_mask'] & batch['valid_mask'][indices]

    # Copy non-mixable fields
    for key in batch:
        if key not in mixed_batch:
            mixed_batch[key] = batch[key]

    return mixed_batch


# ──────────────────────────────────────────────────────────────────
# 验证函数
# ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(model, val_loader, device, criterion) -> dict:
    model.eval()
    tre_list_mri  = []
    tre_list_trus = []
    loss_list     = []

    for batch in val_loader:
        batch = batch_to_device(batch, device)

        out = model(
            batch['new_mri'], batch['new_trus'], batch['atlas_mri'],
            batch['atlas_lm_mri'],
            batch.get('atlas_mask'),  batch.get('patient_mask'),
            dino_mri=batch.get('dino_mri'),
            dino_trus=batch.get('dino_trus'),
            dino_atlas_mri=batch.get('dino_atlas_mri'),
        )
        losses = criterion(out,
                           batch['gt_lm_mri'], batch['gt_lm_trus'],
                           batch['valid_mask'],
                           gt_mask_mri=batch.get('moving_mask'),
                           gt_mask_trus=batch.get('fixed_mask'))
        loss_list.append(losses['total'].item())

        tre_mri  = compute_tre(out['lm_mri'],  batch['gt_lm_mri'],
                               valid=batch['valid_mask'])
        tre_trus = compute_tre(out['lm_trus'], batch['gt_lm_trus'],
                               valid=batch['valid_mask'])
        tre_list_mri.append(tre_mri.cpu())
        tre_list_trus.append(tre_trus.cpu())

    # (N_cases, N_lm) → mean per landmark
    tre_mri_arr  = torch.stack(tre_list_mri,  dim=0)  # (C, N)
    tre_trus_arr = torch.stack(tre_list_trus, dim=0)

    return {
        'loss':      float(np.mean(loss_list)),
        'tre_mri':   tre_mri_arr.mean(dim=0).tolist(),   # per landmark
        'tre_trus':  tre_trus_arr.mean(dim=0).tolist(),
        'mean_tre_mri':  float(tre_mri_arr.mean()),
        'mean_tre_trus': float(tre_trus_arr.mean()),
    }


# ──────────────────────────────────────────────────────────────────
# 主训练函数
# ──────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ── 数据 ──────────────────────────────────────────────────────
    # 决定 train/val 的 atlas 策略
    train_strategy = args.atlas_strategy
    if args.atlas_strategy == 'similar':
        # similar 是确定性的，训练时用 similar_topk 更好
        train_strategy = 'similar_topk'
    val_strategy = 'similar' if args.atlas_strategy in ('similar', 'similar_topk') else args.atlas_strategy

    train_ds = URegProModule2Dataset(
        args.train_split, augment=True, aug_level=args.aug_level,
        atlas_strategy=train_strategy,
        atlas_top_k=args.atlas_top_k,
        similarity_map_path=args.similarity_map,
        rag_atlas_map_path=args.rag_atlas_map,
        dino_feature_dir=args.dino_feature_dir,
    )
    val_ds = URegProModule2Dataset(
        args.val_split, augment=False,
        atlas_strategy=val_strategy,
        atlas_top_k=args.atlas_top_k,
        similarity_map_path=args.similarity_map,
        rag_atlas_map_path=args.rag_atlas_map,
        dino_feature_dir=args.dino_feature_dir,
    )
    print(f'Train: {len(train_ds)} cases (atlas={train_strategy}), '
          f'Val: {len(val_ds)} cases (atlas={val_strategy})')
    if args.lambda_trus < 1.0:
        print(f'TRUS loss weight: {args.lambda_trus} ({"MRI-only" if args.lambda_trus == 0 else "MRI-focused"})')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, num_workers=2,
                              pin_memory=True)

    # ── 模型 ──────────────────────────────────────────────────────
    config = {
        'n_landmarks':       N_LM,
        'backbone':          args.backbone,
        'feat_dim':          args.feat_dim,
        'icl_n_layers':      args.icl_layers,
        'icl_n_heads':       4,
        'use_rigid_align':   True,
        'heatmap_temp':      0.1,
        'use_prompt_adapter': args.use_prompt_adapter,
        'trus_init':          args.trus_init,
        'use_mind':           args.use_mind,
        'use_mind_xcorr':     args.use_mind_xcorr,
        'dropout':            args.dropout,
        'atlas_residual':     args.atlas_residual,
        'use_cmca':           args.use_cmca,
        'use_modality_proj':  args.use_modality_proj,
        'residual_pred':      args.residual_pred,
        'use_corr_volume':    args.use_corr_volume,
        'use_mask_head':      args.use_mask_head,
        'use_dinov2':         args.use_dinov2,
        'use_dinov2_concat':  args.use_dinov2_concat,
        'use_cross_landmark': args.use_cross_landmark,
    }
    model = build_landmark_predictor(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model params: {n_params/1e6:.2f}M')
    if args.use_mind:
        print(f'  MIND-SSC pre-processing: ENABLED (13ch backbone input)')
    if args.use_mind_xcorr:
        print(f'  MIND-SSC dual-pathway xcorr: ENABLED (TRUS branch)')
    if args.use_prompt_adapter:
        adapter_params = sum(p.numel() for p in model.prompt_adapter.parameters())
        print(f'  Prompt adapter: {adapter_params/1e3:.1f}K params')
    if args.trus_init == 'mri':
        print(f'  TRUS init: MRI coordinate transfer (no TRUS cross-correlation)')
    if args.use_cmca:
        print(f'  Cross-Modal Channel Attention (CMCA): ENABLED')
    if args.use_modality_proj:
        print(f'  Modality Projection: ENABLED')
    if args.residual_pred:
        print(f'  Residual Prediction: ENABLED (offset from atlas)')
        offset_params = sum(p.numel() for p in model.offset_mlp.parameters())
        print(f'    Offset MLP: {offset_params/1e3:.1f}K params')
    if args.use_corr_volume:
        corr_params = sum(p.numel() for n, p in model.named_parameters()
                          if 'xcorr' in n)
        print(f'  Correlation Volume Matcher: ENABLED ({corr_params/1e3:.1f}K params)')
    if args.use_mask_head:
        mask_params = sum(p.numel() for n, p in model.named_parameters()
                          if 'mask_decoder' in n)
        print(f'  Mask Head (M2-11): ENABLED ({mask_params/1e3:.1f}K params, λ={args.lambda_mask})')
    if args.use_dinov2:
        print(f'  DINOv2 backbone: ENABLED (precomputed features from {args.dino_feature_dir})')
    if args.use_dinov2_concat:
        print(f'  DINOv2 concat mode: ENABLED (Conv3d + DINOv2 fusion, features from {args.dino_feature_dir})')
    if args.use_cross_landmark:
        cross_lm_params = sum(p.numel() for n, p in model.named_parameters() if 'cross_lm' in n)
        print(f'  Cross-Landmark Attention: ENABLED ({cross_lm_params/1e3:.1f}K params)')
    print(f'Scheduler: {args.scheduler}' +
          (f', warmup={args.warmup_epochs}ep' if args.warmup_epochs > 0 else ''))

    # 加载预训练 backbone（自监督权重）
    if args.pretrained_backbone:
        ckpt_ssl = torch.load(args.pretrained_backbone, map_location=device)
        bb_state = ckpt_ssl['backbone']
        # 处理输入通道不匹配（SSL 1ch → MIND 13ch）
        key0 = 'stage0.block.0.weight'
        if key0 in bb_state and bb_state[key0].shape[1] != model.backbone.stage0.block[0].weight.shape[1]:
            ssl_w = bb_state[key0]  # (out, 1, k, k, k)
            tgt_in = model.backbone.stage0.block[0].weight.shape[1]  # 13
            new_w = torch.zeros_like(model.backbone.stage0.block[0].weight)
            new_w[:, :ssl_w.shape[1]] = ssl_w  # 拷贝前 1 通道
            nn.init.kaiming_normal_(new_w[:, ssl_w.shape[1]:],
                                    mode='fan_out', nonlinearity='leaky_relu')
            bb_state[key0] = new_w
            print(f'  Adapted stage0 input conv: {ssl_w.shape[1]}ch → {tgt_in}ch')
        missing, unexpected = model.backbone.load_state_dict(bb_state, strict=False)
        print(f'  Pretrained backbone loaded from: {args.pretrained_backbone}')
        if missing:
            print(f'    Missing keys: {missing}')
        if unexpected:
            print(f'    Unexpected keys: {unexpected}')

    # 断点续训
    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        sd = ckpt['model']
        # Handle FFN key mapping differences between model versions
        model_keys = set(model.state_dict().keys())
        remapped = {}
        for k, v in sd.items():
            new_k = k
            if '.ffn.2.' in k and k not in model_keys:
                new_k = k.replace('.ffn.2.', '.ffn.3.')
            elif '.ffn.3.' in k and k not in model_keys:
                new_k = k.replace('.ffn.3.', '.ffn.2.')
            remapped[new_k] = v
        model.load_state_dict(remapped)
        start_epoch = ckpt.get('epoch', 0) + 1
        print(f'Resumed from epoch {start_epoch}')

    # ── 优化器 & 调度器 ────────────────────────────────────────────
    # Differential LR: lower for pretrained backbone, normal for heads
    if args.pretrained_backbone and args.backbone_lr_scale < 1.0:
        backbone_params = list(model.backbone.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        other_params = [p for p in model.parameters() if id(p) not in backbone_ids]
        param_groups = [
            {'params': backbone_params, 'lr': args.lr * args.backbone_lr_scale},
            {'params': other_params, 'lr': args.lr},
        ]
        print(f'  Differential LR: backbone={args.lr * args.backbone_lr_scale:.2e}, heads={args.lr:.2e}')
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.wd)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.wd
        )

    if args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
    elif args.scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=15,
            min_lr=1e-6
        )
    else:
        raise ValueError(f"Unknown scheduler: {args.scheduler}")

    if args.resume and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
        if 'scheduler' in ckpt:
            try:
                scheduler.load_state_dict(ckpt['scheduler'])
            except (ValueError, KeyError):
                print('  Warning: scheduler state incompatible, using fresh scheduler')

    # ── Loss ──────────────────────────────────────────────────────
    lm_weights = None
    if args.landmark_weights:
        lm_weights = [float(x) for x in args.landmark_weights.split(',')]
        assert len(lm_weights) == 4, f'Need 4 landmark weights, got {len(lm_weights)}'
        print(f'Landmark weights: apex={lm_weights[0]}, base={lm_weights[1]}, '
              f'lesion={lm_weights[2]}, urethra={lm_weights[3]}')
    criterion = Module2Loss(
        lambda_coord=1.0, lambda_hm=0.5,
        lambda_trus=args.lambda_trus, spacing=SPACING,
        coord_loss_type=args.coord_loss,
        lambda_offset_reg=args.lambda_offset_reg,
        lambda_raw_aux=args.lambda_raw_aux,
        lambda_mask=args.lambda_mask,
        lambda_anat=args.lambda_anat,
        landmark_weights=lm_weights,
    ).to(device)
    print(f'Augmentation: {args.aug_level}, Coord loss: {args.coord_loss}')
    if args.mixup_alpha > 0:
        print(f'  Mixup: alpha={args.mixup_alpha}')
    if args.lambda_offset_reg > 0:
        print(f'  Offset regularization: λ={args.lambda_offset_reg}')
    if args.lambda_raw_aux > 0:
        print(f'  Raw auxiliary loss: λ={args.lambda_raw_aux}')
    if args.lambda_anat > 0:
        print(f'  Anatomical constraint: λ={args.lambda_anat}')

    # ── 目录 ──────────────────────────────────────────────────────
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── 日志 ──────────────────────────────────────────────────────
    log_path = save_dir / 'train_log.csv'
    if not log_path.exists() or start_epoch == 0:
        with open(log_path, 'w') as f:
            f.write('epoch,train_loss,val_loss,mean_tre_mri,mean_tre_trus,'
                    + ','.join([f'tre_mri_{t}' for t in LANDMARK_TYPES])
                    + ','
                    + ','.join([f'tre_trus_{t}' for t in LANDMARK_TYPES])
                    + '\n')

    best_tre = float('inf')

    # ── 训练循环 ──────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        model.train()
        criterion.update_weights(epoch, args.epochs)

        # Warmup: 前 warmup_epochs 使用线性 LR 爬升
        if epoch < args.warmup_epochs:
            warmup_factor = (epoch + 1) / args.warmup_epochs
            for pg in optimizer.param_groups:
                pg['lr'] = args.lr * warmup_factor

        epoch_losses = []
        t0 = time.time()

        for batch in train_loader:
            batch = batch_to_device(batch, device)

            # Apply mixup if enabled
            if args.mixup_alpha > 0:
                batch = mixup_batch(batch, alpha=args.mixup_alpha)

            out = model(
                batch['new_mri'], batch['new_trus'], batch['atlas_mri'],
                batch['atlas_lm_mri'],
                batch.get('atlas_mask'), batch.get('patient_mask'),
                dino_mri=batch.get('dino_mri'),
                dino_trus=batch.get('dino_trus'),
                dino_atlas_mri=batch.get('dino_atlas_mri'),
            )
            losses = criterion(out,
                               batch['gt_lm_mri'], batch['gt_lm_trus'],
                               batch['valid_mask'],
                               gt_mask_mri=batch.get('moving_mask'),
                               gt_mask_trus=batch.get('fixed_mask'))

            optimizer.zero_grad()
            losses['total'].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_losses.append(losses['total'].item())

        # Scheduler step（cosine 每 epoch，plateau 在 val 后）
        if args.scheduler == 'cosine' and epoch >= args.warmup_epochs:
            scheduler.step()
        train_loss = float(np.mean(epoch_losses))
        elapsed    = time.time() - t0

        # ── 验证 ─────────────────────────────────────────────────
        if (epoch + 1) % args.val_freq == 0:
            val_metrics = validate(model, val_loader, device, criterion)
            mean_tre = (val_metrics['mean_tre_mri'] +
                        val_metrics['mean_tre_trus']) / 2

            # 打印
            print(f'[Ep {epoch+1:4d}/{args.epochs}] '
                  f'loss={train_loss:.4f} | '
                  f'val_loss={val_metrics["loss"]:.4f} | '
                  f'TRE_mri={val_metrics["mean_tre_mri"]:.2f}mm '
                  f'TRE_trus={val_metrics["mean_tre_trus"]:.2f}mm | '
                  f'{elapsed:.0f}s')

            # 详细 per-landmark TRE
            for lm_name, tre_m, tre_t in zip(
                LANDMARK_TYPES,
                val_metrics['tre_mri'],
                val_metrics['tre_trus'],
            ):
                print(f'      {lm_name:8s}: MRI={tre_m:.2f}mm  TRUS={tre_t:.2f}mm')

            # 保存 best 模型
            if mean_tre < best_tre:
                best_tre = mean_tre
                torch.save({
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'val_metrics': val_metrics,
                    'config': config,
                }, save_dir / 'best.pth')
                print(f'      >>> 保存 best 模型 (TRE={mean_tre:.2f}mm)')

            # Plateau scheduler step（在 val 后根据 val_loss 调整 LR）
            if args.scheduler == 'plateau' and epoch >= args.warmup_epochs:
                old_lr = optimizer.param_groups[0]['lr']
                scheduler.step(val_metrics['loss'])
                new_lr = optimizer.param_groups[0]['lr']
                if new_lr < old_lr:
                    print(f'      LR reduced: {old_lr:.2e} -> {new_lr:.2e}')

            # CSV 日志
            with open(log_path, 'a') as f:
                f.write(
                    f'{epoch+1},{train_loss:.4f},'
                    f'{val_metrics["loss"]:.4f},'
                    f'{val_metrics["mean_tre_mri"]:.4f},'
                    f'{val_metrics["mean_tre_trus"]:.4f},'
                    + ','.join(f'{x:.4f}' for x in val_metrics['tre_mri'])
                    + ','
                    + ','.join(f'{x:.4f}' for x in val_metrics['tre_trus'])
                    + '\n'
                )
        else:
            print(f'[Ep {epoch+1:4d}/{args.epochs}] '
                  f'loss={train_loss:.4f} | {elapsed:.0f}s')

        # 每 10 epoch 保存 last checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'config': config,
            }, save_dir / 'last.pth')

    print(f'\n训练完成。Best val TRE: {best_tre:.2f}mm')
    print(f'Checkpoints saved to: {save_dir}')


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='Train Module 2 LandmarkPredictor')
    p.add_argument('--epochs',     type=int,   default=200)
    p.add_argument('--batch_size', type=int,   default=4)
    p.add_argument('--lr',         type=float, default=1e-4)
    p.add_argument('--wd',         type=float, default=1e-4)
    p.add_argument('--val_freq',   type=int,   default=10,
                   help='验证间隔（epochs）')
    p.add_argument('--backbone',   type=str,   default='conv3d',
                   choices=['conv3d', 'conv3d_large', 'dinov2'])
    p.add_argument('--feat_dim',   type=int,   default=64)
    p.add_argument('--icl_layers', type=int,   default=2)
    p.add_argument('--save_dir',   type=str,
                   default=str(PROJECT_ROOT / 'checkpoints' / 'module2'))
    p.add_argument('--resume',     type=str,   default=None,
                   help='从 checkpoint 路径断点续训')
    # Atlas 选择策略
    p.add_argument('--atlas_strategy', type=str, default='random',
                   choices=['random', 'similar', 'similar_topk', 'rag'],
                   help='Atlas 选择策略 (default: random)')
    p.add_argument('--atlas_top_k', type=int, default=5,
                   help='similar_topk 时从 top-K 中采样 (default: 5)')
    p.add_argument('--similarity_map', type=str, default=None,
                   help='预计算相似度映射 JSON (similar/similar_topk 用)')
    p.add_argument('--rag_atlas_map', type=str, default=None,
                   help='预计算 RAG atlas 映射 JSON (rag 用)')
    p.add_argument('--lambda_trus', type=float, default=1.0,
                   help='TRUS 分支损失权重 (0=MRI-only, default: 1.0)')
    # P2 改进选项
    p.add_argument('--use_prompt_adapter', action='store_true',
                   help='启用跨模态提示适配器（P2 Option A）')
    p.add_argument('--scheduler', type=str, default='cosine',
                   choices=['cosine', 'plateau'],
                   help='LR 调度器 (default: cosine)')
    p.add_argument('--warmup_epochs', type=int, default=0,
                   help='线性 LR warmup epochs (default: 0)')
    p.add_argument('--trus_init', type=str, default='xcorr',
                   choices=['xcorr', 'mri'],
                   help='TRUS 初始化策略: xcorr=互相关, mri=MRI坐标转移 (default: xcorr)')
    # MIND-SSC 特征
    p.add_argument('--use_mind', action='store_true',
                   help='启用 MIND-SSC 预处理（模态无关结构描述子，改善跨模态匹配）')
    p.add_argument('--use_mind_xcorr', action='store_true',
                   help='启用 MIND-SSC 双通道互相关（TRUS 专用，绕过模态外观差异）')
    p.add_argument('--pretrained_backbone', type=str, default=None,
                   help='预训练 backbone 权重路径（self-supervised checkpoint）')
    p.add_argument('--backbone_lr_scale', type=float, default=1.0,
                   help='Backbone LR multiplier (e.g., 0.1 for 10x lower backbone LR)')
    p.add_argument('--dropout', type=float, default=0.0,
                   help='ICL 注意力层 dropout 概率 (default: 0.0)')
    p.add_argument('--atlas_residual', action='store_true',
                   help='启用 MRI atlas residual connection（copy-atlas 先验 + 可学习门控）')
    p.add_argument('--use_cmca', action='store_true',
                   help='启用 Cross-Modal Channel Attention (E-CMCA inspired)')
    p.add_argument('--use_modality_proj', action='store_true',
                   help='启用 per-modality 1x1 feature projection')
    # Augmentation & Loss improvements
    p.add_argument('--aug_level', type=str, default='light',
                   choices=['light', 'medium', 'heavy'],
                   help='Data augmentation level (default: light = original)')
    p.add_argument('--coord_loss', type=str, default='l2',
                   choices=['l2', 'wing', 'adaptive_wing'],
                   help='Coordinate regression loss type (default: l2)')
    # M2-8: Residual prediction
    p.add_argument('--residual_pred', action='store_true',
                   help='Enable residual prediction mode (predict offset from atlas)')
    p.add_argument('--lambda_offset_reg', type=float, default=0.0,
                   help='Offset magnitude regularization weight (for residual_pred)')
    p.add_argument('--lambda_raw_aux', type=float, default=0.0,
                   help='Auxiliary loss weight for raw pipeline output (for residual_pred)')
    # M2-9: Correlation volume
    p.add_argument('--use_corr_volume', action='store_true',
                   help='Use CorrMLP-style correlation volume instead of dot-product xcorr')
    p.add_argument('--mixup_alpha', type=float, default=0.0,
                   help='Mixup alpha parameter (0=disabled, 1.0=uniform, default: 0.0)')
    # M2-11: Multi-task mask head
    p.add_argument('--use_mask_head', action='store_true',
                   help='Enable multi-task mask prediction head (M2-11)')
    p.add_argument('--lambda_mask', type=float, default=0.1,
                   help='Mask segmentation loss weight (default: 0.1)')
    p.add_argument('--lambda_anat', type=float, default=0.0,
                   help='Anatomical constraint weight for urethra (0=disabled)')
    # B3: DINOv2 features
    p.add_argument('--use_dinov2', action='store_true',
                   help='Use precomputed DINOv2 features as backbone input (B3)')
    p.add_argument('--use_dinov2_concat', action='store_true',
                   help='DINOv2 concat mode: fuse Conv3d + DINOv2 features (B3b)')
    p.add_argument('--dino_feature_dir', type=str, default=None,
                   help='Directory with precomputed DINOv2 features')
    # Custom split names for retraining with combined data
    p.add_argument('--train_split', type=str, default='train',
                   help='Training split name (default: train)')
    p.add_argument('--val_split', type=str, default='val',
                   help='Validation split name (default: val)')
    p.add_argument('--landmark_weights', type=str, default=None,
                   help='Per-landmark loss weights: apex,base,lesion,urethra (e.g. 1,2,1,3)')
    p.add_argument('--use_cross_landmark', action='store_true',
                   help='Enable cross-landmark attention refinement (Pang et al. MIDL 2024)')
    return p.parse_args()


if __name__ == '__main__':
    train(parse_args())
