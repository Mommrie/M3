#!/usr/bin/env python3
"""Visualize Module 3 training curves across key experiments.

Generates:
  1. TRE vs Epoch (all M3 configs)
  2. DSC vs Epoch (all M3 configs)
  3. Loss components vs Epoch (Tier1 best)
  4. Tier1 DSC-TRE trade-off across epochs

Output: record/figures/training_curves_*.png
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from pathlib import Path

ROOT = Path('/root/autodl-tmp/Project_miccai')
FIG_DIR = ROOT / 'record' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# --- Data Loading ---

CONFIGS = {
    'NCC+Dice (depth=3)': ROOT / 'checkpoints/module3_dice/train_log.csv',
    'NCC+MIND (depth=3)': ROOT / 'checkpoints/module3_ncc_mind/train_log.csv',
    'NCC+MIND (depth=4)': ROOT / 'checkpoints/module3_depth4_ncc_mind/train_log.csv',
    'Tier1 (depth=4, MS+3x3J)': ROOT / 'checkpoints/module3_depth4_tier1/train_log.csv',
}

dfs = {}
for name, path in CONFIGS.items():
    if path.exists():
        dfs[name] = pd.read_csv(path)

# LocalNet for comparison
localnet_path = ROOT / 'checkpoints/localnet_200ep/train_log.csv'
if localnet_path.exists():
    dfs['LocalNet-200ep'] = pd.read_csv(localnet_path)


# --- Plot 1: TRE vs Epoch ---

fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

for i, (name, df) in enumerate(dfs.items()):
    if 'tre_mean' in df.columns:
        ax.plot(df['epoch'], df['tre_mean'], label=name,
                color=colors[i % len(colors)], linewidth=2)

# Add reference lines
ax.axhline(y=13.58, color='gray', linestyle='--', alpha=0.5, label='Pre-registration (13.58mm)')
ax.axhline(y=7.99, color='red', linestyle=':', alpha=0.7, label='Best: Tier1 TRE ckpt + IO (7.99mm)')
ax.axhline(y=7.63, color='green', linestyle=':', alpha=0.5, label='CorrMLP SOTA (7.63mm)')

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('TRE (mm)', fontsize=12)
ax.set_title('Module 3 — TRE vs Training Epoch', fontsize=14)
ax.legend(fontsize=9, loc='upper right')
ax.set_ylim(7, 15)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / 'training_curves_tre.png', dpi=150)
print(f"Saved: {FIG_DIR / 'training_curves_tre.png'}")
plt.close(fig)


# --- Plot 2: DSC vs Epoch ---

fig, ax = plt.subplots(figsize=(10, 6))

for i, (name, df) in enumerate(dfs.items()):
    if 'dsc' in df.columns:
        ax.plot(df['epoch'], df['dsc'], label=name,
                color=colors[i % len(colors)], linewidth=2)

ax.axhline(y=0.527, color='gray', linestyle='--', alpha=0.5, label='Pre-registration (0.527)')
ax.axhline(y=0.868, color='red', linestyle=':', alpha=0.7, label='Best: depth=4 + IO (0.868)')

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('DSC', fontsize=12)
ax.set_title('Module 3 — DSC vs Training Epoch', fontsize=14)
ax.legend(fontsize=9, loc='lower right')
ax.set_ylim(0.5, 0.9)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / 'training_curves_dsc.png', dpi=150)
print(f"Saved: {FIG_DIR / 'training_curves_dsc.png'}")
plt.close(fig)


# --- Plot 3: Tier1 Loss Components ---

tier1_key = 'Tier1 (depth=4, MS+3x3J)'
if tier1_key in dfs:
    df = dfs[tier1_key]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    components = [
        ('ncc', 'NCC Loss', axes[0, 0]),
        ('mind', 'MIND Loss', axes[0, 1]),
        ('dice', 'Dice Loss', axes[0, 2]),
        ('landmark', 'Landmark Loss', axes[1, 0]),
        ('smooth', 'Bending Energy', axes[1, 1]),
        ('neg_jac_pct', '|J|<0 (%)', axes[1, 2]),
    ]

    for col, title, ax in components:
        if col in df.columns:
            ax.plot(df['epoch'], df[col], color='#d62728', linewidth=2)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel('Epoch', fontsize=9)
            ax.grid(True, alpha=0.3)

    fig.suptitle('Tier1 (depth=4) — Loss Components & Metrics', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / 'training_curves_tier1_components.png', dpi=150)
    print(f"Saved: {FIG_DIR / 'training_curves_tier1_components.png'}")
    plt.close(fig)


# --- Plot 4: DSC-TRE Trade-off (Tier1) ---

if tier1_key in dfs:
    df = dfs[tier1_key]
    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(df['dsc'], df['tre_mean'], c=df['epoch'],
                         cmap='viridis', s=60, edgecolors='white', linewidth=0.5)
    cbar = fig.colorbar(scatter, ax=ax, label='Epoch')

    # Annotate key points
    best_tre_idx = df['tre_mean'].idxmin()
    best_dsc_idx = df['dsc'].idxmax()

    ax.annotate(f"TRE best\nep{int(df.loc[best_tre_idx, 'epoch'])}\n"
                f"TRE={df.loc[best_tre_idx, 'tre_mean']:.2f}mm\n"
                f"DSC={df.loc[best_tre_idx, 'dsc']:.3f}",
                xy=(df.loc[best_tre_idx, 'dsc'], df.loc[best_tre_idx, 'tre_mean']),
                xytext=(-80, 30), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=9, color='red', fontweight='bold')

    ax.annotate(f"DSC best\nep{int(df.loc[best_dsc_idx, 'epoch'])}\n"
                f"TRE={df.loc[best_dsc_idx, 'tre_mean']:.2f}mm\n"
                f"DSC={df.loc[best_dsc_idx, 'dsc']:.3f}",
                xy=(df.loc[best_dsc_idx, 'dsc'], df.loc[best_dsc_idx, 'tre_mean']),
                xytext=(30, -40), textcoords='offset points',
                arrowprops=dict(arrowstyle='->', color='blue'),
                fontsize=9, color='blue', fontweight='bold')

    ax.set_xlabel('DSC', fontsize=12)
    ax.set_ylabel('TRE (mm)', fontsize=12)
    ax.set_title('Tier1 — DSC vs TRE Trade-off Across Training', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()  # Lower TRE is better (top)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'training_curves_dsc_tre_tradeoff.png', dpi=150)
    print(f"Saved: {FIG_DIR / 'training_curves_dsc_tre_tradeoff.png'}")
    plt.close(fig)


# --- Plot 5: Per-landmark TRE evolution (Tier1) ---

if tier1_key in dfs:
    df = dfs[tier1_key]
    fig, ax = plt.subplots(figsize=(10, 6))
    lm_cols = {'tre_apex': 'Apex', 'tre_base': 'Base',
               'tre_lesion': 'Lesion', 'tre_urethra': 'Urethra'}
    lm_colors = {'Apex': '#1f77b4', 'Base': '#d62728',
                 'Lesion': '#2ca02c', 'Urethra': '#ff7f0e'}

    for col, name in lm_cols.items():
        if col in df.columns:
            ax.plot(df['epoch'], df[col], label=name,
                    color=lm_colors[name], linewidth=2)

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('TRE (mm)', fontsize=12)
    ax.set_title('Tier1 — Per-Landmark TRE vs Epoch', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'training_curves_per_landmark.png', dpi=150)
    print(f"Saved: {FIG_DIR / 'training_curves_per_landmark.png'}")
    plt.close(fig)

print("\nAll training curve plots generated.")
