#!/usr/bin/env python3
"""Visualize the M2→M3 Pipeline error propagation and module performance.

Generates:
  1. Pipeline error flow diagram (waterfall chart)
  2. M2 ablation progression (step-by-step improvements)
  3. Pipeline alpha sensitivity curve

Output: record/figures/pipeline_*.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path('/root/autodl-tmp/Project_miccai')
FIG_DIR = ROOT / 'record' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


# --- Plot 1: Pipeline Waterfall / Error Flow ---

fig, ax = plt.subplots(figsize=(12, 6))

stages = [
    ('Pre-registration\n(no warp)', 13.58, '#aaaaaa'),
    ('M2 (no blend)\n→ M3', 24.76, '#ff9999'),
    ('M2 (atlas residual)\n→ M3', 12.91, '#fdd49e'),
    ('M2 (post-hoc α=0.85)\n→ M3 (old)', 11.57, '#fdbb84'),
    ('M2 (post-hoc α=0.85)\n→ Tier1 M3', 10.14, '#e6550d'),
    ('M3 standalone\n(GT lm + IO)', 7.99, '#a50f15'),
    ('M3 standalone\nGT lm → M3 warp', 8.31, '#d62728'),
]

x = range(len(stages))
names = [s[0] for s in stages]
values = [s[1] for s in stages]
colors = [s[2] for s in stages]

bars = ax.bar(x, values, color=colors, edgecolor='white', width=0.6)

for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.2f}mm', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Error propagation annotation
ax.annotate('', xy=(4, 10.14), xytext=(5, 8.31),
            arrowprops=dict(arrowstyle='<->', color='blue', lw=2))
ax.text(4.5, 9.3, 'Error\npropagation\n+1.83mm', ha='center',
        fontsize=9, color='blue', fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=9)
ax.set_ylabel('TRE (mm)', fontsize=12)
ax.set_title('Pipeline Error Flow — From Pre-registration to Best Config', fontsize=14)
ax.set_ylim(0, 28)
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / 'pipeline_error_flow.png', dpi=150)
print(f"Saved: {FIG_DIR / 'pipeline_error_flow.png'}")
plt.close(fig)


# --- Plot 2: M2 Ablation Progression ---

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# M2 MRI TRE progression
m2_stages = [
    ('Random atlas\nno pretrain', 17.94, '#cccccc'),
    ('Similar atlas', 15.53, '#bdd7e7'),
    ('+ MIND+XCorr', 17.01, '#6baed6'),
    ('+ 13ch VICReg\npretrain', 18.60, '#3182bd'),
    ('+ Atlas residual\n(trained)', 8.14, '#fd8d3c'),
    ('+ Post-hoc blend\nα=0.85', 6.10, '#d62728'),
]

x = range(len(m2_stages))
names = [s[0] for s in m2_stages]
mri_tres = [s[1] for s in m2_stages]
colors = [s[2] for s in m2_stages]

bars = ax1.bar(x, mri_tres, color=colors, edgecolor='white', width=0.65)
for bar, val in zip(bars, mri_tres):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.1f}', ha='center', fontsize=9, fontweight='bold')

ax1.set_xticks(x)
ax1.set_xticklabels(names, fontsize=8, rotation=15, ha='right')
ax1.set_ylabel('MRI TRE (mm)', fontsize=12)
ax1.set_title('M2 MRI Landmark TRE — Ablation', fontsize=13)
ax1.set_ylim(0, 22)
ax1.grid(True, axis='y', alpha=0.3)

# M2 TRUS TRE progression
trus_stages = [
    ('Random atlas\nno pretrain', 25.99, '#cccccc'),
    ('Similar atlas', 27.68, '#bdd7e7'),
    ('+ MIND+XCorr', 25.36, '#6baed6'),
    ('+ 13ch VICReg\npretrain', 13.88, '#d62728'),
]

x2 = range(len(trus_stages))
names2 = [s[0] for s in trus_stages]
trus_tres = [s[1] for s in trus_stages]
colors2 = [s[2] for s in trus_stages]

bars2 = ax2.bar(x2, trus_tres, color=colors2, edgecolor='white', width=0.65)
for bar, val in zip(bars2, trus_tres):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.1f}', ha='center', fontsize=9, fontweight='bold')

# Highlight the breakthrough
ax2.annotate('VICReg pretrain\n-48%!', xy=(3, 14.5), fontsize=11,
             color='red', fontweight='bold', ha='center')

ax2.set_xticks(x2)
ax2.set_xticklabels(names2, fontsize=8, rotation=15, ha='right')
ax2.set_ylabel('TRUS TRE (mm)', fontsize=12)
ax2.set_title('M2 TRUS Landmark TRE — Ablation', fontsize=13)
ax2.set_ylim(0, 32)
ax2.grid(True, axis='y', alpha=0.3)

fig.suptitle('Module 2 — Step-by-Step Improvement', fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / 'pipeline_m2_ablation.png', dpi=150, bbox_inches='tight')
print(f"Saved: {FIG_DIR / 'pipeline_m2_ablation.png'}")
plt.close(fig)


# --- Plot 3: Pipeline Alpha Sensitivity ---

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

alphas = [0.0, 0.5, 0.7, 0.8, 0.85, 0.87, 0.9, 0.95, 1.0]
pipeline_tres = [24.76, 14.64, 12.50, 11.70, 11.57, 11.60, 11.66, 11.61, 11.74]
m2_mri_tres = [19.89, 10.70, 7.92, 6.70, 6.10, 5.90, 5.64, 5.30, 5.20]

ax1.plot(alphas, pipeline_tres, 'o-', color='#d62728', linewidth=2, markersize=8)
ax1.axhline(y=13.58, color='gray', linestyle='--', alpha=0.5, label='Pre-reg (13.58mm)')
ax1.axhline(y=11.99, color='blue', linestyle='--', alpha=0.5, label='LocalNet (11.99mm)')
ax1.axvline(x=0.85, color='red', linestyle=':', alpha=0.5)
ax1.scatter([0.85], [11.57], s=200, color='red', zorder=5, marker='*')
ax1.annotate('Optimal\nα=0.85\n11.57mm', xy=(0.85, 11.57),
             xytext=(0.65, 13), textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=10, color='red', fontweight='bold')
ax1.set_xlabel('Blend Alpha (α)', fontsize=12)
ax1.set_ylabel('Pipeline TRE (mm)', fontsize=12)
ax1.set_title('Pipeline TRE vs Blend Alpha', fontsize=13)
ax1.legend(fontsize=9)
ax1.set_xlim(-0.05, 1.05)
ax1.grid(True, alpha=0.3)

ax2.plot(alphas, m2_mri_tres, 's-', color='#2ca02c', linewidth=2, markersize=8)
ax2.set_xlabel('Blend Alpha (α)', fontsize=12)
ax2.set_ylabel('M2 MRI TRE (mm)', fontsize=12)
ax2.set_title('M2 MRI TRE vs Blend Alpha', fontsize=13)
ax2.set_xlim(-0.05, 1.05)
ax2.grid(True, alpha=0.3)
ax2.annotate('α=1.0 → copy atlas\n(MRI TRE=5.20mm)', xy=(1.0, 5.2),
             xytext=(0.6, 8), textcoords='data',
             arrowprops=dict(arrowstyle='->', color='gray'),
             fontsize=9, color='gray')

fig.suptitle('Post-hoc Atlas Blend — Alpha Sensitivity Analysis', fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG_DIR / 'pipeline_alpha_sensitivity.png', dpi=150)
print(f"Saved: {FIG_DIR / 'pipeline_alpha_sensitivity.png'}")
plt.close(fig)


# --- Plot 4: SOTA Comparison ---

fig, ax = plt.subplots(figsize=(10, 5))

sota = [
    ('VoxelMorph\n(baseline)', 10.73, '#cccccc'),
    ('CorrMLP\n(CVPR 2024)', 7.63, '#6baed6'),
    ('SAMmorph\n(2025)', 6.06, '#3182bd'),
    ('E-CMCA+LSTM\n(2025)', 2.28, '#08519c'),
    ('Ours TRE\nckpt+IO', 7.99, '#d62728'),
    ('Ours DSC\nckpt+IO', 8.55, '#e6550d'),
]

x = range(len(sota))
names = [s[0] for s in sota]
values = [s[1] for s in sota]
colors = [s[2] for s in sota]

bars = ax.bar(x, values, color=colors, edgecolor='white', width=0.6)
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{val:.2f}mm', ha='center', fontsize=10, fontweight='bold')

ax.axhline(y=3.0, color='green', linestyle='--', alpha=0.5, linewidth=1.5)
ax.text(5.5, 3.3, 'Clinical target (3mm)', fontsize=9, color='green')

ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=10)
ax.set_ylabel('TRE (mm)', fontsize=12)
ax.set_title('SOTA Comparison on μ-RegPro Dataset', fontsize=14)
ax.set_ylim(0, 13)
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / 'pipeline_sota_comparison.png', dpi=150)
print(f"Saved: {FIG_DIR / 'pipeline_sota_comparison.png'}")
plt.close(fig)

print("\nAll pipeline plots generated.")
