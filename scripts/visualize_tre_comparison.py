#!/usr/bin/env python3
"""Visualize TRE comparison across all methods.

Generates:
  1. Bar chart: Mean TRE across all methods
  2. Grouped bar chart: Per-landmark TRE comparison
  3. Radar plot: Multi-metric comparison (DSC, TRE, HD95, |J|<0)

Output: record/figures/tre_comparison_*.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path('/root/autodl-tmp/Project_miccai')
FIG_DIR = ROOT / 'record' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


# --- Data ---

# Method results: (name, DSC, HD95, TRE, neg_jac_pct)
METHODS = [
    ('Pre-registration',       0.527, 13.73, 13.58, 0.0),
    ('ProstateReg\n(SDM)',     0.427, 16.55, 13.41, 0.0),
    ('uniGradICON\n(zero-shot)', 0.513, 16.08, 14.89, 0.23),
    ('LocalNet\n200ep',        0.876,  5.03, 11.99, 15.58),
    ('M3 NCC+Dice\n200ep',    0.814,  6.84,  9.29,  9.01),
    ('M3 NCC+MIND\ndepth=3',  0.842,  6.17,  8.96, 10.45),
    ('M3 NCC+MIND\ndepth=4',  0.851,  6.00,  8.87, 11.85),
    ('M3 depth=4\n+ IO',      0.868,  5.73,  8.55,  7.68),
    ('Tier1 TRE\nckpt + IO',  0.782,  8.25,  7.99, 14.26),
]

names = [m[0] for m in METHODS]
dscs = [m[1] for m in METHODS]
hd95s = [m[2] for m in METHODS]
tres = [m[3] for m in METHODS]
njacs = [m[4] for m in METHODS]


# --- Plot 1: Mean TRE Bar Chart ---

fig, ax = plt.subplots(figsize=(12, 6))
bar_colors = ['#aaaaaa', '#cccccc', '#cccccc', '#6baed6',
              '#fd8d3c', '#e6550d', '#e6550d', '#d62728', '#a50f15']
bars = ax.barh(range(len(names)), tres, color=bar_colors, edgecolor='white', height=0.7)

# Add value labels
for i, (bar, val) in enumerate(zip(bars, tres)):
    ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
            f'{val:.2f}mm', va='center', fontsize=10, fontweight='bold')

# Reference lines
ax.axvline(x=7.63, color='green', linestyle='--', alpha=0.6, linewidth=1.5)
ax.text(7.63, -0.5, 'CorrMLP\n7.63mm', ha='center', fontsize=8, color='green')

ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=10)
ax.set_xlabel('TRE (mm)', fontsize=12)
ax.set_title('Target Registration Error — All Methods Comparison', fontsize=14)
ax.invert_yaxis()
ax.set_xlim(0, 18)
ax.grid(True, axis='x', alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / 'tre_comparison_bar.png', dpi=150)
print(f"Saved: {FIG_DIR / 'tre_comparison_bar.png'}")
plt.close(fig)


# --- Plot 2: Per-Landmark TRE Grouped Bar ---

# Per-landmark data
landmarks = ['Apex', 'Base', 'Lesion', 'Urethra']
lm_data = {
    'Pre-registration': [12.88, 17.33, 13.97, 7.93],
    'LocalNet-200ep':   [9.33, 18.14, 7.19, 13.03],
    'M3 NCC+MIND':      [7.07, 10.90, 8.47, 6.00],
    'Tier1 TRE+IO':     [6.56, 12.44, 7.48, 7.04],
}

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(landmarks))
width = 0.2
method_colors = ['#aaaaaa', '#6baed6', '#e6550d', '#a50f15']

for i, (method, values) in enumerate(lm_data.items()):
    bars = ax.bar(x + i * width, values, width, label=method,
                  color=method_colors[i], edgecolor='white')
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8)

ax.set_xlabel('Landmark', fontsize=12)
ax.set_ylabel('TRE (mm)', fontsize=12)
ax.set_title('Per-Landmark TRE Comparison', fontsize=14)
ax.set_xticks(x + 1.5 * width)
ax.set_xticklabels(landmarks, fontsize=11)
ax.legend(fontsize=9, loc='upper right')
ax.set_ylim(0, 22)
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / 'tre_comparison_per_landmark.png', dpi=150)
print(f"Saved: {FIG_DIR / 'tre_comparison_per_landmark.png'}")
plt.close(fig)


# --- Plot 3: Multi-metric Radar ---

# Select key methods for radar
radar_methods = {
    'LocalNet-200ep':     {'DSC': 0.876, 'TRE': 11.99, 'HD95': 5.03, '|J|<0': 15.58},
    'M3 depth=4 + IO':    {'DSC': 0.868, 'TRE': 8.55,  'HD95': 5.73, '|J|<0': 7.68},
    'Tier1 TRE ckpt+IO':  {'DSC': 0.782, 'TRE': 7.99,  'HD95': 8.25, '|J|<0': 14.26},
}

# Normalize to [0, 1] where 1 = best
# DSC: higher is better → normalize directly
# TRE, HD95, |J|<0: lower is better → invert
metric_ranges = {
    'DSC':   (0.4, 0.9),     # min, max
    'TRE':   (5.0, 15.0),    # inverted
    'HD95':  (4.0, 17.0),    # inverted
    '|J|<0': (0.0, 20.0),    # inverted
}

def normalize(val, metric):
    lo, hi = metric_ranges[metric]
    normed = (val - lo) / (hi - lo)
    if metric != 'DSC':  # invert for "lower is better"
        normed = 1 - normed
    return max(0, min(1, normed))

categories = list(metric_ranges.keys())
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
radar_colors = ['#6baed6', '#d62728', '#a50f15']

for i, (method, metrics) in enumerate(radar_methods.items()):
    values = [normalize(metrics[cat], cat) for cat in categories]
    values += values[:1]
    ax.plot(angles, values, 'o-', color=radar_colors[i], linewidth=2, label=method)
    ax.fill(angles, values, alpha=0.1, color=radar_colors[i])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12)
ax.set_ylim(0, 1)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(['', '0.5', '', '1.0'], fontsize=8)
ax.set_title('Multi-metric Comparison (normalized, outer = better)', fontsize=13, pad=20)
ax.legend(fontsize=10, loc='upper right', bbox_to_anchor=(1.3, 1.1))
fig.tight_layout()
fig.savefig(FIG_DIR / 'tre_comparison_radar.png', dpi=150)
print(f"Saved: {FIG_DIR / 'tre_comparison_radar.png'}")
plt.close(fig)


# --- Plot 4: DSC vs TRE scatter for all methods ---

fig, ax = plt.subplots(figsize=(10, 7))
scatter_colors = ['#aaaaaa', '#cccccc', '#cccccc', '#6baed6',
                  '#fd8d3c', '#e6550d', '#e6550d', '#d62728', '#a50f15']

for i, (name, dsc, hd, tre, nj) in enumerate(METHODS):
    ax.scatter(dsc, tre, s=150, color=scatter_colors[i], edgecolors='black',
               linewidth=0.8, zorder=5)
    # Offset labels to avoid overlap
    offset_x, offset_y = 0.005, 0.3
    if 'depth=4' in name and 'IO' in name and 'Tier1' not in name:
        offset_y = -0.5
    if 'Tier1' in name:
        offset_x = -0.015
        offset_y = 0.5
    ax.annotate(name.replace('\n', ' '), (dsc + offset_x, tre + offset_y),
                fontsize=8, ha='left')

# SOTA reference
ax.scatter(0.789, 7.63, s=100, color='green', marker='^', edgecolors='black',
           linewidth=0.8, zorder=5, label='CorrMLP (CVPR 2024)')
ax.annotate('CorrMLP', (0.789 + 0.005, 7.63 + 0.3), fontsize=8, color='green')

ax.set_xlabel('DSC', fontsize=12)
ax.set_ylabel('TRE (mm)', fontsize=12)
ax.set_title('DSC vs TRE — All Methods', fontsize=14)
ax.grid(True, alpha=0.3)
ax.invert_yaxis()

# Ideal direction arrow
ax.annotate('', xy=(0.90, 6.5), xytext=(0.85, 8.0),
            arrowprops=dict(arrowstyle='->', color='green', lw=2))
ax.text(0.905, 7.0, 'Ideal\ndirection', fontsize=9, color='green')

fig.tight_layout()
fig.savefig(FIG_DIR / 'tre_comparison_scatter.png', dpi=150)
print(f"Saved: {FIG_DIR / 'tre_comparison_scatter.png'}")
plt.close(fig)

print("\nAll TRE comparison plots generated.")
