"""
generate_paper_figures.py
=========================
Generate publication-quality figures for MICCAI paper.

Figures:
    1. Per-case TRE comparison bar chart (pre-reg vs M3-GT vs Pipeline)
    2. IO scaling curve (steps vs TRE)
    3. Per-landmark TRE radar chart
    4. Error propagation scatter plot (M2 error vs pipeline TRE)

Usage:
    conda run -n mic python scripts/generate_paper_figures.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / 'record' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
})

CASE_IDS = ['65', '66', '67', '68', '69', '70', '71', '72']


def fig1_per_case_tre():
    """Per-case TRE comparison: pre-reg vs GT→M3 vs M2→M3 pipeline."""
    pre_reg = [13.58, 13.49, 13.16, 11.20, 20.76, 12.12, 11.51, 12.85]
    gt_m3 = [8.49, 8.32, 9.15, 5.40, 17.21, 5.17, 4.68, 8.06]
    pipeline = [10.36, 8.15, 8.60, 20.59, 16.28, 4.24, 3.95, 8.98]

    x = np.arange(len(CASE_IDS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width, pre_reg, width, label='Pre-registration', color='#d4d4d4', edgecolor='gray')
    b2 = ax.bar(x, gt_m3, width, label='M3 (GT landmarks)', color='#4C72B0', edgecolor='#2c5282')
    b3 = ax.bar(x + width, pipeline, width, label='Pipeline (M2→M3)', color='#DD8452', edgecolor='#c2703e')

    ax.set_xlabel('Case ID')
    ax.set_ylabel('TRE (mm)')
    ax.set_title('Per-case TRE Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Case {c}' for c in CASE_IDS], rotation=45)
    ax.legend()
    ax.set_ylim(0, 25)
    ax.axhline(y=np.mean(gt_m3), color='#4C72B0', linestyle='--', alpha=0.5, linewidth=0.8)
    ax.axhline(y=np.mean(pipeline), color='#DD8452', linestyle='--', alpha=0.5, linewidth=0.8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig1_per_case_tre.png', bbox_inches='tight')
    plt.close()
    print(f'  Saved: fig1_per_case_tre.png')


def fig2_io_scaling():
    """IO scaling curve: steps vs TRE for GT landmarks."""
    steps = [0, 50, 100, 200, 300, 500, 1000]
    tre_tre_ckpt = [8.31, 8.12, 7.93, 7.57, 7.24, 6.64, 5.39]
    tre_high_lr = [8.31, None, None, None, None, 1.15, None]  # lr=0.05+GC1

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, tre_tre_ckpt, 'o-', color='#4C72B0', linewidth=2,
            markersize=6, label='IO (lr=0.003)')

    # High LR results
    high_lr_steps = [0, 200, 300, 500]
    high_lr_tre = [8.31, 7.69, 6.66, 4.96]  # lr=0.01
    ax.plot(high_lr_steps, high_lr_tre, 's-', color='#55A868', linewidth=2,
            markersize=6, label='IO (lr=0.01, GC=1.0)')

    ax.plot([0, 500], [8.31, 1.15], 'D-', color='#C44E52', linewidth=2,
            markersize=6, label='IO (lr=0.05, GC=1.0)')

    # Reference lines
    ax.axhline(y=7.63, color='gray', linestyle=':', alpha=0.7, linewidth=1)
    ax.text(50, 7.8, 'CorrMLP (7.63mm)', fontsize=9, color='gray')
    ax.axhline(y=6.06, color='gray', linestyle=':', alpha=0.7, linewidth=1)
    ax.text(50, 6.2, 'SAMmorph (6.06mm)', fontsize=9, color='gray')
    ax.axhline(y=2.28, color='gray', linestyle=':', alpha=0.7, linewidth=1)
    ax.text(50, 2.45, 'E-CMCA+LSTM (2.28mm)', fontsize=9, color='gray')

    ax.set_xlabel('IO Steps')
    ax.set_ylabel('TRE (mm)')
    ax.set_title('Instance Optimization: TRE vs Steps (GT Landmarks)')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 10)
    ax.set_xlim(-20, 550)

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig2_io_scaling.png', bbox_inches='tight')
    plt.close()
    print(f'  Saved: fig2_io_scaling.png')


def fig3_per_landmark_tre():
    """Per-landmark TRE comparison across methods."""
    landmarks = ['Apex', 'Base', 'Lesion', 'Urethra']

    # Data from various experiments
    pre_reg = [12.88, 17.33, 13.97, 7.93]
    localnet = [9.33, 18.14, 7.19, 13.03]
    m3_ncc_mind = [7.07, 10.90, 8.47, 6.00]  # depth=3
    m3_tre_ckpt = [6.08, 9.82, 8.39, 7.72]    # depth=4 tier1

    x = np.arange(len(landmarks))
    width = 0.2

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 1.5*width, pre_reg, width, label='Pre-reg', color='#d4d4d4', edgecolor='gray')
    ax.bar(x - 0.5*width, localnet, width, label='LocalNet', color='#8DA0CB', edgecolor='#6b7fb0')
    ax.bar(x + 0.5*width, m3_ncc_mind, width, label='Ours (depth=3)', color='#66C2A5', edgecolor='#4da68a')
    ax.bar(x + 1.5*width, m3_tre_ckpt, width, label='Ours (depth=4, Tier1)', color='#FC8D62', edgecolor='#d47042')

    ax.set_xlabel('Landmark Type')
    ax.set_ylabel('TRE (mm)')
    ax.set_title('Per-Landmark TRE Comparison (GT Landmarks)')
    ax.set_xticks(x)
    ax.set_xticklabels(landmarks)
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig3_per_landmark_tre.png', bbox_inches='tight')
    plt.close()
    print(f'  Saved: fig3_per_landmark_tre.png')


def fig4_error_propagation():
    """Error propagation: M2 MRI error vs pipeline TRE delta."""
    m2_errors = [7.02, 3.22, 3.58, 17.57, 3.01, 2.44, 3.13, 9.20]
    pipeline_deltas = [1.88, -0.17, -0.55, 15.18, -0.93, -0.93, -0.73, 0.93]
    case_labels = [f'Case {c}' for c in CASE_IDS]

    fig, ax = plt.subplots(figsize=(7, 5))

    # Normal cases (not outlier)
    normal_idx = [i for i in range(8) if i != 3]
    outlier_idx = [3]

    ax.scatter([m2_errors[i] for i in normal_idx],
               [pipeline_deltas[i] for i in normal_idx],
               s=80, c='#4C72B0', edgecolors='white', linewidths=1.5,
               label='Normal cases', zorder=5)

    ax.scatter([m2_errors[i] for i in outlier_idx],
               [pipeline_deltas[i] for i in outlier_idx],
               s=120, c='#C44E52', marker='D', edgecolors='white', linewidths=1.5,
               label='Outlier (Case 68)', zorder=5)

    # Trend line (without outlier)
    from numpy.polynomial import polynomial as P
    x_normal = [m2_errors[i] for i in normal_idx]
    y_normal = [pipeline_deltas[i] for i in normal_idx]
    coef = P.polyfit(x_normal, y_normal, 1)
    x_fit = np.linspace(0, 20, 100)
    y_fit = P.polyval(x_fit, coef)
    ax.plot(x_fit, y_fit, '--', color='gray', alpha=0.5, label=f'Trend (excl. outlier)')

    # Label outlier
    ax.annotate('Case 68', (m2_errors[3], pipeline_deltas[3]),
                xytext=(14, 12), fontsize=9,
                arrowprops=dict(arrowstyle='->', color='#C44E52'))

    ax.axhline(y=0, color='black', linewidth=0.5, alpha=0.3)
    ax.set_xlabel('M2 MRI Prediction Error (mm)')
    ax.set_ylabel('Pipeline TRE Delta (Pipeline - GT) (mm)')
    ax.set_title('Error Propagation: M2 Error → Pipeline Impact')
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig4_error_propagation.png', bbox_inches='tight')
    plt.close()
    print(f'  Saved: fig4_error_propagation.png')


def fig5_alpha_sweep():
    """Post-hoc alpha blending sweep."""
    alphas = [0.0, 0.70, 0.80, 0.85, 0.90, 0.95, 1.0]
    m2_mri = [19.89, 7.92, 6.70, 6.15, 5.64, 5.25, None]
    pipeline = [24.40, 11.58, 10.50, 10.14, 10.42, 10.77, 11.01]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color1 = '#4C72B0'
    ax1.plot([a for a, v in zip(alphas, m2_mri) if v is not None],
             [v for v in m2_mri if v is not None],
             'o-', color=color1, linewidth=2, markersize=6, label='M2 MRI TRE')
    ax1.set_xlabel('Post-hoc Blending α')
    ax1.set_ylabel('M2 MRI TRE (mm)', color=color1)
    ax1.tick_params(axis='y', labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = '#DD8452'
    ax2.plot(alphas, pipeline, 's-', color=color2, linewidth=2, markersize=6,
             label='Pipeline TRE')
    ax2.set_ylabel('Pipeline TRE (mm)', color=color2)
    ax2.tick_params(axis='y', labelcolor=color2)

    # Optimal point
    ax2.axvline(x=0.85, color='green', linestyle='--', alpha=0.5)
    ax2.text(0.86, 10.5, 'α*=0.85', color='green', fontsize=10)

    fig.legend(loc='upper center', bbox_to_anchor=(0.5, 0.95), ncol=2)
    ax1.set_title('Post-hoc Atlas Blending: α Sweep')

    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig5_alpha_sweep.png', bbox_inches='tight')
    plt.close()
    print(f'  Saved: fig5_alpha_sweep.png')


if __name__ == '__main__':
    print('Generating paper figures...')
    fig1_per_case_tre()
    fig2_io_scaling()
    fig3_per_landmark_tre()
    fig4_error_propagation()
    fig5_alpha_sweep()
    print(f'\nAll figures saved to: {FIG_DIR}')
