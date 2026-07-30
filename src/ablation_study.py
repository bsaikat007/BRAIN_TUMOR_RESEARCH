"""
NeuroDiffusion-XAI: Ablation Study Module
Systematically evaluates classification performance with each physics
feature group in isolation vs. the full fused feature set.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.feature_fusion import (
    DIFFUSION_FEATURE_NAMES, FRACTAL_FEATURE_NAMES, ENTROPY_FEATURE_NAMES,
    TOPO_FEATURE_NAMES, TEXTURE_FEATURE_NAMES, ALL_FEATURE_NAMES
)

FONT = 'DejaVu Serif'
DPI  = 300

# Feature group index ranges in the 119-D vector
GROUP_SLICES = {
    'Diffusion Only':  slice(0,  24),
    'Fractal Only':    slice(24, 44),
    'Entropy Only':    slice(44, 74),
    'Topology Only':   slice(74, 99),
    'Texture Only':    slice(99, 119),
    'No Topology':     None,   # handled separately
    'No Diffusion':    None,
    'Full NeuroDiffusion-XAI': slice(0, 119),
}


def _get_subset(F: np.ndarray, group: str) -> np.ndarray:
    """Return feature subset for given ablation group."""
    if group == 'Diffusion Only':
        return F[:, 0:24]
    elif group == 'Fractal Only':
        return F[:, 24:44]
    elif group == 'Entropy Only':
        return F[:, 44:74]
    elif group == 'Topology Only':
        return F[:, 74:99]
    elif group == 'Texture Only':
        return F[:, 99:119]
    elif group == 'No Topology':
        return np.hstack([F[:, 0:74], F[:, 99:119]])
    elif group == 'No Diffusion':
        return F[:, 24:119]
    elif group == 'Full NeuroDiffusion-XAI':
        return F
    else:
        return F


def run_ablation(F_train: np.ndarray, y_train: np.ndarray,
                  F_test: np.ndarray,  y_test: np.ndarray,
                  random_state: int = 42) -> pd.DataFrame:
    """
    Run ablation study across all feature group combinations.
    Uses RandomForest as canonical classifier for fair comparison.
    Returns DataFrame with columns:
      [configuration, n_features, accuracy, balanced_accuracy,
       macro_f1, train_time_s]
    """
    groups = [
        'Diffusion Only',
        'Fractal Only',
        'Entropy Only',
        'Topology Only',
        'Texture Only',
        'No Topology',
        'No Diffusion',
        'Full NeuroDiffusion-XAI',
    ]

    rows = []
    for group in groups:
        F_tr = _get_subset(F_train, group)
        F_te = _get_subset(F_test,  group)

        F_tr = np.nan_to_num(F_tr)
        F_te = np.nan_to_num(F_te)

        clf = RandomForestClassifier(
            n_estimators=300, max_features='sqrt',
            class_weight='balanced', n_jobs=-1,
            random_state=random_state
        )
        t0 = time.perf_counter()
        clf.fit(F_tr, y_train)
        train_time = time.perf_counter() - t0

        preds = clf.predict(F_te)
        acc   = accuracy_score(y_test, preds)
        bacc  = balanced_accuracy_score(y_test, preds)
        f1    = f1_score(y_test, preds, average='macro', zero_division=0)

        rows.append({
            'Configuration':    group,
            'N_Features':       F_tr.shape[1],
            'Accuracy':         round(acc,  4),
            'Balanced_Acc':     round(bacc, 4),
            'Macro_F1':         round(f1,   4),
            'Train_Time_s':     round(train_time, 3),
        })
        print(f"    {group:35s}  Acc={acc:.4f}  F1={f1:.4f}  "
              f"n={F_tr.shape[1]}")

    return pd.DataFrame(rows)


def plot_ablation_barplot(df: pd.DataFrame, output_path: str):
    """
    Publication-grade ablation study grouped bar chart.
    Metrics: Accuracy, Balanced Accuracy, Macro F1.
    Full NeuroDiffusion-XAI row is highlighted.
    """
    configs = df['Configuration'].tolist()
    acc     = df['Accuracy'].values
    bacc    = df['Balanced_Acc'].values
    f1      = df['Macro_F1'].values
    n       = len(configs)
    x       = np.arange(n)
    w       = 0.26

    # Colour: highlight full model
    bar_colors = ['#AED6F1'] * n
    full_idx   = next((i for i, c in enumerate(configs)
                       if 'Full' in c), n - 1)
    bar_colors[full_idx] = '#1A5276'

    fig, ax = plt.subplots(figsize=(14, 7))

    b1 = ax.bar(x - w,     acc,  w, label='Accuracy',
                color=bar_colors, edgecolor='white', linewidth=0.7)
    b2 = ax.bar(x,         bacc, w, label='Balanced Acc.',
                color=['#A9DFBF' if i != full_idx else '#1E8449'
                       for i in range(n)],
                edgecolor='white', linewidth=0.7)
    b3 = ax.bar(x + w,     f1,   w, label='Macro F1',
                color=['#F9E79F' if i != full_idx else '#B7950B'
                       for i in range(n)],
                edgecolor='white', linewidth=0.7)

    # Annotate full model bars
    for bar in [b1[full_idx], b2[full_idx], b3[full_idx]]:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.008,
                f'{bar.get_height():.3f}',
                ha='center', va='bottom', fontsize=8,
                fontfamily=FONT, fontweight='bold', color='#1A5276')

    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=28, ha='right',
                        fontsize=9, fontfamily=FONT)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel('Score', fontsize=11, fontfamily=FONT)
    ax.set_title(
        'Ablation Study: NeuroDiffusion-XAI Feature Group Contribution',
        fontsize=13, fontfamily=FONT, fontweight='bold', pad=10
    )
    ax.legend(fontsize=10, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle='--', axis='y')

    # Highlight full model region
    ax.axvspan(full_idx - 0.5, full_idx + 0.5,
               alpha=0.07, color='#1A5276', zorder=0)
    ax.text(full_idx, 1.07, '★ Full Model', ha='center',
            fontsize=9, fontfamily=FONT, color='#1A5276',
            fontweight='bold')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_ablation_delta(df: pd.DataFrame, output_path: str):
    """
    Delta plot: accuracy gain of each subset vs. full model.
    Clearly shows contribution of each physics module.
    """
    full_acc = df[df['Configuration'] == 'Full NeuroDiffusion-XAI'][
        'Accuracy'].values[0]
    subset_df = df[df['Configuration'] != 'Full NeuroDiffusion-XAI'].copy()
    subset_df['Delta'] = subset_df['Accuracy'] - full_acc

    configs = subset_df['Configuration'].tolist()
    deltas  = subset_df['Delta'].values
    colors  = ['#E74C3C' if d < 0 else '#27AE60' for d in deltas]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(configs, deltas, color=colors,
                   edgecolor='white', linewidth=0.8, height=0.6)
    ax.axvline(0, color='#333333', linewidth=1.2)

    for bar, d in zip(bars, deltas):
        xpos = d + (0.003 if d >= 0 else -0.003)
        ha   = 'left' if d >= 0 else 'right'
        ax.text(xpos, bar.get_y() + bar.get_height()/2,
                f'{d:+.4f}', va='center', ha=ha,
                fontsize=9, fontfamily=FONT)

    ax.set_xlabel('Accuracy Δ vs. Full NeuroDiffusion-XAI',
                  fontsize=10, fontfamily=FONT)
    ax.set_title('Feature Group Ablation: Performance Gap from Full Model',
                 fontsize=12, fontfamily=FONT, fontweight='bold', pad=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle='--', axis='x')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
