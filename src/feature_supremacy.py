"""
NeuroDiffusion-XAI: Physics Feature Supremacy Ranking
Ranks all 119 physics features by importance using multiple methods:
  - SHAP mean |φ|
  - Random Forest Gini importance
  - Mutual Information
  - Combined supremacy score
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from src.feature_fusion import (
    ALL_FEATURE_NAMES, DIFFUSION_FEATURE_NAMES, FRACTAL_FEATURE_NAMES,
    ENTROPY_FEATURE_NAMES, TOPO_FEATURE_NAMES, TEXTURE_FEATURE_NAMES,
    feature_group_map
)

FONT = 'DejaVu Serif'
DPI  = 300

GROUP_COLORS = {
    'Diffusion': '#C0392B',
    'Fractal':   '#2980B9',
    'Entropy':   '#8E44AD',
    'Topology':  '#27AE60',
    'Texture':   '#E67E22',
}


def compute_rf_importance(F_train: np.ndarray,
                           y_train: np.ndarray) -> np.ndarray:
    """Random Forest Gini-based feature importance."""
    clf = RandomForestClassifier(n_estimators=500, max_features='sqrt',
                                  n_jobs=-1, random_state=42,
                                  class_weight='balanced')
    clf.fit(F_train, y_train)
    return clf.feature_importances_


def compute_mi_importance(F_train: np.ndarray,
                           y_train: np.ndarray) -> np.ndarray:
    """Mutual information between each feature and class label."""
    mi = mutual_info_classif(F_train, y_train,
                              random_state=42, n_neighbors=5)
    mi_norm = mi / (mi.max() + 1e-10)
    return mi_norm


def compute_shap_importance(model, F_train: np.ndarray,
                              F_test: np.ndarray) -> np.ndarray:
    """SHAP TreeExplainer importance for RF/tree models."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(F_test[:min(200, len(F_test))])
        if isinstance(sv, list):
            imp = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
        else:
            sv = np.array(sv)
            if sv.ndim == 3:
                imp = np.abs(sv).mean(axis=(0, 2))
            else:
                imp = np.abs(sv).mean(axis=0)
        imp = imp.ravel()
        return imp / (imp.max() + 1e-10)
    except Exception as e:
        print(f"    [WARN] SHAP importance fallback: {e}")
        return None


def build_supremacy_ranking(F_train: np.ndarray, y_train: np.ndarray,
                              F_test: np.ndarray,
                              shap_importance: np.ndarray = None
                              ) -> pd.DataFrame:
    """
    Build a combined feature supremacy DataFrame.

    Supremacy Score = 0.40·SHAP + 0.35·RF_Gini + 0.25·MI
    (falls back to 0.60·RF + 0.40·MI if SHAP unavailable)
    """
    n_feat     = F_train.shape[1]
    feat_names = ALL_FEATURE_NAMES[:n_feat]
    group_map  = feature_group_map()

    rf_imp = compute_rf_importance(F_train, y_train)[:n_feat]
    rf_imp = rf_imp / (rf_imp.max() + 1e-10)

    mi_imp = compute_mi_importance(F_train, y_train)[:n_feat]

    if shap_importance is not None and len(shap_importance) == n_feat:
        sh_imp   = shap_importance / (shap_importance.max() + 1e-10)
        supremacy = 0.40 * sh_imp + 0.35 * rf_imp + 0.25 * mi_imp
        has_shap  = True
    else:
        sh_imp    = np.zeros(n_feat)
        supremacy = 0.60 * rf_imp + 0.40 * mi_imp
        has_shap  = False

    rows = []
    for i, name in enumerate(feat_names):
        rows.append({
            'Feature':          name,
            'Group':            group_map.get(name, 'Unknown'),
            'RF_Gini':          round(float(rf_imp[i]),   5),
            'Mutual_Info':      round(float(mi_imp[i]),   5),
            'SHAP':             round(float(sh_imp[i]),   5) if has_shap else None,
            'Supremacy_Score':  round(float(supremacy[i]),5),
        })

    df = pd.DataFrame(rows).sort_values('Supremacy_Score', ascending=False)
    df['Rank'] = range(1, len(df) + 1)
    return df


def plot_supremacy_ranking(df: pd.DataFrame, output_path: str,
                            top_n: int = 30):
    """
    Publication-grade horizontal bar chart:
    Top-N physics features ranked by combined supremacy score,
    colour-coded by physics module.
    """
    df_top  = df.head(top_n).iloc[::-1]   # reverse for horizontal barh
    names   = df_top['Feature'].tolist()
    scores  = df_top['Supremacy_Score'].values
    groups  = df_top['Group'].tolist()
    colors  = [GROUP_COLORS.get(g, '#888888') for g in groups]

    fig, axes = plt.subplots(1, 2, figsize=(18, 11),
                              gridspec_kw={'width_ratios': [3, 1]})
    fig.suptitle(
        'NeuroDiffusion-XAI: Physics Feature Supremacy Ranking\n'
        'Combined Score = 0.40·SHAP + 0.35·RF Gini + 0.25·Mutual Information',
        fontsize=13, fontfamily=FONT, fontweight='bold', y=1.01
    )

    # ── Left: Supremacy bar chart ──────────────────────────────────────────
    ax = axes[0]
    bars = ax.barh(range(len(names)), scores, color=colors,
                   edgecolor='white', linewidth=0.6, height=0.72)

    # Add RF and MI markers on top of each bar
    rf_norm = df_top['RF_Gini'].values
    mi_norm = df_top['Mutual_Info'].values
    for i, (rf, mi) in enumerate(zip(rf_norm, mi_norm)):
        ax.plot(rf,   i, 's', color='#2C3E50', markersize=5,
                zorder=4, alpha=0.8)
        ax.plot(mi,   i, '^', color='#7F8C8D', markersize=5,
                zorder=4, alpha=0.8)

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8, fontfamily=FONT)
    ax.set_xlabel('Supremacy Score (0–1)', fontsize=10, fontfamily=FONT)
    ax.set_title(f'Top {top_n} Features by Physics Module',
                 fontsize=11, fontfamily=FONT)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.2, linestyle='--', axis='x')

    # Legend
    legend_handles = [
        mpatches.Patch(color=c, label=g)
        for g, c in GROUP_COLORS.items()
    ]
    legend_handles += [
        plt.Line2D([0], [0], marker='s', color='w',
                   markerfacecolor='#2C3E50', markersize=7,
                   label='RF Gini'),
        plt.Line2D([0], [0], marker='^', color='w',
                   markerfacecolor='#7F8C8D', markersize=7,
                   label='Mutual Info'),
    ]
    ax.legend(handles=legend_handles, fontsize=8, frameon=False,
              loc='lower right')

    # ── Right: Group-level stacked summary ────────────────────────────────
    ax2 = axes[1]
    group_totals = df.groupby('Group')['Supremacy_Score'].sum().reset_index()
    group_totals = group_totals.sort_values('Supremacy_Score', ascending=True)
    gcols  = [GROUP_COLORS.get(g, '#888') for g in group_totals['Group']]
    gbars  = ax2.barh(group_totals['Group'], group_totals['Supremacy_Score'],
                       color=gcols, edgecolor='white', linewidth=0.8,
                       height=0.55)
    for bar in gbars:
        ax2.text(bar.get_width() + 0.01,
                 bar.get_y() + bar.get_height()/2,
                 f'{bar.get_width():.3f}',
                 va='center', fontsize=9, fontfamily=FONT)

    ax2.set_xlabel('Total Supremacy', fontsize=10, fontfamily=FONT)
    ax2.set_title('By Physics Module', fontsize=11, fontfamily=FONT)
    ax2.spines[['top', 'right']].set_visible(False)
    ax2.grid(True, alpha=0.2, linestyle='--', axis='x')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_supremacy_heatmap(df: pd.DataFrame, output_path: str,
                            top_n: int = 40):
    """
    Heatmap showing Supremacy / RF / MI scores side-by-side for top features.
    """
    import seaborn as sns

    df_top = df.head(top_n).set_index('Feature')
    cols   = ['Supremacy_Score', 'RF_Gini', 'Mutual_Info']
    cols   = [c for c in cols if c in df_top.columns and
              df_top[c].notna().all()]
    heat_data = df_top[cols].astype(float)

    col_labels = {'Supremacy_Score': 'Supremacy',
                  'RF_Gini': 'RF Gini',
                  'Mutual_Info': 'Mutual Info'}
    heat_data.columns = [col_labels.get(c, c) for c in heat_data.columns]

    fig, ax = plt.subplots(figsize=(8, 14))
    sns.heatmap(heat_data, annot=True, fmt='.3f', cmap='YlOrRd',
                ax=ax, linewidths=0.4, linecolor='#f0f0f0',
                cbar_kws={'label': 'Normalised Score', 'shrink': 0.6},
                yticklabels=True)
    ax.set_title(f'Feature Supremacy Heatmap — Top {top_n}',
                 fontsize=12, fontfamily=FONT, fontweight='bold', pad=10)
    ax.tick_params(axis='y', labelsize=8)
    ax.tick_params(axis='x', labelsize=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
