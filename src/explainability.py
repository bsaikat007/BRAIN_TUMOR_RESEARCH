"""
NeuroDiffusion-XAI: Explainability Module
SHAP-based global and local explanations, feature attribution maps,
contribution rankings per physics module.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

from src.feature_fusion import (
    ALL_FEATURE_NAMES, DIFFUSION_FEATURE_NAMES, FRACTAL_FEATURE_NAMES,
    ENTROPY_FEATURE_NAMES, TOPO_FEATURE_NAMES, TEXTURE_FEATURE_NAMES,
    feature_group_map
)


# ─── SHAP Explainer Factory ───────────────────────────────────────────────────
def build_shap_explainer(model, F_train: np.ndarray,
                          model_name: str = '') -> object:
    """
    Choose appropriate SHAP explainer based on model type.
    Tree-based → TreeExplainer, else → KernelExplainer with sample.
    """
    if not HAS_SHAP:
        print("  [WARN] SHAP not installed; skipping explainability.")
        return None

    model_name_lower = model_name.lower()
    try:
        if any(k in model_name_lower for k in ['forest', 'xgboost', 'lightgbm',
                                                 'xgb', 'lgbm', 'gbm']):
            explainer = shap.TreeExplainer(model)
        else:
            # KernelExplainer is O(n_background × n_explain) — keep small
            background = shap.sample(F_train, min(30, len(F_train)))
            explainer  = shap.KernelExplainer(
                model.predict_proba, background
            )
        return explainer
    except Exception as e:
        print(f"  [WARN] SHAP explainer failed ({e}); using KernelExplainer.")
        try:
            background = shap.sample(F_train, min(50, len(F_train)))
            return shap.KernelExplainer(model.predict_proba, background)
        except Exception:
            return None


# ─── Compute SHAP Values ──────────────────────────────────────────────────────
def compute_shap_values(explainer, F: np.ndarray,
                         max_samples: int = 60) -> object:
    """
    Compute SHAP values. Subsample if dataset is large.
    Returns raw shap_values object.
    """
    if explainer is None:
        return None

    X_explain = F[:max_samples] if len(F) > max_samples else F

    try:
        shap_values = explainer.shap_values(X_explain)
        return shap_values
    except Exception as e:
        print(f"  [WARN] SHAP computation failed: {e}")
        return None


# ─── Feature Importance from SHAP ────────────────────────────────────────────
def shap_global_importance(shap_values, n_classes: int = 4) -> np.ndarray:
    """
    Compute mean |SHAP| over all classes and samples → global importance.
    Returns 1-D array of shape (n_features,).
    Handles: list-of-2D, 3D array, 2D array.
    """
    if shap_values is None:
        return None

    try:
        if isinstance(shap_values, list):
            # Multi-class: list of 2D arrays (n_samples, n_features)
            abs_means = [np.abs(np.array(sv)).mean(axis=0) for sv in shap_values]
            result = np.mean(abs_means, axis=0)
        else:
            sv = np.array(shap_values)
            if sv.ndim == 3:
                # (n_samples, n_features, n_classes)
                result = np.abs(sv).mean(axis=(0, 2))
            elif sv.ndim == 2:
                result = np.abs(sv).mean(axis=0)
            else:
                result = np.abs(sv)
        return result.ravel()
    except Exception as e:
        print(f"  [WARN] SHAP global importance failed: {e}")
        return None


# ─── Group-Level Importance ───────────────────────────────────────────────────
def group_shap_importance(global_importance: np.ndarray,
                           feature_names: list) -> pd.DataFrame:
    """
    Aggregate per-feature SHAP importance to feature group level.
    Returns DataFrame with columns [group, total_shap, mean_shap, count].
    """
    group_map = feature_group_map()
    rows = []
    for i, name in enumerate(feature_names):
        grp = group_map.get(name, 'Unknown')
        rows.append({'feature': name, 'group': grp,
                     'importance': float(global_importance[i])})

    df = pd.DataFrame(rows)
    group_df = df.groupby('group')['importance'].agg(
        total_shap='sum', mean_shap='mean', count='count'
    ).reset_index()
    group_df = group_df.sort_values('total_shap', ascending=False)
    return group_df


# ─── Visualizations ───────────────────────────────────────────────────────────
def plot_shap_summary(shap_values, F: np.ndarray,
                       feature_names: list, output_path: str,
                       title: str = '', max_display: int = 25):
    """SHAP beeswarm / dot summary plot."""
    if not HAS_SHAP or shap_values is None:
        _fallback_importance_plot(F, feature_names, output_path, title)
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        if isinstance(shap_values, list):
            sv_plot = shap_values[0]
        else:
            sv_plot = shap_values

        X_plot = F[:sv_plot.shape[0]]
        fig, ax = plt.subplots(figsize=(10, 8))

        shap.summary_plot(
            sv_plot, X_plot,
            feature_names=feature_names,
            max_display=max_display,
            show=False,
            plot_type='dot'
        )
        plt.title(f'SHAP Summary Plot — {title}',
                  fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close('all')
        print(f"  Saved: {output_path}")
    except Exception as e:
        print(f"  [WARN] SHAP summary plot failed ({e}); using fallback.")
        _fallback_importance_plot(F, feature_names, output_path, title)


def plot_shap_bar(global_importance: np.ndarray, feature_names: list,
                   output_path: str, title: str = '', top_n: int = 25):
    """Bar chart of global SHAP importances."""
    if global_importance is None:
        return

    gi = np.array(global_importance).ravel()
    # Align lengths
    n_align = min(len(gi), len(feature_names))
    gi = gi[:n_align]
    feat_names_aligned = feature_names[:n_align]
    top_n = min(top_n, n_align)
    idx    = np.argsort(gi)[-top_n:]
    names  = [feat_names_aligned[int(i)] for i in idx]
    values = gi[idx]

    group_map = feature_group_map()
    group_colors = {
        'Diffusion': '#E63946', 'Fractal': '#457B9D',
        'Entropy':   '#2A9D8F', 'Topology': '#E9C46A',
        'Texture':   '#6A4C93', 'Unknown': '#888888'
    }
    bar_colors = [group_colors.get(group_map.get(n, 'Unknown'), '#888888')
                  for n in names]

    fig, ax = plt.subplots(figsize=(10, 9))
    bars = ax.barh(range(len(names)), values, color=bar_colors,
                   edgecolor='white', linewidth=0.8, height=0.7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8, fontfamily='DejaVu Serif')
    ax.set_xlabel('Mean |SHAP value|', fontsize=10, fontfamily='DejaVu Serif')
    ax.set_title(f'Global Feature Importance (SHAP) — {title}',
                 fontsize=12, fontfamily='DejaVu Serif', fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle='--', axis='x')

    # Legend for groups
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=g)
                       for g, c in group_colors.items() if g != 'Unknown']
    ax.legend(handles=legend_elements, fontsize=8,
              title='Feature Group', title_fontsize=8,
              loc='lower right')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_group_importance(group_df: pd.DataFrame, output_path: str,
                           title: str = ''):
    """Stacked/donut chart of SHAP importance per feature group."""
    if group_df is None or len(group_df) == 0:
        return

    colors = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A', '#6A4C93']
    groups = group_df['group'].tolist()
    totals = group_df['total_shap'].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'Feature Group Contribution (SHAP) — {title}',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')

    # Bar chart
    x_pos = np.arange(len(groups))
    axes[0].bar(x_pos, totals, color=colors[:len(groups)],
                edgecolor='white', linewidth=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(groups, fontsize=10, fontfamily='DejaVu Serif',
                             rotation=15)
    axes[0].set_ylabel('Total |SHAP|', fontsize=10, fontfamily='DejaVu Serif')
    axes[0].set_title('Absolute Contribution by Group',
                      fontsize=11, fontfamily='DejaVu Serif')
    axes[0].spines[['top', 'right']].set_visible(False)
    axes[0].grid(True, alpha=0.3, linestyle='--', axis='y')

    # Pie chart
    pct = [t / (sum(totals) + 1e-10) * 100 for t in totals]
    wedge_props = dict(width=0.5, edgecolor='white', linewidth=2)
    axes[1].pie(pct, labels=[f'{g}\n({p:.1f}%)' for g, p in zip(groups, pct)],
                colors=colors[:len(groups)],
                autopct='', startangle=90,
                wedgeprops=wedge_props, textprops={'fontsize': 9})
    axes[1].set_title('Proportional Contribution',
                      fontsize=11, fontfamily='DejaVu Serif')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_waterfall(shap_values, F: np.ndarray, feature_names: list,
                    sample_idx: int, output_path: str,
                    label_map: dict = None, true_class: int = None):
    """Local SHAP waterfall for a single sample."""
    if not HAS_SHAP or shap_values is None:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        cls_idx = true_class if true_class is not None else 0
        if isinstance(shap_values, list):
            sv = shap_values[min(cls_idx, len(shap_values) - 1)]
        else:
            sv = shap_values

        if sample_idx >= sv.shape[0]:
            sample_idx = 0

        sample_sv = sv[sample_idx]
        # Handle 2D (n_features, n_classes) from TreeExplainer multi-output
        if sample_sv.ndim > 1:
            sample_sv = sample_sv[:, min(cls_idx, sample_sv.shape[1] - 1)]
        exp_obj = shap.Explanation(
            values=sample_sv,
            base_values=0.0,
            data=F[sample_idx],
            feature_names=feature_names
        )
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.waterfall_plot(exp_obj, max_display=20, show=False)
        plt.title(f'Local SHAP Explanation (sample {sample_idx})',
                  fontsize=12, fontfamily='DejaVu Serif', fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close('all')
        print(f"  Saved: {output_path}")
    except Exception as e:
        print(f"  [WARN] Waterfall plot failed: {e}")


# ─── Fallback (no SHAP) ───────────────────────────────────────────────────────
def _fallback_importance_plot(F: np.ndarray, feature_names: list,
                               output_path: str, title: str = ''):
    """Simple variance-based feature importance bar chart."""
    variances = np.var(F, axis=0)
    top_n = min(25, len(variances))
    idx   = np.argsort(variances)[-top_n:]
    names = [feature_names[int(i)] for i in idx]
    vals  = variances[idx]

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(range(len(names)), vals, color='#3D5A80',
            edgecolor='white', linewidth=0.8, height=0.7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('Variance', fontsize=10)
    ax.set_title(f'Feature Variance (SHAP fallback) — {title}',
                 fontsize=12, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle='--', axis='x')
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved (fallback): {output_path}")
