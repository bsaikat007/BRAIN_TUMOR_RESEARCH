"""
NeuroDiffusion-XAI: Publication-Grade Figure Generator
Elsevier-style scientific figures at 300 DPI.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import os
import warnings
warnings.filterwarnings('ignore')


# ─── Style Setup ─────────────────────────────────────────────────────────────
def set_publication_style():
    plt.rcParams.update({
        'font.family':      'DejaVu Serif',
        'font.size':        10,
        'axes.titlesize':   12,
        'axes.labelsize':   10,
        'xtick.labelsize':  9,
        'ytick.labelsize':  9,
        'legend.fontsize':  9,
        'figure.dpi':       150,
        'axes.spines.top':  False,
        'axes.spines.right':False,
        'axes.grid':        True,
        'grid.alpha':       0.3,
        'grid.linestyle':   '--',
    })


set_publication_style()


# ─── Framework Architecture Diagram ──────────────────────────────────────────
def plot_framework_architecture(output_path: str):
    """
    Generate the NeuroDiffusion-XAI framework architecture diagram.
    """
    fig, ax = plt.subplots(figsize=(18, 10))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    # Color palette
    clr = {
        'input':    '#AED9E0',
        'preproc':  '#B8F0C1',
        'physics':  '#FFD6A5',
        'fractal':  '#FFADAD',
        'entropy':  '#D4A5FF',
        'topo':     '#A5C4FF',
        'texture':  '#FFF0A5',
        'fusion':   '#B5EAD7',
        'clf':      '#E2B4BD',
        'xai':      '#C7CEEA',
        'output':   '#F0E6FF',
        'arrow':    '#555555'
    }

    def draw_box(x, y, w, h, label, sublabel, color, fontsize=9):
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                               boxstyle="round,pad=0.1",
                               facecolor=color, edgecolor='#444444',
                               linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x, y + 0.1, label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold',
                fontfamily='DejaVu Serif')
        if sublabel:
            ax.text(x, y - 0.3, sublabel, ha='center', va='center',
                    fontsize=7, color='#333333', fontfamily='DejaVu Serif',
                    style='italic')

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=clr['arrow'],
                                    lw=1.5, connectionstyle='arc3,rad=0.0'))

    # ── Row 1: Input ──
    draw_box(9, 9.2, 3.5, 0.9, 'Brain Tumor MRI Dataset',
             'Kaggle (Glioma | Meningioma | Pituitary | No Tumor)',
             clr['input'], fontsize=10)

    # ── Row 2: Preprocessing ──
    draw_box(9, 7.8, 4.0, 0.9, 'Preprocessing Module',
             'CLAHE · Anisotropic Diffusion · Skull Normalisation',
             clr['preproc'])
    draw_arrow(9, 8.75, 9, 8.25)

    # ── Row 3: Feature Extraction (5 branches) ──
    modules = [
        (2.5, 'Reaction-\nDiffusion PDE', '∂u/∂t = D∇²u+R(u)', clr['physics']),
        (5.5, 'Fractal\nGeometry', 'D_f · Lacunarity\nBoundary Irreg.', clr['fractal']),
        (9.0, 'Entropy\nPhysics', 'Shannon·Rényi\nTsallis·Wavelet', clr['entropy']),
        (12.5, 'Persistent\nHomology', 'β₀·β₁·Barcodes\nPersistence Dgm', clr['topo']),
        (15.5, 'Statistical\nTexture', 'LBP·GLCM proxy\nPSD·Gradient', clr['texture']),
    ]
    for (x, lbl, sub, col) in modules:
        draw_box(x, 6.2, 2.6, 1.3, lbl, sub, col)
        draw_arrow(9, 7.35, x, 6.85)

    # ── Row 4: Feature Fusion ──
    draw_box(9, 4.7, 5.0, 0.9,
             'Multi-Physics Feature Fusion',
             'Concatenation · Robust Scaling · 119-D Vector',
             clr['fusion'])
    for (x, *_) in modules:
        draw_arrow(x, 5.55, 9, 5.15)

    # ── Row 5: Classifiers ──
    clfs = [
        (4.5, 'Random\nForest', clr['clf']),
        (7.5, 'XGBoost', clr['clf']),
        (10.5, 'LightGBM', clr['clf']),
        (13.5, 'SVM (RBF)', clr['clf']),
    ]
    for (x, lbl, col) in clfs:
        draw_box(x, 3.3, 2.3, 0.9, lbl, 'CPU-only', col)
        draw_arrow(9, 4.25, x, 3.75)

    # ── Row 6: XAI ──
    draw_box(9, 1.9, 4.5, 0.9,
             'Explainability (SHAP)',
             'Global · Local · Group Attribution',
             clr['xai'])
    for (x, *_) in clfs:
        draw_arrow(x, 2.85, 9, 2.35)

    # ── Row 7: Output ──
    draw_box(9, 0.7, 5.5, 0.9,
             'Classification + Diagnosis Report',
             'Accuracy · AUC · Confusion Matrix · Feature Ranking',
             clr['output'], fontsize=10)
    draw_arrow(9, 1.45, 9, 1.15)

    ax.set_title('NeuroDiffusion-XAI: Physics-Informed Fractal Diffusion\n'
                 'Intelligence Framework for Brain Tumor MRI Classification',
                 fontsize=14, fontfamily='DejaVu Serif', fontweight='bold',
                 pad=10)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── Multi-Class Confusion Matrix ────────────────────────────────────────────
def plot_final_confusion_matrix(cm: np.ndarray, label_map: dict,
                                 output_path: str, model_name: str = ''):
    """Clean publication confusion matrix."""
    import seaborn as sns
    classes  = [label_map[k].capitalize() for k in sorted(label_map.keys())]
    cm_norm  = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', ax=ax,
                xticklabels=classes, yticklabels=classes,
                linewidths=0.5, linecolor='#e8e8e8',
                cbar_kws={'label': 'Proportion', 'shrink': 0.85},
                vmin=0, vmax=1)
    ax.set_xlabel('Predicted Class', fontsize=11, fontfamily='DejaVu Serif',
                  labelpad=8)
    ax.set_ylabel('True Class', fontsize=11, fontfamily='DejaVu Serif',
                  labelpad=8)
    ax.set_title(f'Normalised Confusion Matrix — {model_name}',
                 fontsize=12, fontfamily='DejaVu Serif', fontweight='bold',
                 pad=10)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── Multi-Physics Feature Summary ───────────────────────────────────────────
def plot_feature_group_summary(group_sizes: dict, output_path: str):
    """Donut chart showing feature counts per physics module."""
    labels = list(group_sizes.keys())
    sizes  = list(group_sizes.values())
    colors = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A', '#6A4C93']

    fig, ax = plt.subplots(figsize=(8, 7))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=None,
        colors=colors,
        autopct='%1.0f%%',
        startangle=90,
        wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2),
        pctdistance=0.75,
        textprops={'fontsize': 11, 'fontfamily': 'DejaVu Serif'}
    )
    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')

    ax.legend(wedges,
              [f'{l}  ({s} features)' for l, s in zip(labels, sizes)],
              loc='center left', bbox_to_anchor=(0.85, 0.5),
              fontsize=9, title='Feature Module',
              title_fontsize=9, frameon=False)
    ax.set_title('NeuroDiffusion-XAI Feature Space Decomposition\n'
                 f'Total: {sum(sizes)} Physics-Informed Features',
                 fontsize=12, fontfamily='DejaVu Serif', fontweight='bold',
                 pad=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
