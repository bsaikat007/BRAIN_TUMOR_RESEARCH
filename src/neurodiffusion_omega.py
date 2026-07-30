"""
NeuroDiffusion-Ω: Self-Calibrating Multi-Physics Tumor Intelligence Engine
===========================================================================

Upgrades NeuroDiffusion-XAI with class-wise adaptive fusion weights learned
from cross-validated optimisation.

Core equation:
    Ω_c(x,y) = softmax_c [ α_D^c·D̃(x,y) + α_E^c·Ẽ(x,y) + α_F^c·F̃(x,y)
                          + α_H^c·H̃(x,y) + α_T^c·T̃(x,y) + α_G^c·G̃(x,y) ]

Where α^c are class-wise physics weights learned via cross-validated
logistic regression on the physics feature sub-vectors.

Outputs
-------
results/omega_class_weights.csv     — learned α per class per physics module
results/omega_sample_scores.csv     — per-sample Ω scalar scores
results/physics_consistency_scores.csv — PCS per sample

figures/omega_outputs/
    class_physics_fingerprints.png
    counterfactual_physics_ablation.png
    class_prototype_atlas.png
    omega_weight_heatmap.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from scipy.ndimage import gaussian_filter, sobel, uniform_filter
from scipy.special import softmax
from scipy.stats import entropy as scipy_entropy
from skimage.feature import canny
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.neurodiffusion_supremacy import (
    _norm01, _diffusion_map, _fractal_map, _entropy_map,
    _topology_map, _gradient_texture_map
)

FONT    = 'DejaVu Serif'
DPI     = 300
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_COLORS = {
    'glioma':     '#C0392B',
    'meningioma': '#2980B9',
    'notumor':    '#27AE60',
    'pituitary':  '#8E44AD',
}
PHYSICS_KEYS   = ['diffusion', 'energy', 'fractal', 'entropy',
                   'topology', 'gradient']
PHYSICS_LABELS = ['Diffusion D', 'Energy E', 'Fractal F',
                  'Entropy H', 'Topology T', 'Gradient G']
PHYSICS_COLORS = ['#C0392B', '#E67E22', '#2980B9',
                  '#8E44AD', '#27AE60', '#16A085']

# ─── Feature group slices in 119-D vector ─────────────────────────────────────
GROUP_SLICES = {
    'diffusion': slice(0,  24),
    'energy':    slice(0,  24),   # energy features overlap diffusion sub-vector
    'fractal':   slice(24, 44),
    'entropy':   slice(44, 74),
    'topology':  slice(74, 99),
    'gradient':  slice(99, 119),
}
# Dedicated sub-vector slices for weight learning (non-overlapping)
LEARN_SLICES = {
    'diffusion': slice(0,  24),
    'fractal':   slice(24, 44),
    'entropy':   slice(44, 74),
    'topology':  slice(74, 99),
    'gradient':  slice(99, 119),
}


# ═══════════════════════════════════════════════════════════════════════════════
# 1. CLASS-WISE ADAPTIVE WEIGHT LEARNING
# ═══════════════════════════════════════════════════════════════════════════════

def learn_class_weights(F_train: np.ndarray,
                         y_train: np.ndarray,
                         label_map: dict,
                         n_splits: int = 5,
                         random_state: int = 42) -> dict:
    """
    Learn class-wise physics fusion weights α^c via cross-validated
    logistic regression on each physics module sub-vector.

    For each class c and physics module m, α^c_m is the normalised
    L1-regularised regression coefficient magnitude averaged over CV folds.

    Returns
    -------
    class_weights : dict  {class_name: {module: weight (0-1)}}
    raw_df        : pd.DataFrame  (module × class matrix)
    """
    classes     = sorted(label_map.keys())
    n_classes   = len(classes)
    skf         = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=random_state)
    # Accumulate |coef| per (class, module)
    accum = {cls: {m: [] for m in LEARN_SLICES} for cls in classes}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(F_train, y_train)):
        X_tr, X_va = F_train[tr_idx], F_train[va_idx]
        y_tr        = y_train[tr_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)

        for m_name, m_slice in LEARN_SLICES.items():
            sub = X_tr_s[:, m_slice]
            if sub.shape[1] == 0:
                continue
            clf = LogisticRegression(
                C=1.0, solver='lbfgs', max_iter=500,
                class_weight='balanced',
                random_state=random_state
            )
            clf.fit(sub, y_tr)
            # coef_ shape: (n_classes, n_features_in_module)
            for ci, cls in enumerate(classes):
                mean_abs = float(np.abs(clf.coef_[ci]).mean())
                accum[cls][m_name].append(mean_abs)

    # Average over folds → raw importance per (class, module)
    raw = {}
    for cls in classes:
        raw[cls] = {}
        for m in LEARN_SLICES:
            vals = accum[cls][m]
            raw[cls][m] = float(np.mean(vals)) if vals else 1.0

    # Normalise per class using softmax so weights sum to 1
    class_weights = {}
    for cls in classes:
        vals_arr = np.array([raw[cls][m] for m in LEARN_SLICES])
        w_soft   = softmax(vals_arr * 5.0)   # temperature-sharpened softmax
        class_weights[label_map[cls]] = {
            m: float(w_soft[i]) for i, m in enumerate(LEARN_SLICES)
        }

    # Build DataFrame
    rows = []
    for cls in classes:
        cname = label_map[cls]
        row   = {'Class': cname}
        row.update(class_weights[cname])
        rows.append(row)
    weight_df = pd.DataFrame(rows)

    return class_weights, weight_df


# ═══════════════════════════════════════════════════════════════════════════════
# 2. COMPUTE COMPONENT MAPS FOR AN IMAGE
# ═══════════════════════════════════════════════════════════════════════════════

def compute_physics_maps(image: np.ndarray) -> dict:
    """
    Compute all 6 normalised component maps for one image.
    Returns dict with keys: diffusion, energy, fractal, entropy, topology, gradient
    """
    D_map, E_map, _ = _diffusion_map(image)
    return {
        'diffusion': D_map,
        'energy':    E_map,
        'fractal':   _fractal_map(image),
        'entropy':   _entropy_map(image),
        'topology':  _topology_map(image),
        'gradient':  _gradient_texture_map(image),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. OMEGA FIELD: TUMOR-SENSITIVE RESPONSE FIELD
# ═══════════════════════════════════════════════════════════════════════════════

def compute_omega_field(maps: dict,
                         weights: dict) -> np.ndarray:
    """
    Compute the class-specific Ω(x,y) tumor-sensitive response field.

        Ω(x,y) = Σ_m α_m · M̃_m(x,y),  then softmax-normalised to [0,1]

    Parameters
    ----------
    maps    : dict of normalised component maps
    weights : dict {module_name: weight}

    Returns
    -------
    omega : np.ndarray, shape (H, W), values in [0,1]
    """
    h, w   = next(iter(maps.values())).shape
    omega  = np.zeros((h, w), dtype=np.float64)
    for m, wt in weights.items():
        if m in maps:
            omega += wt * maps[m]
    # Softmax-like spatial normalisation preserving relative physics response
    omega_exp = np.exp(omega - omega.max())
    omega     = _norm01(omega_exp)
    return omega


# ═══════════════════════════════════════════════════════════════════════════════
# 4. PHYSICS CONSISTENCY SCORE (PCS)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_pcs(maps: dict) -> dict:
    """
    Physics Consistency Score — measures internal coherence of all physics
    modalities for a given image.

    Sub-scores (all in [0,1]):
      diffusion_smoothness   : 1 − normalised Laplacian energy of D map
      entropy_balance        : 1 − coefficient of variation of H map
      fractal_stability      : 1 − std(log-lacunarity proxy)
      topology_strength      : mean of T map (persistence density)
      gradient_coherence     : cosine similarity of gradient flow field

    PCS = mean of all sub-scores (0 = incoherent, 1 = fully consistent)
    """
    # Diffusion smoothness
    D       = maps['diffusion']
    lap_D   = np.abs(D - gaussian_filter(D, sigma=2.0)).mean()
    diff_sm = float(max(0.0, 1.0 - lap_D * 20.0))

    # Entropy balance (low CV = balanced)
    H       = maps['entropy']
    cv_H    = H.std() / (H.mean() + 1e-10)
    ent_bal = float(max(0.0, 1.0 - min(cv_H, 1.0)))

    # Fractal stability (proxy: coefficient of variation of fractal map)
    F       = maps['fractal']
    cv_F    = F.std() / (F.mean() + 1e-10)
    frac_st = float(max(0.0, 1.0 - min(cv_F / 2.0, 1.0)))

    # Topology persistence strength
    T        = maps['topology']
    topo_str = float(np.clip(T.mean() * 2.0, 0.0, 1.0))

    # Gradient coherence
    G        = maps['gradient']
    gx       = sobel(G, axis=1)
    gy       = sobel(G, axis=0)
    mag      = np.sqrt(gx**2 + gy**2) + 1e-10
    gx_n, gy_n = gx / mag, gy / mag
    # Coherence: mean dot product with spatially smoothed direction
    gx_sm  = gaussian_filter(gx_n, sigma=3.0)
    gy_sm  = gaussian_filter(gy_n, sigma=3.0)
    dot    = np.clip(gx_n * gx_sm + gy_n * gy_sm, -1, 1)
    grad_c = float(np.abs(dot).mean())

    pcs = float(np.mean([diff_sm, ent_bal, frac_st, topo_str, grad_c]))

    return {
        'PCS':                  round(pcs, 4),
        'diffusion_smoothness': round(diff_sm, 4),
        'entropy_balance':      round(ent_bal, 4),
        'fractal_stability':    round(frac_st, 4),
        'topology_strength':    round(topo_str, 4),
        'gradient_coherence':   round(grad_c, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. MULTI-SCALE TUMOR FINGERPRINT FIGURE
# ═══════════════════════════════════════════════════════════════════════════════

def plot_class_fingerprints(fingerprint_data: dict,
                              output_path: str):
    """
    5-axis violin / ridge plot showing per-class distribution of each physics
    modality across all training samples.

    fingerprint_data : {class_name: {module: [scalar_per_sample, ...]}}
    """
    modules  = ['energy', 'entropy', 'fractal', 'topology', 'gradient']
    mlabels  = ['Diffusion\nEnergy', 'Entropy\nDisorder',
                 'Fractal\nIrregularity', 'Topology\nPersistence',
                 'Texture\nHeterogeneity']
    classes  = [c for c in CLASSES if c in fingerprint_data]

    fig, axes = plt.subplots(1, len(modules), figsize=(18, 7),
                              sharey=False)
    fig.suptitle(
        'Multi-Scale Tumor Physics Fingerprint\n'
        'Class-Wise Distribution of Physics Modality Responses',
        fontsize=13, fontfamily=FONT, fontweight='bold', y=1.01
    )

    for ax_idx, (mod, mlabel) in enumerate(zip(modules, mlabels)):
        ax = axes[ax_idx]
        positions = []
        all_data  = []
        tick_lbls = []

        for ci, cls in enumerate(classes):
            vals = fingerprint_data.get(cls, {}).get(mod, [])
            if len(vals) == 0:
                continue
            all_data.append(np.array(vals, dtype=float))
            positions.append(ci)
            tick_lbls.append(cls.capitalize())

        if not all_data:
            ax.set_visible(False)
            continue

        vp = ax.violinplot(all_data, positions=positions,
                            showmedians=True, showextrema=True,
                            widths=0.7)

        for bi, body in enumerate(vp['bodies']):
            cls = classes[bi] if bi < len(classes) else 'unknown'
            body.set_facecolor(CLASS_COLORS.get(cls, '#888888'))
            body.set_edgecolor('#333333')
            body.set_alpha(0.72)
            body.set_linewidth(0.8)

        vp['cmedians'].set_color('#111111')
        vp['cmedians'].set_linewidth(2.0)
        for part in ['cbars', 'cmins', 'cmaxes']:
            if part in vp:
                vp[part].set_color('#555555')
                vp[part].set_linewidth(0.8)

        ax.set_xticks(positions)
        ax.set_xticklabels(tick_lbls, fontsize=8, fontfamily=FONT,
                            rotation=20, ha='right')
        ax.set_title(mlabel, fontsize=9, fontfamily=FONT, pad=6)
        ax.set_ylabel('Normalised Response', fontsize=8, fontfamily=FONT)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(True, alpha=0.2, linestyle='--', axis='y')

    # Legend
    legend_patches = [
        mpatches.Patch(facecolor=CLASS_COLORS.get(c, '#888'),
                       edgecolor='#333', label=c.capitalize())
        for c in classes
    ]
    fig.legend(handles=legend_patches, fontsize=9, frameon=False,
               loc='lower center', ncol=len(classes),
               bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. COUNTERFACTUAL PHYSICS ABLATION (VISUAL)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_counterfactual_ablation(image: np.ndarray,
                                   maps: dict,
                                   weights: dict,
                                   class_label: str,
                                   output_path: str):
    """
    Visual counterfactual: show Omega field with/without each physics module.
    Rows: one per ablation condition.
    Columns: original MRI | ablated Ω field | difference map
    """
    full_omega  = compute_omega_field(maps, weights)

    ablation_configs = [
        ('Full NeuroDiffusion-Ω',    None),
        ('Without Diffusion',         'diffusion'),
        ('Without Entropy',           'entropy'),
        ('Without Topology',          'topology'),
        ('Without Fractal Geometry',  'fractal'),
    ]

    n_rows = len(ablation_configs)
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 3.5 * n_rows))
    fig.suptitle(
        f'Counterfactual Physics Ablation — {class_label}\n'
        'Effect of Removing Each Physics Module from Ω(x,y)',
        fontsize=13, fontfamily=FONT, fontweight='bold', y=1.01
    )

    col_titles = ['Preprocessed MRI',
                  'Physics-Informed Saliency Ω(x,y)',
                  'Δ vs. Full Model']
    for j, ct in enumerate(col_titles):
        axes[0, j].set_title(ct, fontsize=10, fontfamily=FONT, pad=6)

    img_norm = image.astype(float) / 255.0

    for row_idx, (label, ablate_key) in enumerate(ablation_configs):
        ax_mri, ax_om, ax_diff = axes[row_idx]

        # Ablated maps
        if ablate_key is None:
            test_maps = maps
        else:
            test_maps = {k: (np.zeros_like(v) if k == ablate_key else v)
                         for k, v in maps.items()}

        omega_abl = compute_omega_field(test_maps, weights)
        diff_map  = np.abs(full_omega - omega_abl)

        # MRI
        ax_mri.imshow(img_norm, cmap='gray', aspect='equal')
        ax_mri.set_ylabel(label, fontsize=9, fontfamily=FONT,
                           rotation=90, labelpad=4)
        ax_mri.axis('off')

        # Omega
        im_om = ax_om.imshow(omega_abl, cmap='inferno',
                               aspect='equal', vmin=0, vmax=1)
        ax_om.axis('off')
        plt.colorbar(im_om, ax=ax_om, fraction=0.046, pad=0.04,
                     format='%.2f')

        # Difference
        vmax_diff = max(diff_map.max(), 0.01)
        im_df = ax_diff.imshow(diff_map, cmap='RdYlBu_r',
                                aspect='equal', vmin=0, vmax=vmax_diff)
        ax_diff.axis('off')
        plt.colorbar(im_df, ax=ax_diff, fraction=0.046, pad=0.04,
                     format='%.3f')

        # Ablation impact scalar
        impact = float(diff_map.mean())
        ax_diff.text(0.97, 0.03, f'Δ̄={impact:.4f}',
                     transform=ax_diff.transAxes, ha='right', va='bottom',
                     fontsize=8, fontfamily=FONT, color='#1A1A1A',
                     bbox=dict(boxstyle='round,pad=0.2', fc='white',
                               ec='#999999', alpha=0.85))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. CLASS PROTOTYPE ATLAS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_class_prototype(images: np.ndarray,
                              maps_list: list,
                              weights: dict) -> dict:
    """
    Average MRI + average component maps + average Ω field for a class.
    maps_list : list of dicts, one per image
    """
    avg_mri  = np.mean(images, axis=0)
    avg_maps = {}
    for key in PHYSICS_KEYS:
        stack = np.stack([m[key] for m in maps_list if key in m], axis=0)
        avg_maps[key] = stack.mean(axis=0)

    avg_omega = compute_omega_field(avg_maps, weights)
    return {'mri': avg_mri, 'maps': avg_maps, 'omega': avg_omega}


def plot_class_prototype_atlas(prototypes: dict, output_path: str):
    """
    6-column atlas per class:
    (1) Avg MRI  (2) Avg TRF/Ω  (3) Avg Diffusion Energy
    (4) Avg Entropy  (5) Avg Topology  (6) Avg Ω overlay on MRI
    """
    classes = [c for c in CLASSES if c in prototypes]
    n_cls   = len(classes)
    n_cols  = 6
    col_titles = [
        'Avg Preprocessed\nMRI',
        'Avg Tumor-Sensitive\nResponse Field Ω',
        'Avg Diffusion\nEnergy E(x,y)',
        'Avg Entropy\nField H(x,y)',
        'Avg Topology\nDensity T(x,y)',
        'Ω Overlay on\nAvg MRI'
    ]
    cmaps = ['gray', 'inferno', 'plasma', 'magma', 'viridis', None]

    fig, axes = plt.subplots(n_cls, n_cols,
                              figsize=(4.5 * n_cols, 4.5 * n_cls))
    if n_cls == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle(
        'NeuroDiffusion-Ω: Class Prototype Physics Atlas\n'
        'Average Physics Response Fields Across All Training Samples',
        fontsize=14, fontfamily=FONT, fontweight='bold', y=1.01
    )

    for ri, cls in enumerate(classes):
        proto = prototypes[cls]
        mri   = proto['mri'].astype(float) / 255.0
        maps  = proto['maps']
        omega = proto['omega']

        panel_data = [
            (mri,              'gray',     None),
            (omega,            'inferno',  (0, 1)),
            (maps.get('energy',   omega), 'plasma',  None),
            (maps.get('entropy',  omega), 'magma',   None),
            (maps.get('topology', omega), 'viridis', None),
            (None,              None,      None),   # overlay — handled below
        ]

        for ci in range(n_cols):
            ax = axes[ri, ci]
            if ci == 0:
                ax.set_ylabel(cls.capitalize(), fontsize=11,
                              fontfamily=FONT, fontweight='bold',
                              rotation=90, labelpad=6)
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=9,
                              fontfamily=FONT, pad=5)

            if ci < 5:
                data, cmap, vrange = panel_data[ci]
                vmin = vrange[0] if vrange else None
                vmax = vrange[1] if vrange else None
                im = ax.imshow(data, cmap=cmap, aspect='equal',
                                interpolation='lanczos',
                                vmin=vmin, vmax=vmax)
                cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                                   format='%.2f')
                cb.ax.tick_params(labelsize=6)
            else:
                # Overlay: MRI + Ω alpha blend
                ax.imshow(mri, cmap='gray', aspect='equal')
                im = ax.imshow(omega, cmap='inferno', alpha=0.52,
                                aspect='equal', vmin=0, vmax=1)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                             format='%.2f')

            ax.axis('off')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. OMEGA WEIGHT HEATMAP
# ═══════════════════════════════════════════════════════════════════════════════

def plot_omega_weight_heatmap(weight_df: pd.DataFrame,
                                output_path: str):
    """
    Heatmap of learned α^c weights: classes × physics modules.
    Annotated with softmax weight values.
    """
    import seaborn as sns

    cols  = [c for c in LEARN_SLICES.keys() if c in weight_df.columns]
    df_hm = weight_df.set_index('Class')[cols].astype(float)
    df_hm.columns = [c.capitalize() for c in df_hm.columns]

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(df_hm, annot=True, fmt='.4f', cmap='YlOrRd', ax=ax,
                linewidths=0.5, linecolor='#e0e0e0',
                cbar_kws={'label': 'Softmax Weight α', 'shrink': 0.8},
                vmin=0, vmax=df_hm.values.max())

    ax.set_title(
        'NeuroDiffusion-Ω: Learned Class-Wise Physics Fusion Weights\n'
        'α^c = softmax(CV-optimised logistic regression coefficients)',
        fontsize=12, fontfamily=FONT, fontweight='bold', pad=10
    )
    ax.set_xlabel('Physics Module', fontsize=11, fontfamily=FONT)
    ax.set_ylabel('Tumor Class', fontsize=11, fontfamily=FONT)
    ax.tick_params(axis='both', labelsize=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 9. OMEGA SAMPLE SCORES
# ═══════════════════════════════════════════════════════════════════════════════

def compute_omega_sample_scores(images: np.ndarray,
                                  labels: np.ndarray,
                                  label_map: dict,
                                  class_weights: dict) -> pd.DataFrame:
    """
    Compute per-sample Ω scalar scores and PCS for a batch of images.
    Uses the class-specific weights for the true label of each sample.
    """
    rows = []
    n = len(images)
    print(f"  Computing Ω sample scores ({n} images)...")
    for i in range(n):
        cls_name = label_map.get(int(labels[i]), 'unknown')
        weights  = class_weights.get(cls_name,
                   {m: 1.0/len(LEARN_SLICES) for m in LEARN_SLICES})
        maps     = compute_physics_maps(images[i])
        omega    = compute_omega_field(maps, weights)
        pcs      = compute_pcs(maps)

        rows.append({
            'sample_idx':    i,
            'class':         cls_name,
            'omega_mean':    round(float(omega.mean()), 5),
            'omega_max':     round(float(omega.max()),  5),
            'omega_std':     round(float(omega.std()),  5),
            'omega_top10':   round(float(np.percentile(omega, 90)), 5),
            **pcs
        })
        if (i + 1) % 20 == 0:
            print(f"    {i+1}/{n} done")

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# 10. BATCH MAP EXTRACTION (for prototypes + fingerprints)
# ═══════════════════════════════════════════════════════════════════════════════

def extract_batch_maps(images: np.ndarray,
                        labels: np.ndarray,
                        label_map: dict,
                        max_per_class: int = 20) -> dict:
    """
    Extract physics maps for up to max_per_class images per class.
    Returns {class_name: {'images': [...], 'maps': [...], 'scalars': {mod: []}}}
    """
    classes  = sorted(label_map.keys())
    result   = {label_map[c]: {'images': [], 'maps': [],
                'scalars': {m: [] for m in PHYSICS_KEYS}}
                for c in classes}

    for cls in classes:
        cls_name = label_map[cls]
        idxs     = np.where(labels == cls)[0][:max_per_class]
        print(f"    Extracting maps: {cls_name} ({len(idxs)} samples)")
        for idx in idxs:
            img  = images[idx]
            maps = compute_physics_maps(img)
            result[cls_name]['images'].append(img)
            result[cls_name]['maps'].append(maps)
            for m in PHYSICS_KEYS:
                if m in maps:
                    result[cls_name]['scalars'][m].append(
                        float(maps[m].mean()))

    return result
