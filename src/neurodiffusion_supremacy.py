"""
NeuroDiffusion-XAI: Supremacy Algorithm Layer
==============================================
Generates the NeuroDiffusion Signature Map (NDSM) — a fused physics intelligence
map combining all computational physics modalities into a single spatial
characterisation of tumor complexity.

NDSM(x,y) = w1·D̃(x,y) + w2·Ẽ(x,y) + w3·F̃(x,y)
           + w4·H̃(x,y) + w5·T̃(x,y) + w6·G̃(x,y)

Where all component maps are normalised to [0,1] before fusion.

Also computes:
  NeuroDiffusion Complexity Index (NDCI) — scalar per-image physics score
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import gaussian_filter, sobel
from skimage.feature import canny
from skimage import filters
import warnings
warnings.filterwarnings('ignore')

# Internal modules
from src.diffusion_physics import solve_diffusion_pde, compute_diffusion_coefficient
from src.fractal_analysis  import compute_lacunarity, box_counting_dimension
from src.entropy_engine    import local_entropy_map, _image_pdf, shannon_entropy
from src.topology_analysis import compute_persistence, betti_numbers


# ─── Style constants ─────────────────────────────────────────────────────────
CMAP_NDSM   = 'inferno'
CMAP_ENERGY = 'plasma'
CMAP_RISK   = 'RdYlGn_r'
FONT        = 'DejaVu Serif'
DPI         = 300

# NDSM fusion weights (physics-motivated)
WEIGHTS = dict(
    diffusion  = 0.20,   # w1 — reaction-diffusion response
    energy     = 0.20,   # w2 — diffusion energy field
    fractal    = 0.15,   # w3 — fractal boundary complexity
    entropy    = 0.20,   # w4 — local information entropy
    topology   = 0.15,   # w5 — topological persistence density
    gradient   = 0.10,   # w6 — gradient texture response
)


# ─── Normalisation helper ─────────────────────────────────────────────────────
def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-10:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


# ─── Component Map Generators ─────────────────────────────────────────────────
def _diffusion_map(image: np.ndarray) -> tuple:
    """Returns (D_field, E_field) both in [0,1]."""
    result  = solve_diffusion_pde(image)
    u_final = result['final']
    D_field = compute_diffusion_coefficient(u_final)
    gx = np.gradient(u_final, axis=1)
    gy = np.gradient(u_final, axis=0)
    E_field = 0.5 * (gx**2 + gy**2)
    return _norm01(u_final), _norm01(E_field), result


def _fractal_map(image: np.ndarray) -> np.ndarray:
    """Multiscale edge complexity map in [0,1]."""
    img_norm  = image.astype(np.float64) / 255.0
    # Multi-sigma Canny accumulation
    fmap = np.zeros_like(img_norm)
    for sigma, w in [(0.5, 0.3), (1.0, 0.4), (2.0, 0.2), (3.0, 0.1)]:
        edges = canny(img_norm, sigma=sigma).astype(np.float64)
        fmap += w * edges
    fmap = gaussian_filter(fmap, sigma=2.0)
    return _norm01(fmap)


def _entropy_map(image: np.ndarray) -> np.ndarray:
    """Local Shannon entropy map in [0,1]."""
    try:
        emap = local_entropy_map(image, window=9)
        return _norm01(emap)
    except Exception:
        return np.zeros(image.shape, dtype=np.float64)


def _topology_map(image: np.ndarray) -> np.ndarray:
    """
    Topology persistence density map.
    Approximated by: local variance of sublevel-set connected components,
    proxy for topological richness at each spatial location.
    """
    img_norm = image.astype(np.float64) / 255.0
    # Sliding-window local variance (proxy for topological activity)
    from scipy.ndimage import uniform_filter
    mean_sq = uniform_filter(img_norm ** 2, size=11)
    sq_mean = uniform_filter(img_norm, size=11) ** 2
    local_var = np.clip(mean_sq - sq_mean, 0, None)
    # Weight by gradient magnitude (high gradient = topological boundary)
    gx = sobel(img_norm, axis=1)
    gy = sobel(img_norm, axis=0)
    grad = np.sqrt(gx**2 + gy**2)
    tmap = local_var * (1.0 + grad)
    return _norm01(tmap)


def _gradient_texture_map(image: np.ndarray) -> np.ndarray:
    """Gradient magnitude texture response map in [0,1]."""
    img_norm = image.astype(np.float64) / 255.0
    gx = sobel(img_norm, axis=1)
    gy = sobel(img_norm, axis=0)
    gmap = np.sqrt(gx**2 + gy**2)
    gmap = gaussian_filter(gmap, sigma=1.5)
    return _norm01(gmap)


# ─── NDSM Core ────────────────────────────────────────────────────────────────
def compute_ndsm(image: np.ndarray,
                  weights: dict = None) -> dict:
    """
    Compute all component physics maps and fuse into NDSM.

    Returns dict with keys:
      ndsm, D_map, E_map, F_map, H_map, T_map, G_map,
      diffusion_result, weights
    """
    if weights is None:
        weights = WEIGHTS

    D_map, E_map, diff_result = _diffusion_map(image)
    F_map = _fractal_map(image)
    H_map = _entropy_map(image)
    T_map = _topology_map(image)
    G_map = _gradient_texture_map(image)

    w = weights
    NDSM = (w['diffusion'] * D_map  +
            w['energy']    * E_map  +
            w['fractal']   * F_map  +
            w['entropy']   * H_map  +
            w['topology']  * T_map  +
            w['gradient']  * G_map)
    NDSM = _norm01(NDSM)

    return {
        'ndsm':             NDSM,
        'D_map':            D_map,
        'E_map':            E_map,
        'F_map':            F_map,
        'H_map':            H_map,
        'T_map':            T_map,
        'G_map':            G_map,
        'diffusion_result': diff_result,
        'weights':          weights,
        'image':            image
    }


# ─── NDCI Scalar Score ────────────────────────────────────────────────────────
def compute_ndci(image: np.ndarray,
                  ndsm_result: dict = None) -> dict:
    """
    NeuroDiffusion Complexity Index (NDCI) — physics-grounded scalar score.

    NDCI = α·E_mean + β·D_f + γ·H_global + δ·Λ_mean + ε·ΣPersistence + ζ·σ_tex

    Returns dict of sub-scores and composite NDCI.
    """
    from src.fractal_analysis import extract_fractal_features
    from src.entropy_engine   import extract_entropy_features
    from src.topology_analysis import extract_topological_features

    if ndsm_result is None:
        ndsm_result = compute_ndsm(image)

    E_map   = ndsm_result['E_map']
    H_map   = ndsm_result['H_map']

    # Sub-components
    e_mean  = float(E_map.mean())

    # Fractal dimension (first feature)
    frac_f  = extract_fractal_features(image)
    D_f     = float(frac_f[0])                  # box-counting D_f
    lac_mean = float(frac_f[1:6].mean())         # lacunarity mean

    # Entropy
    p_img    = _image_pdf(image)
    H_global = float(shannon_entropy(p_img))

    # Topology persistence sum
    topo_f   = extract_topological_features(image)
    topo_sum = float(topo_f[16])                 # total_pers

    # Texture heterogeneity (std of NDSM)
    tex_std  = float(ndsm_result['ndsm'].std())

    # Weighted composite (normalised to [0, 10] scale)
    # Coefficients tuned for typical MRI value ranges
    NDCI_raw = (0.25 * min(e_mean * 100, 1.0)    +
                0.20 * min(D_f / 2.0, 1.0)       +
                0.20 * min(H_global / 8.0, 1.0)  +
                0.15 * min(lac_mean, 1.0)         +
                0.10 * min(topo_sum, 1.0)         +
                0.10 * min(tex_std * 2, 1.0))

    NDCI = round(float(NDCI_raw) * 10.0, 3)

    return {
        'NDCI':            NDCI,
        'diffusion_energy': round(e_mean, 5),
        'fractal_dim':     round(D_f, 4),
        'entropy_global':  round(H_global, 4),
        'lacunarity_mean': round(lac_mean, 4),
        'topo_persistence':round(topo_sum, 4),
        'texture_hetero':  round(tex_std, 4),
    }


# ─── Figure A: NDSM Map ───────────────────────────────────────────────────────
def plot_ndsm_map(ndsm_result: dict, output_path: str,
                   class_label: str = ''):
    """Six-panel: original + 5 component maps + NDSM fusion."""
    img    = ndsm_result['image']
    panels = [
        (img.astype(float)/255.,     'Preprocessed MRI',      'gray'),
        (ndsm_result['D_map'],       'Diffusion Field D(x,y)', CMAP_ENERGY),
        (ndsm_result['E_map'],       'Diffusion Energy E(x,y)', 'hot'),
        (ndsm_result['F_map'],       'Fractal Boundary F(x,y)', 'bone'),
        (ndsm_result['H_map'],       'Entropy Field H(x,y)',   'magma'),
        (ndsm_result['T_map'],       'Topology Map T(x,y)',    'viridis'),
        (ndsm_result['G_map'],       'Gradient Texture G(x,y)','cividis'),
        (ndsm_result['ndsm'],        'NDSM Fusion',            CMAP_NDSM),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(
        f'NeuroDiffusion Signature Map (NDSM) — {class_label}',
        fontsize=14, fontfamily=FONT, fontweight='bold', y=1.01
    )
    for ax, (data, title, cmap) in zip(axes.ravel(), panels):
        im = ax.imshow(data, cmap=cmap, aspect='equal',
                       interpolation='lanczos')
        ax.set_title(title, fontsize=9, fontfamily=FONT, pad=4)
        ax.axis('off')
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                          format='%.2f')
        cb.ax.tick_params(labelsize=7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── Figure B: Physics-Risk Overlay ──────────────────────────────────────────
def plot_risk_overlay(ndsm_result: dict, output_path: str,
                       class_label: str = ''):
    """MRI + NDSM alpha-blended overlay with high-response contours."""
    img  = ndsm_result['image'].astype(float) / 255.
    ndsm = ndsm_result['ndsm']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f'Physics-Risk Response Overlay — {class_label}',
        fontsize=13, fontfamily=FONT, fontweight='bold'
    )

    axes[0].imshow(img, cmap='gray', aspect='equal')
    axes[0].set_title('Preprocessed MRI', fontsize=10, fontfamily=FONT)
    axes[0].axis('off')

    axes[1].imshow(img, cmap='gray', aspect='equal')
    im = axes[1].imshow(ndsm, cmap=CMAP_NDSM, alpha=0.55,
                         aspect='equal', vmin=0, vmax=1)
    axes[1].set_title('NDSM Overlay', fontsize=10, fontfamily=FONT)
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04,
                 label='Physics Response', format='%.2f')

    # Contour highlighting high-response regions (top 30%)
    axes[2].imshow(img, cmap='gray', aspect='equal')
    threshold = np.percentile(ndsm, 70)
    axes[2].contourf(ndsm, levels=[threshold, ndsm.max()],
                      colors=['#FF4136'], alpha=0.45)
    axes[2].contour(ndsm, levels=[threshold],
                     colors=['#FF4136'], linewidths=0.8, alpha=0.9)
    axes[2].set_title('High-Response Region Contour\n(top 30% NDSM)',
                       fontsize=10, fontfamily=FONT)
    axes[2].axis('off')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── Figure C: Complexity Radar Chart ────────────────────────────────────────
def plot_complexity_radar(ndci_scores: dict, class_label: str,
                           output_path: str):
    """
    Radar chart showing sub-dimension scores of NDCI.
    """
    dims   = ['Diffusion\nEnergy', 'Fractal\nDimension',
              'Entropy', 'Lacunarity', 'Topology\nPersistence',
              'Texture\nHeterogeneity']
    keys   = ['diffusion_energy', 'fractal_dim', 'entropy_global',
              'lacunarity_mean', 'topo_persistence', 'texture_hetero']

    # Normalise each to 0-1 using approximate physiological ranges
    ranges = {
        'diffusion_energy': (0, 0.02),
        'fractal_dim':      (0, 2.0),
        'entropy_global':   (0, 8.0),
        'lacunarity_mean':  (0, 2.0),
        'topo_persistence': (0, 2.0),
        'texture_hetero':   (0, 0.5),
    }
    vals = []
    for k in keys:
        lo, hi = ranges[k]
        v = float(ndci_scores.get(k, 0))
        vals.append(np.clip((v - lo) / (hi - lo + 1e-10), 0, 1))

    N      = len(dims)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    vals_c = vals + vals[:1]
    angles_c = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7),
                            subplot_kw=dict(polar=True))
    ax.plot(angles_c, vals_c, linewidth=2.5, color='#C0392B', zorder=3)
    ax.fill(angles_c, vals_c, alpha=0.25, color='#C0392B')

    # Reference rings
    for r in [0.25, 0.50, 0.75, 1.0]:
        ax.plot(angles_c, [r]*(N+1), '--', linewidth=0.6,
                color='#AAAAAA', alpha=0.6, zorder=1)

    ax.set_xticks(angles)
    ax.set_xticklabels(dims, fontsize=10, fontfamily=FONT)
    ax.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'],
                        fontsize=7, color='#666666')
    ax.set_ylim(0, 1)
    ax.spines['polar'].set_visible(False)
    ax.set_title(
        f'Tumor Complexity Radar — {class_label}\nNDCI = {ndci_scores["NDCI"]:.3f}',
        fontsize=12, fontfamily=FONT, fontweight='bold', pad=18
    )
    ax.tick_params(axis='both', which='both', length=0)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── Figure D: Multi-Physics Fingerprint ─────────────────────────────────────
def plot_physics_fingerprint(ndsm_results_by_class: dict,
                               output_path: str):
    """
    Class-wise multi-physics fingerprint: stacked line profiles of NDSM
    along central row for each class.
    """
    colors = {
        'glioma':      '#C0392B',
        'meningioma':  '#2980B9',
        'notumor':     '#27AE60',
        'pituitary':   '#8E44AD',
    }

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        'Class-Wise Multi-Physics Fingerprint\n'
        'NeuroDiffusion Signature Map Profiles',
        fontsize=14, fontfamily=FONT, fontweight='bold'
    )
    map_keys  = ['D_map', 'E_map', 'F_map', 'H_map', 'T_map', 'ndsm']
    map_names = ['Diffusion D(x,y)', 'Energy E(x,y)', 'Fractal F(x,y)',
                 'Entropy H(x,y)', 'Topology T(x,y)', 'NDSM (Fused)']

    for ax, mkey, mname in zip(axes.ravel(), map_keys, map_names):
        for cls_name, res in ndsm_results_by_class.items():
            if res is None:
                continue
            mdata  = res[mkey]
            h      = mdata.shape[0]
            # Mean over middle 20% rows
            r0, r1 = int(h*0.4), int(h*0.6)
            profile = mdata[r0:r1, :].mean(axis=0)
            xs      = np.linspace(0, 1, len(profile))
            col     = colors.get(cls_name, '#333333')
            ax.plot(xs, profile, linewidth=1.8, color=col,
                    label=cls_name.capitalize(), alpha=0.9)

        ax.set_title(mname, fontsize=10, fontfamily=FONT)
        ax.set_xlabel('Normalised Position', fontsize=8, fontfamily=FONT)
        ax.set_ylabel('Intensity', fontsize=8, fontfamily=FONT)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(True, alpha=0.25, linestyle='--')
        ax.legend(fontsize=7, frameon=False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── Figure E: 3-D Surface Map ────────────────────────────────────────────────
def plot_3d_surface(ndsm_result: dict, output_path: str,
                     class_label: str = ''):
    """Publication-grade 3-D surface of NDSM."""
    ndsm = ndsm_result['ndsm']
    # Downsample for 3-D plot speed
    from skimage.transform import resize as sk_resize
    ndsm_ds = sk_resize(ndsm, (64, 64), anti_aliasing=True)
    h, w    = ndsm_ds.shape
    X, Y    = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))

    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(X, Y, ndsm_ds, cmap=CMAP_NDSM,
                            linewidth=0, antialiased=True,
                            alpha=0.92)
    fig.colorbar(surf, ax=ax, shrink=0.45, aspect=10,
                 label='NDSM Intensity', pad=0.12)

    ax.set_xlabel('X (normalised)', fontsize=9, fontfamily=FONT, labelpad=6)
    ax.set_ylabel('Y (normalised)', fontsize=9, fontfamily=FONT, labelpad=6)
    ax.set_zlabel('NDSM', fontsize=9, fontfamily=FONT, labelpad=6)
    ax.set_title(
        f'3-D Surface: NeuroDiffusion Signature Map — {class_label}',
        fontsize=11, fontfamily=FONT, fontweight='bold', pad=14
    )
    ax.view_init(elev=32, azim=-60)
    ax.tick_params(labelsize=7)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── Figure F: Graphical Abstract ─────────────────────────────────────────────
def plot_graphical_abstract(ndsm_results_by_class: dict,
                              output_path: str):
    """
    Niche manuscript graphical abstract:
    Row 1: MRI images  |  Row 2: NDSM maps  |  Row 3: Complexity radars
    """
    classes = [c for c in ['glioma', 'meningioma', 'pituitary', 'notumor']
               if c in ndsm_results_by_class and
               ndsm_results_by_class[c] is not None]
    n = len(classes)
    if n == 0:
        return

    fig = plt.figure(figsize=(5 * n, 15))
    gs  = fig.add_gridspec(3, n, hspace=0.45, wspace=0.3)
    fig.suptitle(
        'NeuroDiffusion-XAI: Physics-Informed Characterisation of Brain Tumor MRI\n'
        'Reaction-Diffusion · Fractal Geometry · Entropy Physics · Persistent Homology',
        fontsize=13, fontfamily=FONT, fontweight='bold', y=1.01
    )

    row_titles = ['Preprocessed MRI', 'NDSM (Physics Fusion)',
                  'Complexity Radar']

    for col, cls in enumerate(classes):
        res = ndsm_results_by_class[cls]

        # Row 0: MRI
        ax0 = fig.add_subplot(gs[0, col])
        ax0.imshow(res['image'], cmap='gray', aspect='equal')
        ax0.set_title(cls.capitalize(), fontsize=11, fontfamily=FONT,
                      fontweight='bold')
        ax0.axis('off')
        if col == 0:
            ax0.set_ylabel(row_titles[0], fontsize=10, fontfamily=FONT,
                           rotation=90, labelpad=6)

        # Row 1: NDSM
        ax1 = fig.add_subplot(gs[1, col])
        im  = ax1.imshow(res['ndsm'], cmap=CMAP_NDSM,
                          aspect='equal', vmin=0, vmax=1)
        ax1.axis('off')
        plt.colorbar(im, ax=ax1, fraction=0.05, pad=0.04, format='%.1f')
        if col == 0:
            ax1.set_ylabel(row_titles[1], fontsize=10, fontfamily=FONT,
                           rotation=90, labelpad=6)

    # Row 2: Radar charts (one per class)
    colors_radar = {'glioma': '#C0392B', 'meningioma': '#2980B9',
                    'pituitary': '#8E44AD', 'notumor': '#27AE60'}
    dims   = ['Diffusion', 'Fractal', 'Entropy',
              'Lacunarity', 'Topology', 'Texture']
    N      = len(dims)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()

    for col, cls in enumerate(classes):
        res  = ndsm_results_by_class[cls]
        ndci = res.get('ndci', {})
        keys  = ['diffusion_energy', 'fractal_dim', 'entropy_global',
                 'lacunarity_mean', 'topo_persistence', 'texture_hetero']
        ranges = [(0, 0.02), (0, 2.0), (0, 8.0),
                  (0, 2.0),  (0, 2.0), (0, 0.5)]
        vals = []
        for k, (lo, hi) in zip(keys, ranges):
            v = float(ndci.get(k, 0.3))
            vals.append(np.clip((v - lo) / (hi - lo + 1e-10), 0, 1))

        vals_c  = vals + vals[:1]
        angs_c  = angles + angles[:1]
        col_hex = colors_radar.get(cls, '#555555')

        ax2 = fig.add_subplot(gs[2, col], polar=True)
        ax2.plot(angs_c, vals_c, linewidth=2, color=col_hex)
        ax2.fill(angs_c, vals_c, alpha=0.22, color=col_hex)
        ax2.set_xticks(angles)
        ax2.set_xticklabels(dims, fontsize=7, fontfamily=FONT)
        ax2.set_yticks([0.5, 1.0])
        ax2.set_yticklabels(['', ''], fontsize=6)
        ax2.set_ylim(0, 1)
        ax2.spines['polar'].set_visible(False)
        ax2.tick_params(axis='both', length=0)
        ndci_val = ndci.get('NDCI', 0)
        ax2.set_title(f'NDCI = {ndci_val:.3f}',
                       fontsize=9, fontfamily=FONT, pad=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── NeuroDiffusion vs Generic CNN Diagram ────────────────────────────────────
def plot_vs_generic_ai(output_path: str):
    """
    Clean Elsevier-style schematic comparing NeuroDiffusion-XAI
    against generic black-box CNN approaches.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    fig.suptitle(
        'NeuroDiffusion-XAI vs. Generic CNN-Based MRI Classification\n'
        'Physics-Informed Interpretable Intelligence vs. Black-Box Prediction',
        fontsize=13, fontfamily=FONT, fontweight='bold', y=1.01
    )

    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')
        ax.set_facecolor('white')

    # ── LEFT: Generic CNN ──────────────────────────────────────────────────
    ax = axes[0]
    ax.set_title('Generic CNN Approach', fontsize=12, fontfamily=FONT,
                 fontweight='bold', color='#555555', pad=8)

    def _box(ax_, x, y, w, h, text, fc, ec='#333333', fs=9):
        from matplotlib.patches import FancyBboxPatch
        rect = FancyBboxPatch((x-w/2, y-h/2), w, h,
                               boxstyle='round,pad=0.12',
                               facecolor=fc, edgecolor=ec, linewidth=1.0)
        ax_.add_patch(rect)
        ax_.text(x, y, text, ha='center', va='center',
                 fontsize=fs, fontfamily=FONT, wrap=True,
                 multialignment='center')

    def _arrow(ax_, x1, y1, x2, y2):
        ax_.annotate('', xy=(x2,y2), xytext=(x1,y1),
                     arrowprops=dict(arrowstyle='->', color='#444444',
                                     lw=1.4))

    # CNN pipeline boxes
    _box(ax, 5, 9.0, 4.5, 0.8, 'Brain Tumor MRI Image', '#D6EAF8')
    _arrow(ax, 5, 8.6, 5, 8.0)
    _box(ax, 5, 7.6, 4.5, 0.8, 'Resize + Normalize', '#D6EAF8')
    _arrow(ax, 5, 7.2, 5, 6.6)
    _box(ax, 5, 6.2, 4.5, 0.8,
         'ResNet / EfficientNet\n(millions of parameters, GPU)', '#FADBD8',
         ec='#E74C3C')
    _arrow(ax, 5, 5.8, 5, 5.2)
    _box(ax, 5, 4.8, 4.5, 0.8,
         'Fully Connected Layer\n(black-box feature space)', '#FADBD8',
         ec='#E74C3C')
    _arrow(ax, 5, 4.4, 5, 3.8)
    _box(ax, 5, 3.4, 4.5, 0.8, 'Softmax Prediction', '#D5DBDB')
    _arrow(ax, 5, 3.0, 5, 2.3)

    # Limitations box
    from matplotlib.patches import FancyBboxPatch
    lim_rect = FancyBboxPatch((2.2, 0.5), 5.6, 1.6,
                               boxstyle='round,pad=0.1',
                               facecolor='#FDFEFE', edgecolor='#E74C3C',
                               linewidth=1.2, linestyle='--')
    ax.add_patch(lim_rect)
    ax.text(5, 1.9, 'Limitations:', ha='center', fontsize=9,
            fontfamily=FONT, fontweight='bold', color='#C0392B')
    for i, txt in enumerate(['✗  No physical grounding',
                              '✗  GPU-dependent, resource-heavy',
                              '✗  Uninterpretable latent features',
                              '✗  No mathematical identity']):
        ax.text(2.8, 1.55 - i*0.25, txt, ha='left', fontsize=8,
                fontfamily=FONT, color='#922B21')

    # ── RIGHT: NeuroDiffusion-XAI ──────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_title('NeuroDiffusion-XAI Framework', fontsize=12, fontfamily=FONT,
                  fontweight='bold', color='#1A5276', pad=8)

    _box(ax2, 5, 9.0, 4.5, 0.8, 'Brain Tumor MRI Image', '#D6EAF8')
    _arrow(ax2, 5, 8.6, 5, 8.05)
    _box(ax2, 5, 7.65, 4.5, 0.7,
         'Physics Preprocessing\n(CLAHE · Perona-Malik PDE · Skull Norm)',
         '#D5F5E3', ec='#1E8449')
    _arrow(ax2, 5, 7.3, 5, 6.8)

    # Five physics branches
    branch_data = [
        (1.3, 6.2, '∂u/∂t=D∇²u+R(u)\nDiffusion PDE', '#FDEBD0'),
        (3.2, 6.2, 'D_f · Λ(r)\nFractal Geom.', '#EBF5FB'),
        (5.0, 6.2, 'H · S_q · H_α\nEntropy', '#F4ECF7'),
        (6.8, 6.2, 'β₀,β₁\nPers. Homology', '#EAFAF1'),
        (8.7, 6.2, 'LBP · PSD\nTexture', '#FEF9E7'),
    ]
    for (bx, by, btxt, bfc) in branch_data:
        _box(ax2, bx, by, 1.65, 0.9, btxt, bfc, fs=7)
        _arrow(ax2, 5, 6.45, bx, 6.65)

    _arrow(ax2, 5, 5.75, 5, 5.15)
    _box(ax2, 5, 4.8, 5.0, 0.75,
         'Multi-Physics Feature Fusion  (119-D)\n'
         'NeuroDiffusion Signature Map (NDSM)',
         '#D5F5E3', ec='#1E8449')
    _arrow(ax2, 5, 4.43, 5, 3.83)
    _box(ax2, 5, 3.5, 4.5, 0.7,
         'Lightweight CPU Classifier\n(XGBoost · LightGBM · RF · SVM)',
         '#D6EAF8', ec='#1A5276')
    _arrow(ax2, 5, 3.15, 5, 2.55)
    _box(ax2, 5, 2.2, 4.5, 0.7,
         'SHAP Explainability\n(Physics-Level Attribution)',
         '#FDFEFE', ec='#8E44AD')
    _arrow(ax2, 5, 1.85, 5, 1.3)
    _box(ax2, 5, 1.0, 4.5, 0.6,
         'Explainable Diagnosis Report + NDCI Score',
         '#D5F5E3', ec='#1E8449')

    # Advantages box
    adv_rect = FancyBboxPatch((0.2, -0.15), 9.6, 0.45,
                               boxstyle='round,pad=0.06',
                               facecolor='#EAFAF1', edgecolor='#1E8449',
                               linewidth=1.0)
    ax2.add_patch(adv_rect)
    ax2.text(5, 0.08,
             '✓  Physics-grounded  ·  ✓  CPU-efficient  ·  '
             '✓  Fully interpretable  ·  ✓  Mathematical identity',
             ha='center', fontsize=8, fontfamily=FONT, color='#1E8449',
             fontweight='bold')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=DPI, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── Orchestration: all supremacy figures for one class ──────────────────────
def generate_class_supremacy(image: np.ndarray,
                               class_label: str,
                               output_dir: str) -> dict:
    """
    Compute NDSM + NDCI and generate all supremacy figures for one class.
    Returns {'ndsm_result': ..., 'ndci': ...}
    """
    os.makedirs(output_dir, exist_ok=True)
    safe = class_label.lower().replace(' ', '_')

    print(f"    Computing NDSM for: {class_label}")
    ndsm_result = compute_ndsm(image)
    ndci        = compute_ndci(image, ndsm_result)
    ndsm_result['ndci'] = ndci

    plot_ndsm_map(
        ndsm_result,
        os.path.join(output_dir, f'A_ndsm_{safe}.png'),
        class_label=class_label.capitalize()
    )
    plot_risk_overlay(
        ndsm_result,
        os.path.join(output_dir, f'B_risk_overlay_{safe}.png'),
        class_label=class_label.capitalize()
    )
    plot_complexity_radar(
        ndci, class_label.capitalize(),
        os.path.join(output_dir, f'C_radar_{safe}.png')
    )
    plot_3d_surface(
        ndsm_result,
        os.path.join(output_dir, f'E_3d_surface_{safe}.png'),
        class_label=class_label.capitalize()
    )

    return {'ndsm_result': ndsm_result, 'ndci': ndci}
