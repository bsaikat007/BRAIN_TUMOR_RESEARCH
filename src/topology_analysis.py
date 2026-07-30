"""
NeuroDiffusion-XAI: Topological Data Analysis Module
Persistent homology, Betti numbers, persistence diagrams, barcode plots.
Uses Gudhi (primary) with Ripser as fallback.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')


# ─── Backend Detection ────────────────────────────────────────────────────────
def _get_tda_backend():
    """Try Gudhi first, then Ripser."""
    try:
        import gudhi
        return 'gudhi'
    except ImportError:
        pass
    try:
        import ripser
        return 'ripser'
    except ImportError:
        pass
    return None


# ─── Cubical Complex via Gudhi ────────────────────────────────────────────────
def _compute_gudhi_persistence(image: np.ndarray) -> dict:
    """
    Compute persistent homology using Gudhi CubicalComplex
    on the 2-D image as a filtration function.
    """
    import gudhi

    img_norm = image.astype(np.float64) / 255.0
    cc = gudhi.CubicalComplex(
        dimensions=list(img_norm.shape),
        top_dimensional_cells=img_norm.ravel().tolist()
    )
    cc.compute_persistence()

    dgms = {}
    for dim in [0, 1]:
        pairs = cc.persistence_intervals_in_dimension(dim)
        if len(pairs) > 0:
            dgms[dim] = np.array(pairs)
        else:
            dgms[dim] = np.empty((0, 2))

    return dgms


# ─── Point-Cloud Persistence via Ripser ──────────────────────────────────────
def _compute_ripser_persistence(image: np.ndarray,
                                  max_points: int = 300,
                                  random_state: int = 42) -> dict:
    """
    Sub-sample image as point cloud, compute Vietoris-Rips persistence.
    """
    import ripser

    img_norm = image.astype(np.float64) / 255.0
    threshold = img_norm.mean()
    points_y, points_x = np.where(img_norm > threshold)
    pts = np.column_stack([points_x, points_y]).astype(np.float64)
    if len(pts) == 0:
        return {0: np.empty((0, 2)), 1: np.empty((0, 2))}

    if len(pts) > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(pts), max_points, replace=False)
        pts = pts[idx]

    # Normalise
    pts -= pts.mean(axis=0)
    scale = pts.std() + 1e-10
    pts  /= scale

    result = ripser.ripser(pts, maxdim=1)
    dgms = {}
    for dim, dgm in enumerate(result['dgms']):
        finite_mask = np.isfinite(dgm).all(axis=1)
        dgms[dim] = dgm[finite_mask]

    return dgms


# ─── Unified Persistence Computation ─────────────────────────────────────────
def compute_persistence(image: np.ndarray) -> dict:
    """
    Compute persistent homology. Returns dict {dim: ndarray shape (n,2)}.
    """
    backend = _get_tda_backend()
    if backend == 'gudhi':
        return _compute_gudhi_persistence(image)
    elif backend == 'ripser':
        return _compute_ripser_persistence(image)
    else:
        return {0: np.empty((0, 2)), 1: np.empty((0, 2))}


# ─── Betti Numbers ────────────────────────────────────────────────────────────
def betti_numbers(dgms: dict, threshold: float = 0.01) -> dict:
    """
    Estimate Betti numbers β_0 and β_1 as count of bars with
    persistence (death − birth) > threshold.

    If *threshold* is negative, use an adaptive rule:
        adaptive_threshold = max(0.005, 0.05 * max_persistence)
    where max_persistence is the longest bar across all dimensions.
    """
    # Gather all finite persistences across dimensions
    all_pers = []
    for dgm in dgms.values():
        if len(dgm) > 0:
            finite = dgm[np.isfinite(dgm).all(axis=1)]
            if len(finite) > 0:
                all_pers.extend((finite[:, 1] - finite[:, 0]).tolist())

    if threshold < 0 and len(all_pers) > 0:
        adaptive_thr = max(0.005, 0.05 * max(all_pers))
    else:
        adaptive_thr = max(threshold, 0.005)

    betti = {}
    for dim, dgm in dgms.items():
        if len(dgm) == 0:
            betti[dim] = 0
            continue
        finite = dgm[np.isfinite(dgm).all(axis=1)]
        if len(finite) == 0:
            betti[dim] = 0
        else:
            persistence = finite[:, 1] - finite[:, 0]
            betti[dim]  = int((persistence > adaptive_thr).sum())
    return betti


# ─── Topological Feature Extraction ─────────────────────────────────────────
def extract_topological_features(image: np.ndarray) -> np.ndarray:
    """
    Extract 25-dimensional topological feature vector.

    Features:
      β_0 and β_1 Betti numbers (2)
      H_0 persistence stats: count, mean, std, max, sum (5)
      H_1 persistence stats: count, mean, std, max, sum (5)
      H_0 birth/death stats: mean_birth, mean_death (2)
      H_1 birth/death stats: mean_birth, mean_death (2)
      Total persistence (sum over all dims) (1)
      Topological complexity ratio β_1 / (β_0 + 1) (1)
      Persistence entropy H_0 and H_1 (2)
      Wasserstein proxy distance to trivial diagram (1)
      H_0 lifetime variance (1)
      H_1 lifetime variance (1)
      Euler characteristic χ = β_0 − β_1 (1)
      Topological noise ratio (1)
    """
    dgms = compute_persistence(image)
    bt   = betti_numbers(dgms, threshold=0.01)

    b0 = bt.get(0, 0)
    b1 = bt.get(1, 0)

    def _pers_stats(dgm):
        if len(dgm) == 0:
            return dict(count=0, mean=0, std=0, pmax=0, psum=0,
                        mean_birth=0, mean_death=0, var=0, ent=0, noise=0)
        finite = dgm[np.isfinite(dgm).all(axis=1)]
        if len(finite) == 0:
            return dict(count=0, mean=0, std=0, pmax=0, psum=0,
                        mean_birth=0, mean_death=0, var=0, ent=0, noise=0)
        p = finite[:, 1] - finite[:, 0]
        total = p.sum() + 1e-10
        p_norm = p / total
        ent    = float(-np.sum(p_norm * np.log(p_norm + 1e-12)))
        noise  = float((p < 0.01).sum() / (len(p) + 1e-10))
        return dict(
            count      = len(finite),
            mean       = float(p.mean()),
            std        = float(p.std()),
            pmax       = float(p.max()),
            psum       = float(p.sum()),
            mean_birth = float(finite[:, 0].mean()),
            mean_death = float(finite[:, 1].mean()),
            var        = float(p.var()),
            ent        = ent,
            noise      = noise
        )

    s0 = _pers_stats(dgms.get(0, np.empty((0, 2))))
    s1 = _pers_stats(dgms.get(1, np.empty((0, 2))))

    total_pers = s0['psum'] + s1['psum']
    topo_ratio = b1 / (b0 + 1.0)
    euler_char = b0 - b1

    # Wasserstein proxy: mean persistence of H_1 (distance to trivial)
    wass_proxy = s1['mean']

    features = np.array([
        b0, b1,
        s0['count'], s0['mean'], s0['std'], s0['pmax'], s0['psum'],
        s1['count'], s1['mean'], s1['std'], s1['pmax'], s1['psum'],
        s0['mean_birth'], s0['mean_death'],
        s1['mean_birth'], s1['mean_death'],
        total_pers, topo_ratio,
        s0['ent'], s1['ent'],
        wass_proxy,
        s0['var'], s1['var'],
        euler_char,
        s1['noise']
    ], dtype=np.float32)

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


# ─── Feature Names ────────────────────────────────────────────────────────────
TOPO_FEATURE_NAMES = [
    'topo_betti0', 'topo_betti1',
    'topo_h0_count', 'topo_h0_mean', 'topo_h0_std', 'topo_h0_max', 'topo_h0_sum',
    'topo_h1_count', 'topo_h1_mean', 'topo_h1_std', 'topo_h1_max', 'topo_h1_sum',
    'topo_h0_mean_birth', 'topo_h0_mean_death',
    'topo_h1_mean_birth', 'topo_h1_mean_death',
    'topo_total_pers', 'topo_ratio',
    'topo_h0_entropy', 'topo_h1_entropy',
    'topo_wass_proxy',
    'topo_h0_var', 'topo_h1_var',
    'topo_euler_char',
    'topo_h1_noise'
]


# ─── Visualizations ───────────────────────────────────────────────────────────
def visualize_persistence_diagram(image: np.ndarray, output_path: str,
                                   label: str = ''):
    """Publication-grade persistence diagram + barcode figure."""
    dgms = compute_persistence(image)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f'Persistent Homology — {label}',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')

    colors  = {0: '#2E86AB', 1: '#E84855'}
    markers = {0: 'o', 1: 's'}
    dim_labels = {0: 'H₀ (Components)', 1: 'H₁ (Loops)'}

    # Persistence Diagram
    ax = axes[0]
    max_val = 1.0
    for dim, dgm in dgms.items():
        if len(dgm) == 0:
            continue
        finite = dgm[np.isfinite(dgm).all(axis=1)]
        if len(finite) == 0:
            continue
        max_val = max(max_val, finite.max())
        ax.scatter(finite[:, 0], finite[:, 1],
                   c=colors.get(dim, '#777'), marker=markers.get(dim, 'o'),
                   s=20, alpha=0.7, label=dim_labels.get(dim, f'H_{dim}'))

    ax.plot([0, max_val], [0, max_val], 'k--', linewidth=1, alpha=0.5,
            label='Diagonal')
    ax.set_xlabel('Birth', fontsize=10, fontfamily='DejaVu Serif')
    ax.set_ylabel('Death', fontsize=10, fontfamily='DejaVu Serif')
    ax.set_title('Persistence Diagram', fontsize=11, fontfamily='DejaVu Serif')
    ax.legend(fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle='--')

    # Barcode Plot
    ax2 = axes[1]
    y_offset = 0
    for dim, dgm in sorted(dgms.items()):
        if len(dgm) == 0:
            continue
        finite = dgm[np.isfinite(dgm).all(axis=1)]
        pers   = finite[:, 1] - finite[:, 0]
        order  = np.argsort(-pers)[:40]  # top 40
        for i, idx in enumerate(order):
            ax2.plot([finite[idx, 0], finite[idx, 1]],
                     [y_offset + i, y_offset + i],
                     linewidth=2, color=colors.get(dim, '#777'), alpha=0.8)
        y_offset += len(order) + 2

    ax2.set_xlabel('Filtration Value', fontsize=10, fontfamily='DejaVu Serif')
    ax2.set_title('Persistence Barcodes', fontsize=11, fontfamily='DejaVu Serif')
    ax2.spines[['top', 'right']].set_visible(False)
    ax2.grid(True, alpha=0.3, linestyle='--', axis='x')

    # Persistence histogram
    ax3 = axes[2]
    all_pers = []
    for dim, dgm in dgms.items():
        if len(dgm) == 0:
            continue
        finite = dgm[np.isfinite(dgm).all(axis=1)]
        if len(finite) > 0:
            all_pers.extend((finite[:, 1] - finite[:, 0]).tolist())

    if all_pers:
        ax3.hist(all_pers, bins=30, color='#3D5A80', edgecolor='white',
                 linewidth=0.8, alpha=0.8)
    ax3.set_xlabel('Persistence', fontsize=10, fontfamily='DejaVu Serif')
    ax3.set_ylabel('Count', fontsize=10, fontfamily='DejaVu Serif')
    ax3.set_title('Persistence Distribution',
                  fontsize=11, fontfamily='DejaVu Serif')
    ax3.spines[['top', 'right']].set_visible(False)
    ax3.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
