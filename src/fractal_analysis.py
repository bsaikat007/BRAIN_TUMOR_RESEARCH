"""
NeuroDiffusion-XAI: Fractal Geometry Analysis Module
Box-counting dimension, lacunarity, boundary irregularity,
multiscale edge complexity.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import sobel, binary_erosion, label as ndlabel
from skimage import filters, morphology, measure
from skimage.feature import canny
import os
import warnings
warnings.filterwarnings('ignore')


# ─── Box-Counting Fractal Dimension ──────────────────────────────────────────
def box_counting_dimension(binary_image: np.ndarray,
                            min_box: int = 2,
                            max_box: int = 64) -> tuple:
    """
    Estimate fractal dimension D_f via box-counting method.

    D_f = -lim_{ε→0} log N(ε) / log ε

    Returns (D_f, box_sizes, counts, log_sizes, log_counts)
    """
    img = binary_image.astype(bool)
    h, w = img.shape
    max_box = min(max_box, min(h, w) // 2)

    box_sizes, counts = [], []
    s = min_box
    while s <= max_box:
        n_boxes_r = int(np.ceil(h / s))
        n_boxes_c = int(np.ceil(w / s))
        count = 0
        for r in range(n_boxes_r):
            for c in range(n_boxes_c):
                patch = img[r*s:(r+1)*s, c*s:(c+1)*s]
                if patch.any():
                    count += 1
        box_sizes.append(s)
        counts.append(count)
        s = int(s * 1.5) + 1

    box_sizes = np.array(box_sizes, dtype=np.float64)
    counts    = np.array(counts,    dtype=np.float64)

    valid = counts > 0
    log_s = np.log(1.0 / box_sizes[valid])
    log_n = np.log(counts[valid])

    if len(log_s) >= 2:
        coeffs = np.polyfit(log_s, log_n, 1)
        D_f = coeffs[0]
    else:
        D_f = 0.0

    return D_f, box_sizes, counts, log_s, log_n


# ─── Lacunarity ───────────────────────────────────────────────────────────────
def compute_lacunarity(binary_image: np.ndarray,
                        box_sizes: list = None) -> np.ndarray:
    """
    Lacunarity Λ(r) = (σ_M / μ_M)² where M is mass per box of size r.
    Measures textural heterogeneity / 'gappiness'.
    """
    if box_sizes is None:
        box_sizes = [2, 4, 8, 16, 32]

    img = binary_image.astype(np.float64)
    lac_values = []
    for s in box_sizes:
        masses = []
        h, w = img.shape
        for r in range(0, h - s + 1, s):
            for c in range(0, w - s + 1, s):
                masses.append(img[r:r+s, c:c+s].sum())
        masses = np.array(masses)
        mu  = masses.mean() + 1e-10
        sig = masses.std()
        lac_values.append((sig / mu) ** 2)

    return np.array(lac_values)


# ─── Boundary Irregularity ────────────────────────────────────────────────────
def boundary_irregularity(binary_image: np.ndarray) -> dict:
    """
    Compute boundary complexity metrics:
      - perimeter-to-area ratio
      - compactness index  C = 4π·A / P²
      - convexity ratio
      - solidity (area / convex hull area)
    """
    img  = binary_image.astype(np.uint8)
    props = measure.regionprops(img)
    if not props:
        return dict(perimeter_area_ratio=0, compactness=0,
                    convexity=0, solidity=0, irregularity_index=0)

    prop = max(props, key=lambda p: p.area)
    A = prop.area + 1e-10
    P = prop.perimeter + 1e-10
    compactness  = (4.0 * np.pi * A) / (P ** 2)
    solidity     = prop.solidity if prop.solidity else 0.0
    convex_perim = measure.perimeter(prop.convex_image) + 1e-10
    convexity    = min(convex_perim / P, 1.0)
    irregularity = P / np.sqrt(A)  # normalised perimeter

    return {
        'perimeter_area_ratio': P / A,
        'compactness': compactness,
        'convexity': convexity,
        'solidity': solidity,
        'irregularity_index': irregularity
    }


# ─── Multiscale Edge Complexity ───────────────────────────────────────────────
def multiscale_edge_complexity(image: np.ndarray,
                                sigmas: list = None) -> np.ndarray:
    """
    Compute edge complexity at multiple Gaussian scales.
    Returns array of edge density values at each sigma scale.
    """
    if sigmas is None:
        sigmas = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]

    img_norm = image.astype(np.float64) / 255.0
    edge_densities = []
    for sigma in sigmas:
        edges = canny(img_norm, sigma=sigma)
        density = edges.sum() / (image.shape[0] * image.shape[1])
        edge_densities.append(density)

    return np.array(edge_densities)


# ─── Full Fractal Feature Extraction ─────────────────────────────────────────
def extract_fractal_features(image: np.ndarray) -> np.ndarray:
    """
    Extract 20-dimensional fractal feature vector.

    Features:
      - Box-counting dimension D_f (1)
      - Lacunarity at 5 scales (5)
      - Boundary metrics: PAR, compactness, convexity, solidity, irregularity (5)
      - Multiscale edge complexity at 6 scales (6)
      - Log-slope of count curve (1)
      - Fractal spectrum range (1)
      - Texture complexity ratio (1)
    """
    # Binary edge image (multi-sigma accumulation for robust fractal dimension)
    img_norm = image.astype(np.float64) / 255.0
    threshold = filters.threshold_otsu(img_norm)
    binary    = img_norm > threshold
    edges     = canny(img_norm, sigma=1.0)
    # Accumulate edges at multiple scales for more stable box-counting
    for sigma, w in [(0.5, 0.3), (1.5, 0.4), (2.0, 0.2), (3.0, 0.1)]:
        edges = np.logical_or(edges, (w * canny(img_norm, sigma=sigma)).astype(bool))

    # Box-counting
    D_f, box_sizes, counts, log_s, log_n = box_counting_dimension(edges)

    # Lacunarity
    lac = compute_lacunarity(binary, box_sizes=[2, 4, 8, 16, 32])

    # Boundary irregularity
    bi  = boundary_irregularity(binary.astype(np.uint8))

    # Multiscale edge complexity
    mec = multiscale_edge_complexity(image)

    # Log-slope of count curve (linearity measure of fractal scaling)
    if len(log_s) >= 3:
        residuals = log_n - np.polyval(np.polyfit(log_s, log_n, 1), log_s)
        log_slope_residual = residuals.std()
    else:
        log_slope_residual = 0.0

    # Fractal spectrum range (max-min of local slopes)
    if len(log_s) >= 3:
        local_slopes = np.diff(log_n) / (np.diff(log_s) + 1e-10)
        frac_range   = local_slopes.max() - local_slopes.min()
    else:
        frac_range = 0.0

    # Texture complexity ratio: edge energy vs smooth energy
    smooth = filters.gaussian(img_norm, sigma=3)
    texture_ratio = np.abs(img_norm - smooth).mean() / (smooth.mean() + 1e-10)

    features = np.array([
        D_f,
        *lac,
        bi['perimeter_area_ratio'],
        bi['compactness'],
        bi['convexity'],
        bi['solidity'],
        bi['irregularity_index'],
        *mec,
        log_slope_residual,
        frac_range,
        texture_ratio
    ], dtype=np.float32)

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


# ─── Feature Names ────────────────────────────────────────────────────────────
FRACTAL_FEATURE_NAMES = [
    'frac_box_dim',
    'frac_lac_s2', 'frac_lac_s4', 'frac_lac_s8', 'frac_lac_s16', 'frac_lac_s32',
    'frac_perim_area_ratio', 'frac_compactness', 'frac_convexity',
    'frac_solidity', 'frac_irregularity',
    'frac_edge_s05', 'frac_edge_s10', 'frac_edge_s15',
    'frac_edge_s20', 'frac_edge_s30', 'frac_edge_s40',
    'frac_log_slope_res', 'frac_spectrum_range', 'frac_texture_ratio'
]


# ─── Visualizations ───────────────────────────────────────────────────────────
def visualize_fractal_analysis(image: np.ndarray, output_path: str,
                                label: str = ''):
    """Publication-grade fractal analysis figure."""
    img_norm  = image.astype(np.float64) / 255.0
    threshold = filters.threshold_otsu(img_norm)
    binary    = (img_norm > threshold).astype(np.uint8)
    edges     = canny(img_norm, sigma=1.0)

    D_f, box_sizes, counts, log_s, log_n = box_counting_dimension(edges)
    lac = compute_lacunarity(binary, box_sizes=[2, 4, 8, 16, 32])

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(f'Fractal Geometry Analysis — {label}',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')

    # Original
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Preprocessed MRI', fontsize=10, fontfamily='DejaVu Serif')
    axes[0].axis('off')

    # Edge map
    axes[1].imshow(edges, cmap='bone')
    axes[1].set_title('Canny Edge Map', fontsize=10, fontfamily='DejaVu Serif')
    axes[1].axis('off')

    # Log-log box-counting
    if len(log_s) >= 2:
        fit = np.polyfit(log_s, log_n, 1)
        axes[2].scatter(log_s, log_n, color='#2E86AB', s=40, zorder=3,
                        label='Data')
        axes[2].plot(log_s, np.polyval(fit, log_s), color='#E84855',
                     linewidth=2, label=f'Fit D={D_f:.3f}')
    axes[2].set_xlabel('log(1/ε)', fontsize=9, fontfamily='DejaVu Serif')
    axes[2].set_ylabel('log N(ε)', fontsize=9, fontfamily='DejaVu Serif')
    axes[2].set_title(f'Box-Counting  D_f = {D_f:.3f}',
                      fontsize=10, fontfamily='DejaVu Serif')
    axes[2].legend(fontsize=8)
    axes[2].spines[['top', 'right']].set_visible(False)
    axes[2].grid(True, alpha=0.3, linestyle='--')

    # Lacunarity spectrum
    scales = [2, 4, 8, 16, 32]
    axes[3].plot(scales, lac, 'o-', color='#3D5A80', linewidth=2,
                 markersize=6)
    axes[3].fill_between(scales, lac, alpha=0.25, color='#3D5A80')
    axes[3].set_xlabel('Box Scale r', fontsize=9, fontfamily='DejaVu Serif')
    axes[3].set_ylabel('Lacunarity Λ(r)', fontsize=9, fontfamily='DejaVu Serif')
    axes[3].set_title('Lacunarity Spectrum', fontsize=10, fontfamily='DejaVu Serif')
    axes[3].spines[['top', 'right']].set_visible(False)
    axes[3].grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
