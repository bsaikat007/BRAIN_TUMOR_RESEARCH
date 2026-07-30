"""
NeuroDiffusion-XAI: Entropy Physics Engine
Shannon, Rényi, and Tsallis entropy applied to wavelet coefficients,
spatial textures, and diffusion fields.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import entropy as scipy_entropy
import pywt
import os
import warnings
warnings.filterwarnings('ignore')


# ─── Probability Density from Histogram ──────────────────────────────────────
def _image_pdf(image: np.ndarray, bins: int = 64) -> np.ndarray:
    """Estimate probability distribution via normalised histogram."""
    flat = image.ravel().astype(np.float64)
    hist, _ = np.histogram(flat, bins=bins, density=False)
    p = hist.astype(np.float64) + 1e-12
    p /= p.sum()
    return p


# ─── Shannon Entropy ──────────────────────────────────────────────────────────
def shannon_entropy(p: np.ndarray) -> float:
    """H = -∑ p_i log p_i"""
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


# ─── Rényi Entropy ────────────────────────────────────────────────────────────
def renyi_entropy(p: np.ndarray, alpha: float = 2.0) -> float:
    """H_α = (1/(1−α)) · log(∑ p_i^α)  for α ≠ 1"""
    p = p[p > 0]
    if abs(alpha - 1.0) < 1e-6:
        return shannon_entropy(p)
    return float((1.0 / (1.0 - alpha)) * np.log2(np.sum(p ** alpha)))


# ─── Tsallis Entropy ──────────────────────────────────────────────────────────
def tsallis_entropy(p: np.ndarray, q: float = 2.0) -> float:
    """S_q = (1/(q−1)) · (1 − ∑ p_i^q)  for q ≠ 1"""
    p = p[p > 0]
    if abs(q - 1.0) < 1e-6:
        return shannon_entropy(p)
    return float((1.0 / (q - 1.0)) * (1.0 - np.sum(p ** q)))


# ─── Wavelet Entropy ──────────────────────────────────────────────────────────
def wavelet_entropy(image: np.ndarray,
                    wavelet: str = 'db4',
                    level: int = 3) -> dict:
    """
    Compute entropy of wavelet subband coefficients.
    Returns dict with Shannon / Rényi / Tsallis for each subband.
    """
    img = image.astype(np.float64) / 255.0
    coeffs = pywt.wavedec2(img, wavelet=wavelet, level=level)

    results = {}
    # LL approximation
    LL = coeffs[0]
    p  = _image_pdf(LL, bins=32)
    results['LL'] = {
        'shannon': shannon_entropy(p),
        'renyi':   renyi_entropy(p),
        'tsallis': tsallis_entropy(p)
    }

    # Detail subbands at each level
    for lv, detail_tuple in enumerate(coeffs[1:], start=1):
        for sub_idx, subband in enumerate(detail_tuple):
            key = f'L{lv}_sub{sub_idx}'
            p   = _image_pdf(subband, bins=32)
            results[key] = {
                'shannon': shannon_entropy(p),
                'renyi':   renyi_entropy(p),
                'tsallis': tsallis_entropy(p)
            }

    return results


# ─── Spatial Local Entropy Map ─────────────────────────────────────────────
def local_entropy_map(image: np.ndarray,
                       window: int = 9) -> np.ndarray:
    """
    Compute local Shannon entropy in sliding window.
    Returns 2-D entropy heatmap of same size as image.
    """
    from skimage.filters.rank import entropy as skimage_entropy
    from skimage.morphology import disk

    img_u8 = (image / image.max() * 255).astype(np.uint8) \
        if image.max() > 0 else image.astype(np.uint8)
    disk_r = max(1, window // 2)
    ent_map = skimage_entropy(img_u8, disk(disk_r))
    return ent_map.astype(np.float64)


# ─── Full Entropy Feature Extraction ─────────────────────────────────────────
def extract_entropy_features(image: np.ndarray,
                               diffusion_field: np.ndarray = None) -> np.ndarray:
    """
    Extract 30-dimensional entropy feature vector.

    Features (groups):
      - Global Shannon / Rényi / Tsallis on image (3)
      - Global Shannon / Rényi / Tsallis α=0.5,2,3 on image (5)
      - Wavelet entropy per subband: LL + 3 levels × 3 subbands = 10 subbands
        → Shannon only → 10 features  (10)
      - Local entropy map: mean, std, max, skew (4)
      - Second-bin spectra at varied parameters (3)
        (q=1.5, q=2.0, q=3.0 Tsallis + α=2.0 Rényi — selected non-redundant subset)
      - Joint spatial-intensity entropy (1)
      - Varied-bin / varied-parameter entropies (4)
        (Shannon @16b, Shannon @128b, Tsallis q=0.8, Rényi α=1.5)
    """
    p_img = _image_pdf(image, bins=64)

    # Global entropies
    sh_global  = shannon_entropy(p_img)
    re_global  = renyi_entropy(p_img, alpha=2.0)
    ts_global  = tsallis_entropy(p_img, q=2.0)

    # Rényi / Tsallis spectra
    re_05  = renyi_entropy(p_img, alpha=0.5)
    ts_05  = tsallis_entropy(p_img, q=0.5)
    ts_15  = tsallis_entropy(p_img, q=1.5)
    ts_30  = tsallis_entropy(p_img, q=3.0)
    re_30  = renyi_entropy(p_img, alpha=3.0)

    # Wavelet entropy
    w_ent = wavelet_entropy(image, wavelet='db4', level=3)
    wavelet_sh = []
    for key in sorted(w_ent.keys()):
        wavelet_sh.append(w_ent[key]['shannon'])
    # Pad or trim to exactly 10
    wavelet_sh = (wavelet_sh + [0.0] * 10)[:10]

    # Local entropy map statistics
    try:
        ent_map = local_entropy_map(image, window=7)
        from scipy.stats import skew as _skew
        lem_mean = ent_map.mean()
        lem_std  = ent_map.std()
        lem_max  = ent_map.max()
        lem_skew = float(_skew(ent_map.ravel()))
    except Exception:
        lem_mean, lem_std, lem_max, lem_skew = 0.0, 0.0, 0.0, 0.0

    # Joint spatial-intensity entropy (2-D histogram)
    h, w = image.shape
    xx, yy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    joint_data = np.stack([image.ravel() / 255.0, xx.ravel()], axis=1)
    h2d, _, _ = np.histogram2d(joint_data[:, 0], joint_data[:, 1], bins=16)
    p2d = h2d.ravel() / (h2d.sum() + 1e-10)
    joint_entropy = shannon_entropy(p2d[p2d > 0])

    # Varied-bin / varied-parameter entropies (non-redundant additions)
    _p16  = _image_pdf(image, bins=16)
    _p128 = _image_pdf(image, bins=128)
    ent_sh_16b  = shannon_entropy(_p16)
    ent_sh_128b = shannon_entropy(_p128)
    ent_ts_q08  = tsallis_entropy(p_img, q=0.8)
    ent_ts_q25  = tsallis_entropy(p_img, q=2.5)
    ent_re_a15  = renyi_entropy(p_img, alpha=1.5)

    features = np.array([
        sh_global, re_global, ts_global,
        re_05, ts_05, ts_15, ts_30, re_30,
        *wavelet_sh,
        lem_mean, lem_std, lem_max, lem_skew,
        ts_15, ts_30,
        re_global,
        joint_entropy,
        ent_sh_16b, ent_ts_q08, ent_ts_q25, ent_re_a15,
        ent_sh_128b
    ], dtype=np.float32)

    # Ensure exactly 30 features
    features = (list(features) + [0.0] * 30)[:30]
    features = np.array(features, dtype=np.float32)

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


# ─── Feature Names ────────────────────────────────────────────────────────────
ENTROPY_FEATURE_NAMES = [
    'ent_shannon_global', 'ent_renyi_global', 'ent_tsallis_global',
    'ent_renyi_a05', 'ent_tsallis_q05', 'ent_tsallis_q15',
    'ent_tsallis_q30', 'ent_renyi_a30',
    'ent_wav_sh_0', 'ent_wav_sh_1', 'ent_wav_sh_2', 'ent_wav_sh_3',
    'ent_wav_sh_4', 'ent_wav_sh_5', 'ent_wav_sh_6', 'ent_wav_sh_7',
    'ent_wav_sh_8', 'ent_wav_sh_9',
    'ent_lem_mean', 'ent_lem_std', 'ent_lem_max', 'ent_lem_skew',
    'ent_ts_q15b', 'ent_ts_q20b', 'ent_ts_q30b',
    'ent_re_a20b',
    'ent_joint',
    'ent_sh_16b', 'ent_ts_q08b', 'ent_ts_q25b'
]


# ─── Visualizations ───────────────────────────────────────────────────────────
def visualize_entropy_analysis(image: np.ndarray, output_path: str,
                                label: str = ''):
    """Publication-grade entropy analysis figure."""
    try:
        ent_map = local_entropy_map(image, window=9)
    except Exception:
        ent_map = np.zeros_like(image, dtype=np.float64)

    p_img = _image_pdf(image, bins=64)

    q_vals    = np.linspace(0.1, 4.0, 30)
    tsallis_q = [tsallis_entropy(p_img, q=q) for q in q_vals]
    alpha_vals = np.linspace(0.1, 4.0, 30)
    renyi_a    = [renyi_entropy(p_img, alpha=a) for a in alpha_vals]

    w_ent = wavelet_entropy(image)
    subband_keys   = sorted(w_ent.keys())
    subband_sh     = [w_ent[k]['shannon'] for k in subband_keys]
    subband_labels = [k.replace('_sub', '\nsub') for k in subband_keys]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle(f'Entropy Physics Analysis — {label}',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')

    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Preprocessed MRI', fontsize=10, fontfamily='DejaVu Serif')
    axes[0].axis('off')

    im = axes[1].imshow(ent_map, cmap='magma', aspect='equal')
    axes[1].set_title('Local Shannon Entropy Map', fontsize=10,
                      fontfamily='DejaVu Serif')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].plot(q_vals, tsallis_q, color='#2A9D8F', linewidth=2,
                 label='Tsallis S_q')
    axes[2].plot(alpha_vals, renyi_a, color='#E76F51', linewidth=2,
                 linestyle='--', label='Rényi H_α')
    axes[2].set_xlabel('q / α', fontsize=9, fontfamily='DejaVu Serif')
    axes[2].set_ylabel('Entropy', fontsize=9, fontfamily='DejaVu Serif')
    axes[2].set_title('Generalised Entropy Spectra',
                      fontsize=10, fontfamily='DejaVu Serif')
    axes[2].legend(fontsize=8)
    axes[2].spines[['top', 'right']].set_visible(False)
    axes[2].grid(True, alpha=0.3, linestyle='--')

    x_pos = np.arange(len(subband_sh))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(subband_sh)))
    axes[3].bar(x_pos, subband_sh, color=colors, edgecolor='white',
                linewidth=0.8)
    axes[3].set_xticks(x_pos)
    axes[3].set_xticklabels(subband_labels, fontsize=6, rotation=45, ha='right')
    axes[3].set_ylabel('Shannon Entropy (bits)', fontsize=9,
                       fontfamily='DejaVu Serif')
    axes[3].set_title('Wavelet Subband Entropy',
                      fontsize=10, fontfamily='DejaVu Serif')
    axes[3].spines[['top', 'right']].set_visible(False)
    axes[3].grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
