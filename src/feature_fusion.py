"""
NeuroDiffusion-XAI: Feature Fusion Module
Fuses diffusion physics, fractal, entropy, topology, and texture features.
Handles normalization, correlation analysis, and dimensionality reduction.
"""

import matplotlib
import numpy as np

matplotlib.use('Agg')
import os
import warnings

import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import RobustScaler

from src.diffusion_physics import DIFFUSION_FEATURE_NAMES, extract_diffusion_features
from src.entropy_engine import ENTROPY_FEATURE_NAMES, extract_entropy_features
from src.fractal_analysis import FRACTAL_FEATURE_NAMES, extract_fractal_features
from src.topology_analysis import TOPO_FEATURE_NAMES, extract_topological_features


# ─── Texture / Statistical Features ──────────────────────────────────────────
def extract_texture_features(image: np.ndarray) -> np.ndarray:
    """
    20-dimensional GLCM-style statistical texture descriptors.
    Computed without deep learning; uses co-occurrence statistics.
    """
    from scipy.stats import kurtosis, skew
    from skimage.feature import local_binary_pattern

    img = image.astype(np.float64)
    img_norm = img / 255.0

    # First-order statistics
    mean_v = img_norm.mean()
    std_v  = img_norm.std()
    skew_v = float(skew(img_norm.ravel()))
    kurt_v = float(kurtosis(img_norm.ravel()))
    enrg_v = float(np.sum(img_norm ** 2))
    entr_v = float(-np.sum(img_norm.ravel() * np.log2(img_norm.ravel() + 1e-12)))

    # Gradient-based
    gy, gx = np.gradient(img_norm)
    grad_mean = np.sqrt(gx**2 + gy**2).mean()
    grad_std  = np.sqrt(gx**2 + gy**2).std()

    # Local Binary Pattern histogram statistics
    try:
        lbp = local_binary_pattern(image, P=8, R=1, method='uniform')
        lbp_mean = lbp.mean()
        lbp_std  = lbp.std()
        lbp_entr = float(-np.sum(
            (np.bincount(lbp.ravel().astype(int), minlength=256) / lbp.size + 1e-12) *
            np.log2(np.bincount(lbp.ravel().astype(int), minlength=256) /
                    lbp.size + 1e-12)))
    except Exception:
        lbp_mean, lbp_std, lbp_entr = 0.0, 0.0, 0.0

    # Spatial frequency (power spectrum)
    fft2 = np.fft.fft2(img_norm)
    psd  = np.abs(np.fft.fftshift(fft2)) ** 2
    psd_mean = psd.mean()
    psd_std  = psd.std()

    # Co-occurrence proxy (horizontal difference)
    diff_h = np.abs(img_norm[:, 1:] - img_norm[:, :-1])
    diff_v = np.abs(img_norm[1:, :] - img_norm[:-1, :])
    contrast_h = diff_h.mean()
    contrast_v = diff_v.mean()
    homogeneity = (1.0 / (1.0 + diff_h.mean() + diff_v.mean()))

    # Variance at multiple scales
    from scipy.ndimage import uniform_filter
    coarse = uniform_filter(img_norm, size=8)
    fine   = img_norm - coarse
    var_fine   = fine.var()
    var_coarse = coarse.var()

    features = np.array([
        mean_v, std_v, skew_v, kurt_v, enrg_v, entr_v,
        grad_mean, grad_std,
        lbp_mean, lbp_std, lbp_entr,
        psd_mean, psd_std,
        contrast_h, contrast_v, homogeneity,
        var_fine, var_coarse,
        float(img_norm.max()), float(img_norm.min())
    ], dtype=np.float32)

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


TEXTURE_FEATURE_NAMES = [
    'tex_mean', 'tex_std', 'tex_skew', 'tex_kurt', 'tex_energy', 'tex_entropy',
    'tex_grad_mean', 'tex_grad_std',
    'tex_lbp_mean', 'tex_lbp_std', 'tex_lbp_entropy',
    'tex_psd_mean', 'tex_psd_std',
    'tex_contrast_h', 'tex_contrast_v', 'tex_homogeneity',
    'tex_var_fine', 'tex_var_coarse',
    'tex_max', 'tex_min'
]

ALL_FEATURE_NAMES = (
    DIFFUSION_FEATURE_NAMES +
    FRACTAL_FEATURE_NAMES   +
    ENTROPY_FEATURE_NAMES   +
    TOPO_FEATURE_NAMES      +
    TEXTURE_FEATURE_NAMES
)


# ─── Single-Image Full Feature Extraction ────────────────────────────────────
def extract_all_features(image: np.ndarray,
                          diffusion_result: dict | None = None) -> np.ndarray:
    """
    Extract and concatenate all feature groups for a single image.
    Total: 24 + 20 + 30 + 25 + 20 = 119 features
    """
    if diffusion_result is not None:
        diff_feats = extract_diffusion_features(image)[0]
        diff_field = diffusion_result['final']
    else:
        diff_feats, diffusion_result = extract_diffusion_features(image)
        diff_field = diffusion_result['final']

    frac_feats = extract_fractal_features(image)
    entr_feats = extract_entropy_features(image, diffusion_field=diff_field)
    topo_feats = extract_topological_features(image)
    text_feats = extract_texture_features(image)

    return np.concatenate([diff_feats, frac_feats, entr_feats,
                           topo_feats, text_feats])


# ─── Batch Feature Matrix ─────────────────────────────────────────────────────
def build_feature_matrix(X_images: np.ndarray,
                          verbose: bool = True) -> np.ndarray:
    """
    Build feature matrix F ∈ ℝ^{N×D} from all images.
    """
    from tqdm import tqdm

    features_list = []
    for img in tqdm(X_images, desc="  Extracting features", disable=not verbose):
        feats = extract_all_features(img)
        features_list.append(feats)

    F = np.vstack(features_list).astype(np.float32)
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    return F


# ─── Normalization ────────────────────────────────────────────────────────────
def normalize_features(F_train: np.ndarray,
                        F_test: np.ndarray = None) -> tuple:
    """
    Robust scaling (median/IQR) + standardization pipeline.
    Returns (F_train_scaled, F_test_scaled, scaler)
    """
    scaler = RobustScaler()
    F_train_s = scaler.fit_transform(F_train)
    F_train_s = np.nan_to_num(F_train_s, nan=0.0, posinf=0.0, neginf=0.0)

    if F_test is not None:
        F_test_s = scaler.transform(F_test)
        F_test_s = np.nan_to_num(F_test_s, nan=0.0, posinf=0.0, neginf=0.0)
        return F_train_s, F_test_s, scaler

    return F_train_s, None, scaler


# ─── Feature Group Labels ─────────────────────────────────────────────────────
def feature_group_map() -> dict:
    """Returns dict: feature_name → group string."""
    groups = {}
    for names, group in [(DIFFUSION_FEATURE_NAMES, 'Diffusion'),
                         (FRACTAL_FEATURE_NAMES,   'Fractal'),
                         (ENTROPY_FEATURE_NAMES,   'Entropy'),
                         (TOPO_FEATURE_NAMES,      'Topology'),
                         (TEXTURE_FEATURE_NAMES,   'Texture')]:
        groups.update(dict.fromkeys(names, group))
    return groups


# ─── Visualizations ───────────────────────────────────────────────────────────
def visualize_correlation_matrix(F: np.ndarray, output_path: str,
                                  top_n: int = 40):
    """Publication-grade feature correlation heatmap (top_n features)."""
    import seaborn as sns
    names = ALL_FEATURE_NAMES[:F.shape[1]]

    # Select top_n features with highest variance
    variances = np.var(F, axis=0)
    top_idx   = np.argsort(variances)[-top_n:][::-1]
    F_top     = F[:, top_idx]
    names_top = [names[i] for i in top_idx]

    corr = np.corrcoef(F_top.T)

    fig, ax = plt.subplots(figsize=(16, 14))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap='RdBu_r', center=0,
                vmin=-1, vmax=1, ax=ax,
                xticklabels=names_top, yticklabels=names_top,
                linewidths=0.3, linecolor='#f0f0f0',
                cbar_kws={'label': 'Pearson r', 'shrink': 0.8})
    ax.set_title('Feature Correlation Matrix (Top Variance Features)',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold', pad=12)
    ax.tick_params(axis='x', labelsize=6, rotation=90)
    ax.tick_params(axis='y', labelsize=6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def visualize_tsne(F: np.ndarray, y: np.ndarray, label_map: dict,
                    output_path: str):
    """t-SNE dimensionality reduction plot coloured by class."""
    from sklearn.decomposition import PCA

    # PCA to 50 first for speed
    n_comp = min(50, F.shape[1], F.shape[0] - 1)
    pca    = PCA(n_components=n_comp, random_state=42)
    F_pca  = pca.fit_transform(F)

    tsne   = TSNE(n_components=2, perplexity=min(30, len(F) - 1),
                  random_state=42, max_iter=1000)
    F_2d   = tsne.fit_transform(F_pca)

    colors = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A']
    classes = sorted(label_map.keys())

    fig, ax = plt.subplots(figsize=(8, 7))
    for idx, cls in enumerate(classes):
        mask = y == cls
        ax.scatter(F_2d[mask, 0], F_2d[mask, 1],
                   c=colors[idx % len(colors)], label=label_map[cls],
                   s=18, alpha=0.75, edgecolors='none')

    ax.set_title('t-SNE Feature Space Embedding',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')
    ax.set_xlabel('t-SNE 1', fontsize=10, fontfamily='DejaVu Serif')
    ax.set_ylabel('t-SNE 2', fontsize=10, fontfamily='DejaVu Serif')
    ax.legend(fontsize=9, title='Tumor Class', title_fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle='--')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def visualize_pca_variance(F: np.ndarray, output_path: str):
    """Scree plot and cumulative explained variance."""
    n_comp = min(30, F.shape[1], F.shape[0] - 1)
    pca    = PCA(n_components=n_comp, random_state=42)
    pca.fit(F)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('PCA Explained Variance',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')

    x = np.arange(1, n_comp + 1)
    axes[0].bar(x, pca.explained_variance_ratio_ * 100,
                color='#3D5A80', edgecolor='white', linewidth=0.8)
    axes[0].set_xlabel('Principal Component', fontsize=10, fontfamily='DejaVu Serif')
    axes[0].set_ylabel('Explained Variance (%)', fontsize=10, fontfamily='DejaVu Serif')
    axes[0].set_title('Scree Plot', fontsize=11, fontfamily='DejaVu Serif')
    axes[0].spines[['top', 'right']].set_visible(False)
    axes[0].grid(True, alpha=0.3, linestyle='--', axis='y')

    cumvar = np.cumsum(pca.explained_variance_ratio_) * 100
    axes[1].plot(x, cumvar, 'o-', color='#E84855', linewidth=2, markersize=5)
    axes[1].axhline(90, color='gray', linestyle='--', linewidth=1, alpha=0.6,
                    label='90% threshold')
    axes[1].set_xlabel('Number of Components', fontsize=10, fontfamily='DejaVu Serif')
    axes[1].set_ylabel('Cumulative Variance (%)', fontsize=10,
                       fontfamily='DejaVu Serif')
    axes[1].set_title('Cumulative Explained Variance',
                      fontsize=11, fontfamily='DejaVu Serif')
    axes[1].legend(fontsize=8)
    axes[1].spines[['top', 'right']].set_visible(False)
    axes[1].grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
