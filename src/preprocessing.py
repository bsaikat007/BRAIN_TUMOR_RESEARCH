"""
NeuroDiffusion-XAI: Preprocessing Pipeline
Physics-informed preprocessing with CLAHE, anisotropic diffusion denoising,
skull normalization, and adaptive histogram equalization.
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import gaussian_filter, uniform_filter
from skimage import exposure, filters, morphology, util
from skimage.restoration import denoise_bilateral
import warnings
warnings.filterwarnings('ignore')


# ─── Constants ────────────────────────────────────────────────────────────────
TARGET_SIZE = (128, 128)
CLAHE_CLIP = 3.0
CLAHE_GRID = (8, 8)
DIFFUSION_ITERS = 15
DIFFUSION_KAPPA = 30
DIFFUSION_GAMMA = 0.25


# ─── Anisotropic Diffusion (Perona-Malik) ────────────────────────────────────
def perona_malik_diffusion(image: np.ndarray, iterations: int = DIFFUSION_ITERS,
                            kappa: float = DIFFUSION_KAPPA,
                            gamma: float = DIFFUSION_GAMMA,
                            option: int = 1) -> np.ndarray:
    """
    Perona-Malik anisotropic diffusion denoising.

    PDE:  ∂I/∂t = div[c(|∇I|) · ∇I]

    Conduction functions:
      option=1: c(x) = exp(-(x/kappa)^2)    — favours high-contrast edges
      option=2: c(x) = 1 / (1+(x/kappa)^2) — favours wide regions
    """
    img = image.astype(np.float64)
    for _ in range(iterations):
        # Finite-difference gradients in 4 directions
        delta_n = np.roll(img, -1, axis=0) - img
        delta_s = np.roll(img,  1, axis=0) - img
        delta_e = np.roll(img, -1, axis=1) - img
        delta_w = np.roll(img,  1, axis=1) - img

        if option == 1:
            c_n = np.exp(-(delta_n / kappa) ** 2)
            c_s = np.exp(-(delta_s / kappa) ** 2)
            c_e = np.exp(-(delta_e / kappa) ** 2)
            c_w = np.exp(-(delta_w / kappa) ** 2)
        else:
            c_n = 1.0 / (1.0 + (delta_n / kappa) ** 2)
            c_s = 1.0 / (1.0 + (delta_s / kappa) ** 2)
            c_e = 1.0 / (1.0 + (delta_e / kappa) ** 2)
            c_w = 1.0 / (1.0 + (delta_w / kappa) ** 2)

        img += gamma * (c_n * delta_n + c_s * delta_s +
                        c_e * delta_e + c_w * delta_w)

    return np.clip(img, 0, 255).astype(np.uint8)


# ─── CLAHE Enhancement ────────────────────────────────────────────────────────
def apply_clahe(image: np.ndarray) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
    return clahe.apply(image)


# ─── Skull Normalization ──────────────────────────────────────────────────────
def skull_normalization(image: np.ndarray) -> np.ndarray:
    """
    Approximate brain-mask extraction robust to MRI intensity layout.
    1. Clip extreme bright scalp/skull intensities (top 1 %).
    2. Otsu threshold on the clipped image.
    3. Morphological closing/opening to clean the mask.
    4. Keep the largest connected component.
    5. Re-normalize intensities inside the brain mask to [0, 255].
    """
    # 1) Clip extreme bright values (scalp/skull) without discarding brain
    clipped = image.copy()
    non_zero = clipped[clipped > 0]
    if len(non_zero) > 0:
        p99 = np.percentile(non_zero, 99)
        clipped[clipped > p99] = p99

    # 2) Otsu threshold on the clipped image
    _, brain_mask = cv2.threshold(
        clipped, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 3) Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    brain_mask = cv2.morphologyEx(
        brain_mask, cv2.MORPH_CLOSE, kernel, iterations=2
    )
    brain_mask = cv2.morphologyEx(
        brain_mask, cv2.MORPH_OPEN, kernel, iterations=1
    )

    # 4) Keep largest connected component (the brain)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        brain_mask, connectivity=8)
    if num_labels > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        brain_mask = (labels == largest).astype(np.uint8) * 255

    # 5) Apply mask and renormalize brain intensities
    result = cv2.bitwise_and(clipped, clipped, mask=brain_mask)
    brain_pixels = result[brain_mask > 0]
    if brain_pixels.size > 0:
        p2, p98 = np.percentile(brain_pixels, [2, 98])
        result = np.clip(result.astype(np.float32), p2, p98)
        result = ((result - p2) / (p98 - p2 + 1e-8) * 255).astype(np.uint8)
        result = cv2.bitwise_and(result, result, mask=brain_mask)
    return result


# ─── Full Preprocessing ───────────────────────────────────────────────────────
def preprocess_image(image_path: str,
                     save_intermediates: bool = False,
                     output_dir: str = None) -> dict:
    """
    Full preprocessing pipeline for a single MRI image.

    Returns dict with keys: raw, gray, resized, clahe, denoised, normalized,
                             final, mask_brain
    """
    raw = cv2.imread(image_path)
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # 1. Grayscale
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if len(raw.shape) == 3 else raw.copy()

    # 2. Resize
    resized = cv2.resize(gray, TARGET_SIZE, interpolation=cv2.INTER_LANCZOS4)

    # 3. CLAHE
    clahe_img = apply_clahe(resized)

    # 4. Anisotropic diffusion denoising
    denoised = perona_malik_diffusion(clahe_img, iterations=DIFFUSION_ITERS,
                                      kappa=DIFFUSION_KAPPA, gamma=DIFFUSION_GAMMA)

    # 5. Skull normalization
    normalized = skull_normalization(denoised)

    # 6. Global histogram equalization (final pass)
    final = exposure.equalize_adapthist(normalized, clip_limit=0.02)
    final = (final * 255).astype(np.uint8)

    result = {
        'raw': gray,
        'resized': resized,
        'clahe': clahe_img,
        'denoised': denoised,
        'normalized': normalized,
        'final': final,
        'path': image_path
    }

    if save_intermediates and output_dir:
        _save_preprocessing_figure(result, output_dir,
                                   Path(image_path).stem)
    return result


# ─── Batch Dataset Loading ────────────────────────────────────────────────────
def load_dataset(data_root: str, max_per_class: int = None,
                 verbose: bool = True) -> tuple:
    """
    Load and preprocess the entire dataset.

    Returns (X, y, label_map, paths)
    """
    from tqdm import tqdm

    label_map = {}
    X, y, paths = [], [], []
    class_dirs = sorted([d for d in Path(data_root).iterdir() if d.is_dir()])

    for idx, class_dir in enumerate(class_dirs):
        label_name = class_dir.name.lower()
        label_map[idx] = label_name
        images = list(class_dir.glob('*.jpg')) + \
                 list(class_dir.glob('*.jpeg')) + \
                 list(class_dir.glob('*.png'))
        if max_per_class:
            images = images[:max_per_class]

        if verbose:
            print(f"  [{idx}] {label_name}: {len(images)} images")

        for img_path in tqdm(images, desc=f"  Loading {label_name}",
                             disable=not verbose, leave=False):
            try:
                result = preprocess_image(str(img_path))
                X.append(result['final'])
                y.append(idx)
                paths.append(str(img_path))
            except Exception as e:
                if verbose:
                    print(f"    Skip {img_path.name}: {e}")

    return np.array(X), np.array(y), label_map, paths


# ─── Visualization ────────────────────────────────────────────────────────────
def _save_preprocessing_figure(result: dict, output_dir: str, stem: str):
    """Save before/after preprocessing comparison figure."""
    os.makedirs(output_dir, exist_ok=True)
    stages = ['raw', 'resized', 'clahe', 'denoised', 'normalized', 'final']
    titles = ['Raw', 'Resized', 'CLAHE', 'Aniso. Diffusion',
              'Skull Norm.', 'Final']

    fig, axes = plt.subplots(1, 6, figsize=(18, 3))
    fig.suptitle('Preprocessing Pipeline Stages', fontsize=12,
                 fontfamily='DejaVu Serif', fontweight='bold')
    for ax, key, title in zip(axes, stages, titles):
        ax.imshow(result[key], cmap='gray')
        ax.set_title(title, fontsize=9, fontfamily='DejaVu Serif')
        ax.axis('off')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, f'preproc_{stem}.png'),
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def generate_preprocessing_summary(X_raw_samples: list, X_processed_samples: list,
                                    output_path: str):
    """Generate publication-grade before/after figure."""
    n = min(4, len(X_raw_samples))
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    fig.suptitle('Preprocessing: Raw vs Fully Processed',
                 fontsize=14, fontfamily='DejaVu Serif', fontweight='bold', y=1.02)

    for i in range(n):
        axes[0, i].imshow(X_raw_samples[i], cmap='gray')
        axes[0, i].set_title(f'Raw Sample {i+1}', fontsize=10,
                              fontfamily='DejaVu Serif')
        axes[0, i].axis('off')

        axes[1, i].imshow(X_processed_samples[i], cmap='gray')
        axes[1, i].set_title(f'Processed Sample {i+1}', fontsize=10,
                              fontfamily='DejaVu Serif')
        axes[1, i].axis('off')

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
