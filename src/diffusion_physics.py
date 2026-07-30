"""
NeuroDiffusion-XAI: Physics-Informed Diffusion Module
PDE-based tumor diffusion modeling using reaction-diffusion equations.

Core PDE:  ∂u/∂t = D∇²u + R(u)
  u   — tumor intensity field
  D   — diffusion coefficient tensor
  R(u) — nonlinear reaction term (Fisher-KPP / logistic growth)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.ndimage import laplace, gaussian_filter, sobel
from scipy.signal import convolve2d
import os
import warnings
warnings.filterwarnings('ignore')


# ─── PDE Solver Parameters ───────────────────────────────────────────────────
D_BASE       = 0.15    # baseline diffusion coefficient
REACTION_R   = 0.08    # reaction / growth rate
DT           = 0.1     # time step  (smaller dt → stable explicit Euler)
N_STEPS      = 50      # temporal integration steps (more steps for better resolution)
SNAPSHOT_AT  = [0, 5, 10, 20, 29, 49]   # frames to snapshot


# ─── Nonlinear Reaction Functions ────────────────────────────────────────────
def reaction_fisher_kpp(u: np.ndarray, r: float = REACTION_R) -> np.ndarray:
    """Fisher-KPP logistic growth: R(u) = r·u·(1 − u)"""
    return r * u * (1.0 - u)


def reaction_bistable(u: np.ndarray, r: float = REACTION_R) -> np.ndarray:
    """Bistable / Allen-Cahn: R(u) = r·u·(1−u)·(u−0.5)"""
    return r * u * (1.0 - u) * (u - 0.5)


# ─── Spatially Adaptive Diffusion Coefficient ────────────────────────────────
def compute_diffusion_coefficient(u: np.ndarray,
                                   base_d: float = D_BASE) -> np.ndarray:
    """
    Spatially adaptive D(x,y) from local gradient magnitude.
    High-gradient regions (edges/boundaries) → reduced diffusion.
    D(x) = base_d · exp(-|∇u|² / σ²)
    """
    gx = sobel(u, axis=1)
    gy = sobel(u, axis=0)
    grad_mag = np.sqrt(gx**2 + gy**2)
    sigma = grad_mag.mean() + 1e-8
    D = base_d * np.exp(-(grad_mag**2) / (sigma**2))
    return D


# ─── 2-D Laplacian (5-point stencil) ─────────────────────────────────────────
def laplacian_5pt(u: np.ndarray) -> np.ndarray:
    """
    Standard 5-point finite-difference Laplacian ∇²u.
    Neumann (zero-flux) boundary conditions via padding.
    """
    u_pad = np.pad(u, 1, mode='edge')
    lap = (u_pad[2:,  1:-1] + u_pad[:-2, 1:-1] +
           u_pad[1:-1, 2:] + u_pad[1:-1, :-2] - 4 * u)
    return lap


# ─── Core PDE Integrator ─────────────────────────────────────────────────────
def solve_diffusion_pde(image: np.ndarray,
                         d_base: float = D_BASE,
                         dt: float = DT,
                         n_steps: int = N_STEPS,
                         reaction_fn=reaction_fisher_kpp,
                         snapshot_steps: list = None) -> dict:
    """
    Integrate  ∂u/∂t = D(x,y)·∇²u + R(u)  via explicit Euler.

    Returns dict with:
      snapshots  — list of (step, field) tuples
      final      — final diffusion field u(T)
      energy     — diffusion energy at each step E(t) = ∫|∇u|² dA
      flux       — total reaction flux at each step
    """
    if snapshot_steps is None:
        snapshot_steps = SNAPSHOT_AT

    u = image.astype(np.float64) / 255.0
    snapshots = []
    energy_series = []
    flux_series = []

    for step in range(n_steps):
        D = compute_diffusion_coefficient(u, base_d=d_base)
        lap = laplacian_5pt(u)
        R = reaction_fn(u)
        u = u + dt * (D * lap + R)
        u = np.clip(u, 0.0, 1.0)

        # Energy  E(t) = ½ ∫|∇u|² dA
        gx = np.gradient(u, axis=1)
        gy = np.gradient(u, axis=0)
        energy = 0.5 * np.mean(gx**2 + gy**2)
        energy_series.append(energy)
        flux_series.append(R.mean())

        if step in snapshot_steps:
            snapshots.append((step, u.copy()))

    return {
        'snapshots': snapshots,
        'final': u,
        'energy': np.array(energy_series),
        'flux':   np.array(flux_series),
        'n_steps': n_steps
    }


# ─── Feature Extraction from Diffusion Fields ────────────────────────────────
def extract_diffusion_features(image: np.ndarray) -> tuple:
    """
    Extract 24-dimensional physics features from PDE diffusion simulation.

    Returns:
        features (np.ndarray of shape (24,)), diffusion_result (dict)
    """
    result = solve_diffusion_pde(image)
    u_final = result['final']
    energy  = result['energy']
    flux    = result['flux']

    from scipy.stats import skew, kurtosis

    # Final field stats
    f_mean  = u_final.mean()
    f_std   = u_final.std()
    f_skew  = float(skew(u_final.ravel()))
    f_kurt  = float(kurtosis(u_final.ravel()))

    # Energy curve
    e_mean  = energy.mean()
    e_std   = energy.std()
    e_slope = float(np.polyfit(np.arange(len(energy)), energy, 1)[0])
    # Curvature via second-order coefficient
    if len(energy) >= 3:
        coeffs  = np.polyfit(np.arange(len(energy)), energy, 2)
        e_curv  = coeffs[0]
    else:
        e_curv  = 0.0

    # Flux curve
    fl_mean  = flux.mean()
    fl_std   = flux.std()
    fl_slope = float(np.polyfit(np.arange(len(flux)), flux, 1)[0])

    # Gradient magnitude
    gx = np.gradient(u_final, axis=1)
    gy = np.gradient(u_final, axis=0)
    grad_mag = np.sqrt(gx**2 + gy**2)
    gm_mean = grad_mag.mean()
    gm_std  = grad_mag.std()
    gm_max  = grad_mag.max()

    # Spatial diffusion heterogeneity
    D_field = compute_diffusion_coefficient(u_final)
    d_mean  = D_field.mean()
    d_std   = D_field.std()

    # Balance ratio  ρ = mean(|R(u)|) / mean(D·∇²u)
    R_field = reaction_fisher_kpp(u_final)
    lap_field = laplacian_5pt(u_final)
    balance = (np.abs(R_field).mean() /
               (np.abs(D_field * lap_field).mean() + 1e-10))

    # Frontal velocity estimate v ≈ 2√(D·r)
    front_vel = 2.0 * np.sqrt(D_field.mean() * REACTION_R)

    # Laplacian of final field
    lap_final = laplacian_5pt(u_final)
    lap_mean = lap_final.mean()
    lap_std  = lap_final.std()
    lap_max  = np.abs(lap_final).max()

    # 2nd spatial moment (spread)
    h, w = u_final.shape
    cx = (u_final * np.arange(w)).sum() / (u_final.sum() + 1e-10)
    cy = (u_final * np.arange(h)[:, None]).sum() / (u_final.sum() + 1e-10)
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    spread = np.sqrt(((u_final * ((xx - cx)**2 + (yy - cy)**2)).sum()) /
                     (u_final.sum() + 1e-10))

    # Energy decay rate
    if len(energy) >= 2 and energy[0] > 1e-10:
        decay_rate = (energy[-1] - energy[0]) / (energy[0] + 1e-10)
    else:
        decay_rate = 0.0

    # Fisher information I = ∫(∂log p / ∂x)² p dx
    p = u_final / (u_final.sum() + 1e-10)
    dp = np.gradient(np.log(p + 1e-10))
    fisher_info = float(np.mean((dp[0]**2 + dp[1]**2) * p))

    features = np.array([
        f_mean, f_std, f_skew, f_kurt,
        e_mean, e_std, e_slope, e_curv,
        fl_mean, fl_std, fl_slope,
        gm_mean, gm_std, gm_max,
        d_mean, d_std,
        balance, front_vel,
        lap_mean, lap_std, lap_max,
        spread, decay_rate, fisher_info
    ], dtype=np.float32)

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features, result


# ─── Diffusion Feature Names ──────────────────────────────────────────────────
DIFFUSION_FEATURE_NAMES = [
    'diff_field_mean', 'diff_field_std', 'diff_field_skew', 'diff_field_kurt',
    'diff_energy_mean', 'diff_energy_std', 'diff_energy_slope', 'diff_energy_curv',
    'diff_flux_mean', 'diff_flux_std', 'diff_flux_slope',
    'diff_gradmag_mean', 'diff_gradmag_std', 'diff_gradmag_max',
    'diff_D_mean', 'diff_D_std',
    'diff_balance_ratio', 'diff_front_vel',
    'diff_lap_mean', 'diff_lap_std', 'diff_lap_max',
    'diff_spatial_spread', 'diff_decay_rate', 'diff_fisher_info'
]


# ─── Visualizations ───────────────────────────────────────────────────────────
def visualize_diffusion_evolution(image: np.ndarray,
                                   output_path: str,
                                   label: str = ''):
    """Generate temporal diffusion evolution figure (publication-grade)."""
    result = solve_diffusion_pde(image, snapshot_steps=SNAPSHOT_AT)
    snapshots = result['snapshots']
    energy    = result['energy']

    n_snap = len(snapshots)
    fig = plt.figure(figsize=(4 * n_snap + 4, 4))
    gs  = fig.add_gridspec(1, n_snap + 1, wspace=0.35)

    cmap = plt.cm.inferno
    for i, (step, field) in enumerate(snapshots):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(field, cmap=cmap, vmin=0, vmax=1, aspect='equal')
        ax.set_title(f't = {step}', fontsize=10, fontfamily='DejaVu Serif')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax_e = fig.add_subplot(gs[0, -1])
    ax_e.plot(energy, color='#C0392B', linewidth=1.8)
    ax_e.set_xlabel('Time Step', fontsize=9, fontfamily='DejaVu Serif')
    ax_e.set_ylabel('Diffusion Energy', fontsize=9, fontfamily='DejaVu Serif')
    ax_e.set_title('Energy Evolution', fontsize=10, fontfamily='DejaVu Serif')
    ax_e.spines[['top', 'right']].set_visible(False)
    ax_e.grid(True, alpha=0.3, linestyle='--')

    sup = f'Reaction-Diffusion Evolution — {label}' if label else \
          'Reaction-Diffusion Field Evolution'
    fig.suptitle(sup, fontsize=12, fontfamily='DejaVu Serif',
                 fontweight='bold', y=1.02)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def visualize_diffusion_heatmap(image: np.ndarray, output_path: str,
                                 label: str = ''):
    """Side-by-side: original | diffusion field | energy gradient."""
    result  = solve_diffusion_pde(image)
    u_final = result['final']
    gx      = np.gradient(u_final, axis=1)
    gy      = np.gradient(u_final, axis=0)
    energy_map = 0.5 * (gx**2 + gy**2)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ['Preprocessed MRI', 'Diffusion Field u(T)', 'Energy Field ½|∇u|²']
    imgs   = [image.astype(np.float32) / 255.0, u_final, energy_map]
    cmaps  = ['gray', 'plasma', 'hot']

    for ax, title, img, cmap in zip(axes, titles, imgs, cmaps):
        im = ax.imshow(img, cmap=cmap, aspect='equal')
        ax.set_title(title, fontsize=11, fontfamily='DejaVu Serif')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    sup = f'Physics Diffusion Analysis — {label}' if label else \
          'Physics-Informed Diffusion Analysis'
    fig.suptitle(sup, fontsize=13, fontfamily='DejaVu Serif',
                 fontweight='bold')
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
