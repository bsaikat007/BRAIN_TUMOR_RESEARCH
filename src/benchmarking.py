"""
NeuroDiffusion-XAI: Computational Benchmarking Module
Runtime, CPU usage, RAM usage, inference speed profiling.
Compares NeuroDiffusion-XAI vs lightweight baseline methods.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import time
import os
import psutil
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# ─── System Resource Monitor ──────────────────────────────────────────────────
class ResourceMonitor:
    """Lightweight CPU / RAM usage monitor."""

    def __init__(self):
        self.process = psutil.Process()
        self._start_time = None
        self._start_cpu   = None
        self._start_mem   = None

    def start(self):
        self._start_time = time.perf_counter()
        self._start_cpu  = self.process.cpu_percent(interval=None)
        self._start_mem  = self.process.memory_info().rss / (1024 ** 2)  # MB

    def stop(self) -> dict:
        elapsed = time.perf_counter() - self._start_time
        cpu_pct = self.process.cpu_percent(interval=None)
        mem_mb  = self.process.memory_info().rss / (1024 ** 2)
        return {
            'elapsed_s': elapsed,
            'cpu_pct':   cpu_pct,
            'ram_mb':    mem_mb,
            'delta_ram_mb': mem_mb - self._start_mem
        }


# ─── Baseline Methods ─────────────────────────────────────────────────────────
def _raw_pixel_features(X: np.ndarray, max_dim: int = 64) -> np.ndarray:
    """Flatten and optionally downsample raw pixel features."""
    from skimage.transform import resize
    result = []
    for img in X:
        if img.shape[0] > max_dim:
            img_small = resize(img, (max_dim, max_dim), anti_aliasing=True)
        else:
            img_small = img.astype(np.float64) / 255.0
        result.append(img_small.ravel())
    return np.array(result, dtype=np.float32)


def _hog_features(X: np.ndarray) -> np.ndarray:
    """HOG feature extraction baseline."""
    from skimage.feature import hog
    result = []
    for img in X:
        feat = hog(img, orientations=8, pixels_per_cell=(16, 16),
                   cells_per_block=(2, 2), transform_sqrt=True)
        result.append(feat)
    return np.array(result, dtype=np.float32)


def _glcm_features(X: np.ndarray) -> np.ndarray:
    """Simple GLCM baseline features."""
    from skimage.feature import local_binary_pattern
    result = []
    for img in X:
        lbp  = local_binary_pattern(img, P=16, R=2, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=32, density=True)
        result.append(hist.astype(np.float32))
    return np.array(result, dtype=np.float32)


# ─── Baseline Evaluation ─────────────────────────────────────────────────────
def benchmark_baseline(X_train: np.ndarray, y_train: np.ndarray,
                         X_test: np.ndarray, y_test: np.ndarray,
                         method: str = 'pixel') -> dict:
    """
    Train and evaluate a simple baseline method.
    method: 'pixel' | 'hog' | 'glcm'
    """
    mon = ResourceMonitor()
    mon.start()

    if method == 'pixel':
        F_tr = _raw_pixel_features(X_train)
        F_te = _raw_pixel_features(X_test)
    elif method == 'hog':
        F_tr = _hog_features(X_train)
        F_te = _hog_features(X_test)
    else:
        F_tr = _glcm_features(X_train)
        F_te = _glcm_features(X_test)

    scaler = StandardScaler()
    F_tr   = scaler.fit_transform(F_tr)
    F_te   = scaler.transform(F_te)
    F_tr   = np.nan_to_num(F_tr)
    F_te   = np.nan_to_num(F_te)

    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                  random_state=42, class_weight='balanced')
    clf.fit(F_tr, y_train)
    preds = clf.predict(F_te)
    acc   = accuracy_score(y_test, preds)
    usage = mon.stop()

    # Inference speed (samples/sec)
    t0  = time.perf_counter()
    _   = clf.predict(F_te)
    inf_time = time.perf_counter() - t0
    inf_speed = len(F_te) / (inf_time + 1e-10)

    return {
        'method':      method,
        'accuracy':    acc,
        'n_features':  F_tr.shape[1],
        'elapsed_s':   usage['elapsed_s'],
        'cpu_pct':     usage['cpu_pct'],
        'ram_mb':      usage['ram_mb'],
        'inf_speed':   inf_speed
    }


# ─── NeuroDiffusion-XAI Benchmark ────────────────────────────────────────────
def benchmark_neurodiffusion(F_train: np.ndarray, y_train: np.ndarray,
                               F_test: np.ndarray, y_test: np.ndarray,
                               model, model_name: str) -> dict:
    """Profile the trained NeuroDiffusion-XAI model."""
    mon = ResourceMonitor()
    mon.start()

    model.fit(F_train, y_train)
    preds = model.predict(F_test)
    acc   = accuracy_score(y_test, preds)
    usage = mon.stop()

    t0  = time.perf_counter()
    _   = model.predict(F_test)
    inf_time  = time.perf_counter() - t0
    inf_speed = len(F_test) / (inf_time + 1e-10)

    return {
        'method':     f'NeuroDiffusion-XAI ({model_name})',
        'accuracy':   acc,
        'n_features': F_train.shape[1],
        'elapsed_s':  usage['elapsed_s'],
        'cpu_pct':    usage['cpu_pct'],
        'ram_mb':     usage['ram_mb'],
        'inf_speed':  inf_speed
    }


# ─── Full Benchmarking Suite ──────────────────────────────────────────────────
def run_full_benchmark(X_train, y_train, X_test, y_test,
                        F_train, F_test,
                        best_model, best_model_name: str,
                        output_dir: str) -> pd.DataFrame:
    """Run all benchmarks and produce comparison DataFrame."""
    os.makedirs(output_dir, exist_ok=True)
    results = []

    for method in ['pixel', 'hog', 'glcm']:
        print(f"  Benchmarking baseline: {method}")
        try:
            r = benchmark_baseline(X_train, y_train, X_test, y_test,
                                    method=method)
            results.append(r)
        except Exception as e:
            print(f"    Skipped {method}: {e}")

    print(f"  Benchmarking NeuroDiffusion-XAI ({best_model_name})")
    try:
        r = benchmark_neurodiffusion(F_train, y_train, F_test, y_test,
                                      best_model, best_model_name)
        results.append(r)
    except Exception as e:
        print(f"    Skipped NeuroDiffusion-XAI: {e}")

    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, 'benchmark_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")
    return df


# ─── Benchmark Visualizations ────────────────────────────────────────────────
def plot_benchmark_comparison(df: pd.DataFrame, output_path: str):
    """Multi-panel benchmark comparison figure."""
    metrics = ['accuracy', 'elapsed_s', 'ram_mb', 'inf_speed']
    titles  = ['Accuracy', 'Training Time (s)', 'RAM Usage (MB)',
               'Inference Speed (samples/s)']
    colors  = plt.cm.Set2(np.linspace(0, 1, len(df)))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Computational Benchmark: NeuroDiffusion-XAI vs Baselines',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')

    axes_flat = axes.ravel()
    for ax, metric, title in zip(axes_flat, metrics, titles):
        vals  = df[metric].values
        names = df['method'].tolist()
        x     = np.arange(len(names))
        bars  = ax.bar(x, vals, color=colors, edgecolor='white', linewidth=0.8)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.02,
                    f'{h:.2f}', ha='center', va='bottom', fontsize=8,
                    fontfamily='DejaVu Serif')
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8, fontfamily='DejaVu Serif',
                           rotation=15, ha='right')
        ax.set_title(title, fontsize=11, fontfamily='DejaVu Serif')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_efficiency_radar(df: pd.DataFrame, output_path: str):
    """Radar/spider chart of normalised efficiency metrics."""
    metrics = ['accuracy', 'inf_speed']
    # Normalise 0-1
    df_norm = df.copy()
    for m in metrics:
        col = df[m]
        rng = col.max() - col.min()
        df_norm[m] = (col - col.min()) / (rng + 1e-10)

    # Invert time and RAM (lower is better)
    for m in ['elapsed_s', 'ram_mb']:
        col = df[m]
        rng = col.max() - col.min()
        df_norm[m] = 1.0 - (col - col.min()) / (rng + 1e-10)

    categories  = ['Accuracy', 'Inference\nSpeed',
                   'Time\nEfficiency', 'RAM\nEfficiency']
    norm_metrics = ['accuracy', 'inf_speed', 'elapsed_s', 'ram_mb']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    colors = plt.cm.Set1(np.linspace(0, 1, len(df)))
    fig, ax = plt.subplots(figsize=(8, 8),
                            subplot_kw=dict(polar=True))

    for i, row in df_norm.iterrows():
        vals  = [row[m] for m in norm_metrics]
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=row['method'],
                color=colors[i])
        ax.fill(angles, vals, alpha=0.1, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, fontfamily='DejaVu Serif')
    ax.set_title('Efficiency Radar Chart',
                 fontsize=13, fontfamily='DejaVu Serif',
                 fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)
    ax.spines['polar'].set_visible(False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
