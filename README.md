# NeuroDiffusion-XAI

**Physics-Informed Fractal Diffusion Intelligence for Explainable Brain Tumor MRI Classification**

> A publication-grade, CPU-efficient, mathematically grounded medical intelligence framework.  
> Target: Elsevier / Springer / IEEE journal quality.

---

## Framework Overview

NeuroDiffusion-XAI unifies five computational physics modalities into a single explainable brain tumor characterisation framework — **no deep learning, no GPU required**.

```
Brain Tumor MRI
      │
      ▼
┌─────────────────────────────────────────────────────┐
│  Preprocessing (CLAHE + Perona-Malik PDE + Skull)   │
└─────────────────────────────────────────────────────┘
      │
      ▼
┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
│Diffusion │ │ Fractal  │ │ Entropy  │ │Topology  │ │ Texture  │
│ PDE      │ │Geometry  │ │ Physics  │ │  (TDA)   │ │ Stats    │
│ (24-D)   │ │ (20-D)   │ │ (30-D)   │ │ (25-D)   │ │ (20-D)   │
└──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘
      │           │           │             │             │
      └───────────┴───────────┴─────────────┴─────────────┘
                              │
                    119-D Physics Feature Vector
                              │
            ┌─────────────────┴─────────────────┐
            │                                   │
  ┌─────────────────────┐          ┌────────────────────────────┐
  │ XGBoost / RF /      │          │  SUPREMACY LAYER           │
  │ LightGBM / SVM      │          │  NeuroDiffusion Signature  │
  └─────────────────────┘          │  Map (NDSM) + NDCI Score   │
            │                      └────────────────────────────┘
            ▼
  ┌─────────────────────┐
  │  SHAP Explainability│
  │  + Ablation Study   │
  │  + Supremacy Ranking│
  └─────────────────────┘
```

### NeuroDiffusion Signature Map (NDSM)

The NDSM is a **spatially-resolved physics fusion map** — unique to this framework:

```
NDSM(x,y) = 0.20·D̃(x,y) + 0.20·Ẽ(x,y) + 0.15·F̃(x,y)
           + 0.20·H̃(x,y) + 0.15·T̃(x,y) + 0.10·G̃(x,y)
```

All component maps normalised to [0,1] before fusion.

### NeuroDiffusion Complexity Index (NDCI)

Physics-grounded scalar complexity score per image (0–10 scale):

```
NDCI = α·E_mean + β·(D_f/2) + γ·(H/8) + δ·Λ_mean + ε·ΣPers + ζ·σ_tex
```

---

## Core Physics

| Module | Mathematics |
|--------|-------------|
| Reaction-Diffusion PDE | ∂u/∂t = D(x,y)∇²u + r·u·(1−u) |
| Fractal Dimension | D_f = −lim log N(ε) / log ε |
| Shannon Entropy | H = −∑ p_i log₂ p_i |
| Rényi Entropy | H_α = (1/(1−α)) log ∑ p_i^α |
| Tsallis Entropy | S_q = (1/(q−1))(1 − ∑ p_i^q) |
| Persistent Homology | β₀ (components), β₁ (loops) |

---

## Project Structure

```
Brain Tumor/
├── archive/
│   ├── Training/        # glioma, meningioma, pituitary, notumor
│   └── Testing/
├── src/
│   ├── preprocessing.py      # CLAHE, anisotropic diffusion, skull norm
│   ├── diffusion_physics.py  # PDE reaction-diffusion feature engine
│   ├── fractal_analysis.py   # Box-counting, lacunarity, boundary metrics
│   ├── entropy_engine.py     # Shannon, Rényi, Tsallis, wavelet entropy
│   ├── topology_analysis.py  # Persistent homology (Gudhi/Ripser)
│   ├── feature_fusion.py     # 119-D physics feature vector construction
│   ├── classifier.py         # XGBoost, RF, LightGBM, SVM
│   ├── explainability.py     # SHAP global/local/group attribution
│   ├── benchmarking.py       # CPU/RAM/runtime profiling
│   ├── publication_figures.py # Publication-grade figure generation
│   ├── neurodiffusion_supremacy.py  # NDSM + NDCI + supremacy figures
│   ├── ablation_study.py     # Per-group feature ablation
│   ├── feature_supremacy.py  # Physics feature ranking (SHAP+RF+MI)
│   └── main_pipeline.py      # Full orchestration pipeline
├── figures/
│   ├── supremacy_outputs/   # NDSM, radar, 3-D surface, fingerprint
│   └── ...                  # All other publication figures (300 DPI)
├── results/             # CSV/JSON results, feature matrices
├── models/              # Saved classifier models
├── manuscript/
│   ├── manuscript.tex   # Elsevier-format LaTeX paper
│   └── novelty_claims.md  # Reviewer-proof novelty positioning
├── requirements.txt
├── run_pipeline.sh
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

### Key dependencies
- `numpy`, `scipy`, `opencv-python`, `scikit-image`, `scikit-learn`
- `xgboost`, `lightgbm`, `shap`
- `gudhi`, `ripser`, `persim`
- `pywavelets`, `matplotlib`, `seaborn`, `pandas`, `psutil`

---

## Usage

### Full pipeline (all images)
```bash
python src/main_pipeline.py
```

### Quick test (100 images/class)
```bash
python src/main_pipeline.py --max_per_class 100
```

### Skip per-class sample figures (faster)
```bash
python src/main_pipeline.py --max_per_class 200 --no_sample_figs
```

### Shell script
```bash
chmod +x run_pipeline.sh
./run_pipeline.sh --max_per_class 150
```

---

## Generated Outputs

| File | Description |
|------|-------------|
| `figures/00_framework_architecture.png` | Framework diagram |
| `figures/01_preprocessing_comparison.png` | Before/after preprocessing |
| `figures/02_diffusion_evolution_*.png` | PDE temporal evolution per class |
| `figures/03_fractal_*.png` | Fractal analysis per class |
| `figures/04_entropy_*.png` | Entropy physics per class |
| `figures/05_topology_*.png` | Persistence diagrams per class |
| `figures/06a_feature_correlation.png` | Feature correlation matrix |
| `figures/06c_tsne.png` | t-SNE feature space embedding |
| `figures/07_cm_*.png` | Confusion matrices |
| `figures/07_roc_*.png` | ROC curves |
| `figures/09a_shap_bar.png` | SHAP feature importance |
| `figures/09b_shap_group.png` | Physics module attribution |
| `figures/10a_benchmark_comparison.png` | Computational benchmarks |
| `figures/supremacy_outputs/A_ndsm_*.png` | NDSM 8-panel map per class |
| `figures/supremacy_outputs/B_risk_overlay_*.png` | Physics-risk overlay + contour |
| `figures/supremacy_outputs/C_radar_*.png` | Complexity radar chart per class |
| `figures/supremacy_outputs/D_multiclass_fingerprint.png` | Class-wise physics fingerprint |
| `figures/supremacy_outputs/E_3d_surface_*.png` | 3-D NDSM surface per class |
| `figures/supremacy_outputs/F_graphical_abstract.png` | Manuscript graphical abstract |
| `figures/supremacy_outputs/neurodiffusion_vs_generic_ai.png` | Framework comparison diagram |
| `figures/supremacy_outputs/ablation_barplot.png` | Ablation study bar chart |
| `figures/supremacy_outputs/ablation_delta.png` | Ablation delta from full model |
| `figures/supremacy_outputs/physics_feature_supremacy_ranking.png` | Feature supremacy ranking |
| `figures/supremacy_outputs/supremacy_heatmap.png` | Supremacy score heatmap |
| `results/classification_summary.csv` | All model metrics |
| `results/neurodiffusion_complexity_index.csv` | NDCI scores per class |
| `results/ablation_study.csv` | Ablation study results |
| `results/feature_supremacy_ranking.csv` | Feature ranking table |
| `results/final_report.txt` | Complete summary report |
| `manuscript/manuscript.tex` | LaTeX manuscript |
| `manuscript/novelty_claims.md` | Reviewer-proof novelty document |

---

## Research Positioning

This work targets Elsevier/Springer/IEEE journals in:
- *Computers in Biology and Medicine*
- *Expert Systems with Applications*
- *Medical Image Analysis*
- *IEEE Transactions on Medical Imaging*

**Key novelty**: First unified framework combining reaction-diffusion PDE physics, fractal geometry, Tsallis/Rényi entropy spectra, and persistent homology TDA — with a novel NeuroDiffusion Signature Map (NDSM), physics complexity index (NDCI), and SHAP-to-physics-module attribution — for explainable, CPU-efficient brain tumor MRI decision support.

> This is a **computational medical physics engine**, not a machine learning classifier. See `manuscript/novelty_claims.md` for full reviewer-proof positioning.

---

## Citation

```bibtex
@article{neurodiffusion_xai_2024,
  title   = {NeuroDiffusion-XAI: Physics-Informed Fractal Diffusion Intelligence
             for Explainable Brain Tumor MRI Classification},
  author  = {Author, A. and Author, B.},
  journal = {Computers in Biology and Medicine},
  year    = {2024}
}
```
