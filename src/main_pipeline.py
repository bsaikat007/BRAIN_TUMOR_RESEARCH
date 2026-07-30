"""
NeuroDiffusion-XAI: Main Orchestration Pipeline
Physics-Informed Fractal Diffusion Intelligence for
Explainable Brain Tumor MRI Classification.

Usage:
    python src/main_pipeline.py
    python src/main_pipeline.py --max_per_class 100 --n_splits 3
"""

import argparse
import os
import sys
import time
import warnings
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing      import load_dataset, generate_preprocessing_summary
from src.diffusion_physics  import (visualize_diffusion_evolution,
                                     visualize_diffusion_heatmap,
                                     DIFFUSION_FEATURE_NAMES)
from src.fractal_analysis   import (visualize_fractal_analysis,
                                     FRACTAL_FEATURE_NAMES)
from src.entropy_engine     import (visualize_entropy_analysis,
                                     ENTROPY_FEATURE_NAMES)
from src.topology_analysis  import (visualize_persistence_diagram,
                                     TOPO_FEATURE_NAMES)
from src.feature_fusion     import (build_feature_matrix, normalize_features,
                                     visualize_correlation_matrix,
                                     visualize_tsne, visualize_pca_variance,
                                     ALL_FEATURE_NAMES, TEXTURE_FEATURE_NAMES)
from src.classifier         import (train_all_models, plot_confusion_matrix,
                                     plot_roc_curves, plot_model_comparison)
from src.explainability     import (build_shap_explainer, compute_shap_values,
                                     shap_global_importance, group_shap_importance,
                                     plot_shap_summary, plot_shap_bar,
                                     plot_group_importance, plot_waterfall)
from src.benchmarking       import (run_full_benchmark, plot_benchmark_comparison,
                                     plot_efficiency_radar)
from src.publication_figures import (plot_framework_architecture,
                                      plot_final_confusion_matrix,
                                      plot_feature_group_summary)
from src.neurodiffusion_supremacy import (
    generate_class_supremacy, plot_physics_fingerprint,
    plot_graphical_abstract, plot_vs_generic_ai, compute_ndci
)
from src.ablation_study import (
    run_ablation, plot_ablation_barplot, plot_ablation_delta
)
from src.feature_supremacy import (
    build_supremacy_ranking, plot_supremacy_ranking,
    plot_supremacy_heatmap
)
from src.omega_efficiency_intelligence import run_efficiency_analysis
from src.neurodiffusion_omega import (
    learn_class_weights, compute_physics_maps, compute_omega_field,
    compute_pcs, plot_class_fingerprints, plot_counterfactual_ablation,
    compute_class_prototype, plot_class_prototype_atlas,
    plot_omega_weight_heatmap, compute_omega_sample_scores,
    extract_batch_maps, PHYSICS_KEYS
)


# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT   = os.path.join(ROOT, 'archive')
TRAIN_DIR   = os.path.join(DATA_ROOT, 'Training')
TEST_DIR    = os.path.join(DATA_ROOT, 'Testing')
FIGURES_DIR = os.path.join(ROOT, 'figures')
RESULTS_DIR = os.path.join(ROOT, 'results')
MODELS_DIR  = os.path.join(ROOT, 'models')
OUTPUTS_DIR = os.path.join(ROOT, 'outputs')

for d in [FIGURES_DIR, RESULTS_DIR, MODELS_DIR, OUTPUTS_DIR]:
    os.makedirs(d, exist_ok=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def _sep(title: str):
    bar = '─' * 60
    print(f"\n{bar}")
    print(f"  {title}")
    print(f"{bar}")


def _save_results(obj: dict, name: str):
    path = os.path.join(RESULTS_DIR, f'{name}.json')
    serialisable = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in obj.items()
                    if not hasattr(v, '__module__')}
    with open(path, 'w') as f:
        json.dump(serialisable, f, indent=2, default=str)
    print(f"  Saved results: {path}")


# ─── Main Pipeline ────────────────────────────────────────────────────────────
def run(max_per_class: int = None, n_splits: int = 5,
        generate_sample_figs: bool = True,
        run_efficiency: bool = False):

    t_pipeline_start = time.time()

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 0 — Framework Architecture Figure
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 0 — Framework Architecture")
    plot_framework_architecture(
        os.path.join(FIGURES_DIR, '00_framework_architecture.png'))

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 1 — Load & Preprocess Dataset
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 1 — Loading & Preprocessing Dataset")
    print(f"  Train dir : {TRAIN_DIR}")
    print(f"  Test dir  : {TEST_DIR}")

    X_train, y_train, label_map, train_paths = load_dataset(
        TRAIN_DIR, max_per_class=max_per_class, verbose=True)
    X_test,  y_test,  _,         test_paths  = load_dataset(
        TEST_DIR, max_per_class=max_per_class, verbose=True)

    print(f"\n  Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"  Classes: {label_map}")

    # Preprocessing summary figure
    if generate_sample_figs and len(X_train) >= 4:
        # Collect raw samples (reload first 4 without preprocessing for viz)
        import cv2
        from pathlib import Path
        raw_samples, proc_samples = [], []
        for i, path in enumerate(train_paths[:4]):
            raw  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if raw is not None:
                raw_samples.append(cv2.resize(raw, (128, 128)))
                proc_samples.append(X_train[i])
        if raw_samples:
            generate_preprocessing_summary(
                raw_samples, proc_samples,
                os.path.join(FIGURES_DIR, '01_preprocessing_comparison.png'))

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 2–5 — Sample Visualisations (one image per class)
    # ──────────────────────────────────────────────────────────────────────────
    if generate_sample_figs:
        _sep("STEP 2-5 — Physics Visualisations (sample images)")
        for cls_idx in sorted(label_map.keys()):
            cls_mask = np.where(y_train == cls_idx)[0]
            if len(cls_mask) == 0:
                continue
            sample_img = X_train[cls_mask[0]]
            cls_name   = label_map[cls_idx]

            print(f"\n  Class: {cls_name}")

            # Diffusion
            visualize_diffusion_evolution(
                sample_img,
                os.path.join(FIGURES_DIR,
                             f'02_diffusion_evolution_{cls_name}.png'),
                label=cls_name.capitalize())

            visualize_diffusion_heatmap(
                sample_img,
                os.path.join(FIGURES_DIR,
                             f'02b_diffusion_heatmap_{cls_name}.png'),
                label=cls_name.capitalize())

            # Fractal
            visualize_fractal_analysis(
                sample_img,
                os.path.join(FIGURES_DIR,
                             f'03_fractal_{cls_name}.png'),
                label=cls_name.capitalize())

            # Entropy
            visualize_entropy_analysis(
                sample_img,
                os.path.join(FIGURES_DIR,
                             f'04_entropy_{cls_name}.png'),
                label=cls_name.capitalize())

            # Topology
            visualize_persistence_diagram(
                sample_img,
                os.path.join(FIGURES_DIR,
                             f'05_topology_{cls_name}.png'),
                label=cls_name.capitalize())

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 6 — Feature Extraction & Fusion
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 6 — Multi-Physics Feature Extraction & Fusion")
    print("  Extracting training features...")
    F_train = build_feature_matrix(X_train, verbose=True)
    print("  Extracting test features...")
    F_test  = build_feature_matrix(X_test,  verbose=True)
    print(f"  Feature matrix: train {F_train.shape}, test {F_test.shape}")

    # Normalize
    F_train_s, F_test_s, scaler = normalize_features(F_train, F_test)

    # Save feature matrices
    np.save(os.path.join(RESULTS_DIR, 'F_train.npy'), F_train)
    np.save(os.path.join(RESULTS_DIR, 'F_test.npy'),  F_test)

    # Feature visualisations
    n_feat_names = ALL_FEATURE_NAMES[:F_train_s.shape[1]]

    visualize_correlation_matrix(
        F_train_s,
        os.path.join(FIGURES_DIR, '06a_feature_correlation.png'))

    visualize_pca_variance(
        F_train_s,
        os.path.join(FIGURES_DIR, '06b_pca_variance.png'))

    if len(X_train) > 30:
        visualize_tsne(
            F_train_s, y_train, label_map,
            os.path.join(FIGURES_DIR, '06c_tsne.png'))

    # Feature group sizes
    group_sizes = {
        'Diffusion': len(DIFFUSION_FEATURE_NAMES),
        'Fractal':   len(FRACTAL_FEATURE_NAMES),
        'Entropy':   len(ENTROPY_FEATURE_NAMES),
        'Topology':  len(TOPO_FEATURE_NAMES),
        'Texture':   len(TEXTURE_FEATURE_NAMES)
    }
    plot_feature_group_summary(
        group_sizes,
        os.path.join(FIGURES_DIR, '06d_feature_group_summary.png'))

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 7 — Classification
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 7 — Lightweight Classification")
    all_results = train_all_models(
        F_train_s, y_train, F_test_s, y_test,
        label_map, models_dir=MODELS_DIR
    )

    # Figures per model
    for model_name, res in all_results.items():
        safe_name = model_name.replace(' ', '_').replace('(', '').replace(')', '')
        plot_confusion_matrix(
            res['confusion_matrix'], label_map,
            os.path.join(FIGURES_DIR, f'07_cm_{safe_name}.png'),
            title=model_name)
        plot_roc_curves(
            res['y_true'], res['y_proba'], label_map,
            os.path.join(FIGURES_DIR, f'07_roc_{safe_name}.png'),
            title=model_name)

    plot_model_comparison(
        all_results,
        os.path.join(FIGURES_DIR, '07_model_comparison.png'))

    # Best model
    best_name = max(all_results, key=lambda n: all_results[n]['accuracy'])
    best_res  = all_results[best_name]
    print(f"\n  Best model: {best_name}  "
          f"Acc={best_res['accuracy']:.4f}  "
          f"BalAcc={best_res['balanced_accuracy']:.4f}")

    # Save summary
    summary_rows = []
    for name, res in all_results.items():
        summary_rows.append({
            'Model':             name,
            'Accuracy':          res['accuracy'],
            'Balanced_Accuracy': res['balanced_accuracy'],
            'Train_Time_s':      res['train_time']
        })
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(RESULTS_DIR, 'classification_summary.csv'), index=False)

    # Publication confusion matrix for best model
    plot_final_confusion_matrix(
        best_res['confusion_matrix'], label_map,
        os.path.join(FIGURES_DIR, '08_final_confusion_matrix.png'),
        model_name=best_name)

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 8 — SHAP Explainability
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 8 — SHAP Explainability")
    best_model = best_res['model']
    explainer  = build_shap_explainer(best_model, F_train_s,
                                       model_name=best_name)
    shap_vals  = compute_shap_values(explainer, F_test_s, max_samples=150)

    global_imp = shap_global_importance(shap_vals)
    feat_names = ALL_FEATURE_NAMES[:F_train_s.shape[1]]

    if global_imp is not None:
        plot_shap_bar(
            global_imp, feat_names,
            os.path.join(FIGURES_DIR, '09a_shap_bar.png'),
            title=best_name)

        group_df = group_shap_importance(global_imp, feat_names)
        plot_group_importance(
            group_df,
            os.path.join(FIGURES_DIR, '09b_shap_group.png'),
            title=best_name)
        group_df.to_csv(
            os.path.join(RESULTS_DIR, 'shap_group_importance.csv'),
            index=False)

        if len(F_test_s) > 0:
            plot_waterfall(
                shap_vals, F_test_s, feat_names,
                sample_idx=0,
                output_path=os.path.join(FIGURES_DIR,
                                          '09c_shap_waterfall.png'),
                true_class=int(y_test[0]))

    plot_shap_summary(
        shap_vals, F_test_s, feat_names,
        os.path.join(FIGURES_DIR, '09d_shap_summary.png'),
        title=best_name)

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 8b — Supremacy Layer: NDSM + NDCI
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 8b — NeuroDiffusion Supremacy Layer")
    SUPREMACY_DIR = os.path.join(FIGURES_DIR, 'supremacy_outputs')
    os.makedirs(SUPREMACY_DIR, exist_ok=True)

    # Generate NDSM + figures for one representative sample per class
    ndsm_by_class = {}
    ndci_rows     = []
    for cls_idx in sorted(label_map.keys()):
        cls_name = label_map[cls_idx]
        mask     = np.where(y_train == cls_idx)[0]
        if len(mask) == 0:
            continue
        sample_img = X_train[mask[0]]
        print(f"\n  Supremacy analysis: {cls_name}")
        try:
            result = generate_class_supremacy(
                sample_img, cls_name, SUPREMACY_DIR)
            ndsm_by_class[cls_name] = result['ndsm_result']
            ndci = result['ndci']
            ndci_rows.append({'Class': cls_name, **ndci})
        except Exception as e:
            print(f"    [WARN] Supremacy failed for {cls_name}: {e}")
            ndsm_by_class[cls_name] = None

    # Multi-physics fingerprint (all classes)
    valid_ndsm = {k: v for k, v in ndsm_by_class.items() if v is not None}
    if len(valid_ndsm) >= 2:
        plot_physics_fingerprint(
            valid_ndsm,
            os.path.join(SUPREMACY_DIR, 'D_multiclass_fingerprint.png'))
        plot_graphical_abstract(
            valid_ndsm,
            os.path.join(SUPREMACY_DIR, 'F_graphical_abstract.png'))

    # NeuroDiffusion vs Generic CNN diagram
    plot_vs_generic_ai(
        os.path.join(SUPREMACY_DIR,
                     'neurodiffusion_vs_generic_ai.png'))

    # NDCI table
    if ndci_rows:
        ndci_df = pd.DataFrame(ndci_rows)
        ndci_path = os.path.join(RESULTS_DIR,
                                  'neurodiffusion_complexity_index.csv')
        ndci_df.to_csv(ndci_path, index=False)
        print(f"\n  Saved NDCI table: {ndci_path}")
        print(ndci_df.to_string(index=False))

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 8c — Ablation Study
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 8c — Ablation Study")
    try:
        ablation_df = run_ablation(F_train_s, y_train,
                                    F_test_s,  y_test)
        abl_path = os.path.join(RESULTS_DIR, 'ablation_study.csv')
        ablation_df.to_csv(abl_path, index=False)
        print(f"  Saved: {abl_path}")
        plot_ablation_barplot(
            ablation_df,
            os.path.join(SUPREMACY_DIR, 'ablation_barplot.png'))
        plot_ablation_delta(
            ablation_df,
            os.path.join(SUPREMACY_DIR, 'ablation_delta.png'))
    except Exception as e:
        print(f"  [WARN] Ablation failed: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 8d — Feature Supremacy Ranking
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 8d — Physics Feature Supremacy Ranking")
    try:
        supremacy_df = build_supremacy_ranking(
            F_train_s, y_train, F_test_s,
            shap_importance=global_imp)
        sup_path = os.path.join(RESULTS_DIR,
                                 'feature_supremacy_ranking.csv')
        supremacy_df.to_csv(sup_path, index=False)
        print(f"  Saved: {sup_path}")
        plot_supremacy_ranking(
            supremacy_df,
            os.path.join(SUPREMACY_DIR,
                          'physics_feature_supremacy_ranking.png'))
        plot_supremacy_heatmap(
            supremacy_df,
            os.path.join(SUPREMACY_DIR,
                          'supremacy_heatmap.png'))
    except Exception as e:
        print(f"  [WARN] Supremacy ranking failed: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 8e — NeuroDiffusion-Ω Self-Calibrating Engine
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 8e — NeuroDiffusion-Ω Engine")
    OMEGA_DIR = os.path.join(FIGURES_DIR, 'omega_outputs')
    os.makedirs(OMEGA_DIR, exist_ok=True)

    try:
        # 1. Learn class-wise adaptive weights via CV
        print("  Learning class-wise physics weights (CV optimisation)...")
        class_weights, weight_df = learn_class_weights(
            F_train_s, y_train, label_map, n_splits=min(5, n_splits))
        weight_df.to_csv(
            os.path.join(RESULTS_DIR, 'omega_class_weights.csv'),
            index=False)
        print(f"  Saved: {os.path.join(RESULTS_DIR, 'omega_class_weights.csv')}")
        print(weight_df.to_string(index=False))

        # Weight heatmap
        plot_omega_weight_heatmap(
            weight_df,
            os.path.join(OMEGA_DIR, 'omega_weight_heatmap.png'))

        # 2. Extract batch maps (limited set for speed)
        max_batch = min(20, (max_per_class or 20))
        print(f"\n  Extracting batch physics maps ({max_batch}/class)...")
        batch_data = extract_batch_maps(
            X_train, y_train, label_map, max_per_class=max_batch)

        # 3. Multi-scale fingerprint
        fingerprint_data = {
            cls: batch_data[cls]['scalars']
            for cls in batch_data
        }
        plot_class_fingerprints(
            fingerprint_data,
            os.path.join(OMEGA_DIR, 'class_physics_fingerprints.png'))

        # 4. Counterfactual ablation (one representative per class)
        for cls_idx in sorted(label_map.keys()):
            cls_name = label_map[cls_idx]
            bd       = batch_data.get(cls_name, {})
            if not bd.get('images'):
                continue
            sample_img  = bd['images'][0]
            sample_maps = bd['maps'][0]
            w_cls       = class_weights.get(
                cls_name, {m: 0.2 for m in PHYSICS_KEYS})
            plot_counterfactual_ablation(
                sample_img, sample_maps, w_cls,
                cls_name.capitalize(),
                os.path.join(OMEGA_DIR,
                             f'counterfactual_{cls_name}.png'))

        # Combined counterfactual: grid of Ω fields (full vs ablations) per class
        _classes_avail = [label_map[ci] for ci in sorted(label_map.keys())
                          if batch_data.get(label_map[ci], {}).get('images')]
        ablate_keys = [None, 'diffusion', 'entropy', 'topology', 'fractal']
        ablate_lbls = ['Full Ω', 'No Diffusion', 'No Entropy',
                       'No Topology', 'No Fractal']
        import matplotlib.pyplot as _plt
        _fig, _axes = _plt.subplots(
            len(_classes_avail), len(ablate_keys),
            figsize=(4 * len(ablate_keys), 4 * len(_classes_avail)))
        if len(_classes_avail) == 1:
            _axes = _axes[np.newaxis, :]
        _fig.suptitle(
            'Counterfactual Physics Ablation: Ω Response Field per Class',
            fontsize=13, fontfamily='DejaVu Serif', fontweight='bold', y=1.01)
        for _ri, _cn in enumerate(_classes_avail):
            _bd   = batch_data[_cn]
            _smaps = _bd['maps'][0]
            _wc   = class_weights.get(_cn, {m: 0.2 for m in PHYSICS_KEYS})
            for _ci, (_ak, _al) in enumerate(zip(ablate_keys, ablate_lbls)):
                _ax = _axes[_ri, _ci]
                if _ak is None:
                    _om = compute_omega_field(_smaps, _wc)
                else:
                    _tm = {k: (np.zeros_like(v) if k == _ak else v)
                           for k, v in _smaps.items()}
                    _om = compute_omega_field(_tm, _wc)
                _im = _ax.imshow(_om, cmap='inferno',
                                  aspect='equal', vmin=0, vmax=1)
                _ax.axis('off')
                if _ri == 0:
                    _ax.set_title(_al, fontsize=9, fontfamily='DejaVu Serif')
                if _ci == 0:
                    _ax.set_ylabel(_cn.capitalize(), fontsize=10,
                                   fontfamily='DejaVu Serif', fontweight='bold')
        _plt.tight_layout()
        _cf_path = os.path.join(OMEGA_DIR, 'counterfactual_physics_ablation.png')
        _fig.savefig(_cf_path, dpi=300, bbox_inches='tight', facecolor='white')
        _plt.close(_fig)
        print(f"  Saved: {_cf_path}")

        # 5. Class prototype atlas
        print("\n  Building class prototype atlas...")
        prototypes = {}
        for cls_idx in sorted(label_map.keys()):
            cls_name = label_map[cls_idx]
            bd       = batch_data.get(cls_name, {})
            if not bd.get('images'):
                continue
            imgs_arr = np.stack(bd['images'], axis=0)
            w_cls    = class_weights.get(
                cls_name, {m: 0.2 for m in PHYSICS_KEYS})
            proto    = compute_class_prototype(
                imgs_arr, bd['maps'], w_cls)
            prototypes[cls_name] = proto

        if prototypes:
            plot_class_prototype_atlas(
                prototypes,
                os.path.join(OMEGA_DIR, 'class_prototype_atlas.png'))

        # 6. Per-sample Omega scores + PCS (test set, limited)
        n_score = min(60, len(X_test))
        print(f"\n  Computing Omega sample scores ({n_score} test samples)...")
        omega_score_df = compute_omega_sample_scores(
            X_test[:n_score], y_test[:n_score],
            label_map, class_weights)
        omega_score_df.to_csv(
            os.path.join(RESULTS_DIR, 'omega_sample_scores.csv'),
            index=False)
        print(f"  Saved: {os.path.join(RESULTS_DIR, 'omega_sample_scores.csv')}")

        # PCS sub-table
        pcs_cols = ['sample_idx', 'class', 'PCS',
                    'diffusion_smoothness', 'entropy_balance',
                    'fractal_stability', 'topology_strength',
                    'gradient_coherence']
        pcs_df = omega_score_df[pcs_cols]
        pcs_df.to_csv(
            os.path.join(RESULTS_DIR, 'physics_consistency_scores.csv'),
            index=False)
        print(f"  Saved: {os.path.join(RESULTS_DIR, 'physics_consistency_scores.csv')}")
        print(f"\n  Mean PCS by class:")
        print(pcs_df.groupby('class')['PCS'].mean().to_string())

    except Exception as e:
        import traceback
        print(f"  [WARN] Omega engine failed: {e}")
        traceback.print_exc()

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 9 — Computational Benchmarking
    # ──────────────────────────────────────────────────────────────────────────
    _sep("STEP 9 — Computational Benchmarking")
    bench_df = run_full_benchmark(
        X_train, y_train, X_test, y_test,
        F_train_s, F_test_s,
        best_model, best_name,
        output_dir=RESULTS_DIR
    )

    if len(bench_df) > 0:
        plot_benchmark_comparison(
            bench_df,
            os.path.join(FIGURES_DIR, '10a_benchmark_comparison.png'))
        if len(bench_df) >= 2:
            plot_efficiency_radar(
                bench_df,
                os.path.join(FIGURES_DIR, '10b_efficiency_radar.png'))

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 10 — NeuroDiffusion-ΩE Efficiency Intelligence
    # ──────────────────────────────────────────────────────────────────────────
    if run_efficiency:
        _sep("STEP 10 — NeuroDiffusion-ΩE Efficiency Intelligence")
        EFF_DIR = os.path.join(FIGURES_DIR, 'efficiency_outputs')
        try:
            _omega_scores = None
            _oss_path = os.path.join(RESULTS_DIR, 'omega_sample_scores.csv')
            if os.path.exists(_oss_path):
                _omega_scores = pd.read_csv(_oss_path)
            _ndci_df = None
            _ndci_path = os.path.join(RESULTS_DIR,
                                       'neurodiffusion_complexity_index.csv')
            if os.path.exists(_ndci_path):
                _ndci_df = pd.read_csv(_ndci_path)
            # AUC from best model
            from sklearn.preprocessing import label_binarize
            from sklearn.metrics import roc_auc_score, f1_score
            _y_bin  = label_binarize(y_test,
                                      classes=sorted(np.unique(y_test)))
            try:
                _proba  = best_model.predict_proba(F_test_s)
                _auc    = roc_auc_score(_y_bin, _proba,
                                         multi_class='ovr', average='macro')
            except Exception:
                _auc = float('nan')
            _f1 = best_res.get('macro_f1',
                    f1_score(best_model.predict(F_test_s), y_test,
                              average='macro', zero_division=0))
            run_efficiency_analysis(
                X_train=X_train, y_train=y_train,
                X_test=X_test,   y_test=y_test,
                F_train=F_train_s, F_test=F_test_s,
                best_accuracy=best_res['accuracy'],
                best_f1=_f1,
                best_auc=_auc,
                best_clf_name=best_name,
                total_runtime_s=time.time() - t_pipeline_start,
                omega_score_df=_omega_scores,
                ndci_df=_ndci_df,
                output_dir=EFF_DIR,
                results_dir=RESULTS_DIR,
                models_dir=MODELS_DIR,
            )
        except Exception as _e:
            import traceback as _tb
            print(f"  [WARN] Efficiency analysis failed: {_e}")
            _tb.print_exc()

    # ──────────────────────────────────────────────────────────────────────────
    # FINAL SUMMARY
    # ──────────────────────────────────────────────────────────────────────────
    total_time = time.time() - t_pipeline_start
    _sep("PIPELINE COMPLETE")
    print(f"  Total runtime     : {total_time:.1f} s ({total_time/60:.1f} min)")
    print(f"  Best classifier   : {best_name}")
    print(f"  Test accuracy     : {best_res['accuracy']:.4f}")
    print(f"  Balanced accuracy : {best_res['balanced_accuracy']:.4f}")
    print(f"\n  Figures saved to  : {FIGURES_DIR}")
    print(f"  Results saved to  : {RESULTS_DIR}")
    print(f"  Models saved to   : {MODELS_DIR}")

    # Write final report
    report_path = os.path.join(RESULTS_DIR, 'final_report.txt')
    with open(report_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("NeuroDiffusion-XAI — Final Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Dataset\n")
        f.write(f"  Train size : {len(y_train)}\n")
        f.write(f"  Test size  : {len(y_test)}\n")
        f.write(f"  Classes    : {label_map}\n\n")
        f.write(f"Feature Space\n")
        f.write(f"  Total features : {F_train_s.shape[1]}\n")
        for grp, cnt in group_sizes.items():
            f.write(f"  {grp:12s}: {cnt} features\n")
        f.write("\nClassification Results\n")
        for row in summary_rows:
            f.write(f"  {row['Model']:20s}  Acc={row['Accuracy']:.4f}  "
                    f"BalAcc={row['Balanced_Accuracy']:.4f}  "
                    f"Time={row['Train_Time_s']:.1f}s\n")
        f.write(f"\nTotal Pipeline Time: {total_time:.1f} s\n")

    print(f"\n  Final report: {report_path}")
    return all_results, F_train_s, F_test_s, y_train, y_test, label_map


# ─── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NeuroDiffusion-XAI Pipeline')
    parser.add_argument('--max_per_class', type=int, default=None,
                        help='Max images per class (None = all)')
    parser.add_argument('--n_splits', type=int, default=5,
                        help='CV folds')
    parser.add_argument('--no_sample_figs', action='store_true',
                        help='Skip per-class sample visualisations')
    parser.add_argument('--no_supremacy', action='store_true',
                        help='Skip supremacy layer (faster runs)')
    parser.add_argument('--run_efficiency_analysis', action='store_true',
                        help='Run ΩE efficiency intelligence analysis')
    args = parser.parse_args()

    run(
        max_per_class=args.max_per_class,
        n_splits=args.n_splits,
        generate_sample_figs=not args.no_sample_figs,
        run_efficiency=args.run_efficiency_analysis,
    )

