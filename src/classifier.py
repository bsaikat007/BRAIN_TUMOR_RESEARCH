"""
NeuroDiffusion-XAI: Lightweight Classification Module
XGBoost, Random Forest, SVM, LightGBM — CPU-only, no deep learning.
Full cross-validation, confusion matrix, ROC, PR curves.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
    average_precision_score
)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


# ─── Model Definitions ────────────────────────────────────────────────────────
def build_classifiers(n_classes: int, random_state: int = 42) -> dict:
    """Return dict of {name: estimator}."""
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=500, max_depth=15, min_samples_split=5,
            min_samples_leaf=2, max_features='sqrt', n_jobs=-1,
            class_weight='balanced', random_state=random_state
        ),
        'SVM (RBF)': SVC(
            kernel='rbf', C=5.0, gamma='scale',
            class_weight='balanced', probability=True,
            random_state=random_state
        ),
    }
    if HAS_XGB:
        models['XGBoost'] = XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, reg_alpha=0.1,
            reg_lambda=0.1, use_label_encoder=False, eval_metric='mlogloss',
            n_jobs=-1, random_state=random_state, verbosity=0
        )
    if HAS_LGB:
        models['LightGBM'] = LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, num_leaves=31,
            reg_alpha=0.1, reg_lambda=0.1, class_weight='balanced',
            n_jobs=-1, random_state=random_state, verbose=-1
        )
    return models


# ─── Cross-Validated Evaluation ───────────────────────────────────────────────
def evaluate_model_cv(model, X: np.ndarray, y: np.ndarray,
                       label_map: dict, n_splits: int = 5,
                       random_state: int = 42) -> dict:
    """
    Stratified k-fold CV evaluation.
    Returns dict with metrics, predictions, probabilities.
    """
    skf  = StratifiedKFold(n_splits=n_splits, shuffle=True,
                            random_state=random_state)
    classes = sorted(label_map.keys())
    n_classes = len(classes)

    all_preds = []
    all_proba = []
    all_true  = []
    fold_accs = []

    t_start = time.time()
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # Compute balanced sample weights for models that benefit from them
        try:
            sw = compute_sample_weight('balanced', y_tr)
        except Exception:
            sw = None

        fit_kwargs = {}
        if sw is not None:
            fit_kwargs['sample_weight'] = sw

        model.fit(X_tr, y_tr, **fit_kwargs)
        preds = model.predict(X_val)
        proba = model.predict_proba(X_val) if hasattr(model, 'predict_proba') \
                else np.eye(n_classes)[preds]

        all_preds.extend(preds.tolist())
        all_proba.extend(proba.tolist())
        all_true.extend(y_val.tolist())
        fold_accs.append(accuracy_score(y_val, preds))

    elapsed = time.time() - t_start

    all_preds = np.array(all_preds)
    all_proba = np.array(all_proba)
    all_true  = np.array(all_true)

    acc  = accuracy_score(all_true, all_preds)
    bacc = balanced_accuracy_score(all_true, all_preds)
    report = classification_report(
        all_true, all_preds,
        target_names=[label_map[c] for c in classes],
        output_dict=True
    )
    cm = confusion_matrix(all_true, all_preds, labels=classes)

    return {
        'accuracy': acc,
        'balanced_accuracy': bacc,
        'fold_accuracies': fold_accs,
        'mean_fold_acc': np.mean(fold_accs),
        'std_fold_acc':  np.std(fold_accs),
        'report': report,
        'confusion_matrix': cm,
        'y_true': all_true,
        'y_pred': all_preds,
        'y_proba': all_proba,
        'elapsed_seconds': elapsed,
        'label_map': label_map,
        'classes': classes
    }


# ─── Full Training Pipeline ───────────────────────────────────────────────────
def train_all_models(F_train: np.ndarray, y_train: np.ndarray,
                      F_test: np.ndarray,  y_test: np.ndarray,
                      label_map: dict,
                      models_dir: str = 'models') -> dict:
    """Train all models, return results dict."""
    os.makedirs(models_dir, exist_ok=True)
    classifiers = build_classifiers(len(label_map))
    all_results = {}

    for name, clf in classifiers.items():
        print(f"\n  Training {name}...")
        t0 = time.time()
        try:
            sw = compute_sample_weight('balanced', y_train)
            clf.fit(F_train, y_train, sample_weight=sw)
        except Exception:
            clf.fit(F_train, y_train)
        train_time = time.time() - t0

        preds   = clf.predict(F_test)
        proba   = clf.predict_proba(F_test) \
                  if hasattr(clf, 'predict_proba') \
                  else np.eye(len(label_map))[preds]

        acc     = accuracy_score(y_test, preds)
        bacc    = balanced_accuracy_score(y_test, preds)
        report  = classification_report(
            y_test, preds,
            target_names=[label_map[c] for c in sorted(label_map.keys())],
            output_dict=True
        )
        cm = confusion_matrix(y_test, preds,
                               labels=sorted(label_map.keys()))

        # Save model
        model_path = os.path.join(models_dir,
                                   f"{name.replace(' ', '_')}.pkl")
        joblib.dump(clf, model_path)

        all_results[name] = {
            'model':            clf,
            'model_path':       model_path,
            'accuracy':         acc,
            'balanced_accuracy': bacc,
            'report':           report,
            'confusion_matrix': cm,
            'y_true':           y_test,
            'y_pred':           preds,
            'y_proba':          proba,
            'train_time':       train_time,
            'label_map':        label_map,
            'classes':          sorted(label_map.keys())
        }
        print(f"    Acc={acc:.4f}  BalAcc={bacc:.4f}  "
              f"Time={train_time:.1f}s")

    return all_results


# ─── Confusion Matrix Figure ──────────────────────────────────────────────────
def plot_confusion_matrix(cm: np.ndarray, label_map: dict,
                           output_path: str, title: str = ''):
    """Publication-grade confusion matrix."""
    import seaborn as sns
    classes = [label_map[k] for k in sorted(label_map.keys())]
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'Confusion Matrix — {title}',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')

    for ax, data, fmt, t in zip(axes, [cm, cm_norm],
                                  ['d', '.2f'],
                                  ['Counts', 'Normalised']):
        sns.heatmap(data, annot=True, fmt=fmt, cmap='Blues', ax=ax,
                    xticklabels=classes, yticklabels=classes,
                    linewidths=0.5, linecolor='#e0e0e0',
                    cbar_kws={'shrink': 0.8})
        ax.set_xlabel('Predicted', fontsize=10, fontfamily='DejaVu Serif')
        ax.set_ylabel('True', fontsize=10, fontfamily='DejaVu Serif')
        ax.set_title(t, fontsize=11, fontfamily='DejaVu Serif')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── ROC Curves ──────────────────────────────────────────────────────────────
def plot_roc_curves(y_true: np.ndarray, y_proba: np.ndarray,
                    label_map: dict, output_path: str, title: str = ''):
    """Multi-class OvR ROC curves."""
    classes    = sorted(label_map.keys())
    n_classes  = len(classes)
    y_bin      = label_binarize(y_true, classes=classes)
    colors     = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A']

    fig, ax = plt.subplots(figsize=(8, 7))

    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2,
                label=f'{label_map[cls]}  AUC={roc_auc:.3f}')

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=11, fontfamily='DejaVu Serif')
    ax.set_ylabel('True Positive Rate', fontsize=11, fontfamily='DejaVu Serif')
    ax.set_title(f'ROC Curves (OvR) — {title}',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ─── Model Comparison Figure ──────────────────────────────────────────────────
def plot_model_comparison(all_results: dict, output_path: str):
    """Bar chart comparing accuracy/balanced-accuracy across models."""
    names  = list(all_results.keys())
    accs   = [all_results[n]['accuracy'] for n in names]
    baccs  = [all_results[n]['balanced_accuracy'] for n in names]

    x = np.arange(len(names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - w/2, accs,  w, label='Accuracy',
                   color='#3D5A80', edgecolor='white', linewidth=0.8)
    bars2 = ax.bar(x + w/2, baccs, w, label='Balanced Accuracy',
                   color='#E76F51', edgecolor='white', linewidth=0.8)

    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                f'{h:.3f}', ha='center', va='bottom', fontsize=8,
                fontfamily='DejaVu Serif')

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontfamily='DejaVu Serif')
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score', fontsize=11, fontfamily='DejaVu Serif')
    ax.set_title('NeuroDiffusion-XAI: Classifier Performance Comparison',
                 fontsize=13, fontfamily='DejaVu Serif', fontweight='bold')
    ax.legend(fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")
