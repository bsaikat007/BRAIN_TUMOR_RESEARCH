---
name: testing-pipeline
description: How to run and validate the NeuroDiffusion-XAI brain-tumor MRI pipeline (CLI, CPU-only) without disturbing the working tree, including branch-vs-base behavior-neutrality checks.
---

# Testing the NeuroDiffusion-XAI pipeline

No web UI, no server, no credentials. Everything is CLI; do **not** record video for shell-only runs.

## Devin Secrets Needed
None.

## Environment
- Python 3.10, CPU-only, deps installed system-wide (`pip install -r requirements.txt`).
  Requires `xgboost`, `lightgbm`, `shap`, `gudhi`, `ripser`, `scikit-image`. `ruff` is at `~/.local/bin/ruff`.
- Dataset lives in `archive/Training` and `archive/Testing` (~175 MB, 7,200 images) — far too slow to run whole.

## Run it in a scratch copy, never in the user's working tree
The pipeline writes into tracked `results/`, `figures/`, `models/`. Use a detached worktree and symlink the dataset:
```bash
git worktree add --detach /tmp/wt_branch HEAD      # branch under test
git worktree add /tmp/wt_master master             # base, for comparison
ln -sfn "$REPO/archive" /tmp/wt_branch/archive
ln -sfn "$REPO/archive" /tmp/wt_master/archive
```
(`git worktree add /tmp/x <branch>` fails if that branch is already checked out — use `--detach HEAD`.)
Afterwards assert `git -C "$REPO" status --porcelain` is empty.

## Useful invocations
- `bash run_full_pipeline.sh --max_per_class 25` — ~5 min, exercises every stage incl. the Ω engine. This is the
  smallest subset that works: with <5 samples/class the Ω engine's `n_splits=5` CV legitimately fails, and
  `--max_per_class 1` crashes in `explainability.plot_group_importance` (`ValueError: cannot convert float NaN
  to integer`) — that crash is pre-existing, useful as a deliberate failure case.
- `python src/main_pipeline.py --help` for flags (`--n_splits`, `--no_sample_figs`, `--no_supremacy`,
  `--run_efficiency_analysis`). Invalid flags make argparse exit 2 — a cheap, fast forced failure.
- Logs are full of tqdm carriage returns: clean with `sed 's/\r/\n/g' log | grep -v "it/s\]"` before grepping.
- Don't run two pipelines concurrently if you care about the `Train_Time_s` / `elapsed_s` / `cpu_pct` columns —
  CPU contention can inflate XGBoost training time by 100x while accuracies stay identical.

## What is deterministic and what is not
- Deterministic (safe for byte-exact branch-vs-base comparison): `build_feature_matrix` output,
  `results/F_train.npy`, `results/F_test.npy`, `feature_group_map()`, all `Accuracy` / `Balanced_Accuracy` /
  `Macro_F1` columns, the `omega_*`/`physics_consistency`/`complexity_index` CSVs.
- **Non**-deterministic (expect diffs, do not report as regressions): everything SHAP-derived —
  `results/shap_group_importance.csv`, the `SHAP` and `Supremacy_Score` columns of
  `results/feature_supremacy_ranking.csv` — because the `shap.KernelExplainer` fallback is unseeded. Prove this
  by re-running the same code twice rather than assuming. Also all timing/CPU/RAM columns.
- `[WARN] SHAP explainer failed (could not convert string to float: '[0E0,...]'); using KernelExplainer.` is
  expected on both base and branch; treat only *new* WARNs/tracebacks as regressions.

## Behavior-neutrality recipe (refactor PRs)
Run the same script with each worktree as CWD (`sys.path.insert(0, os.getcwd())`) over a deterministic image set
(`sorted(os.listdir(class_dir))[:N]` across all 4 classes), hash `build_feature_matrix(X).tobytes()` with sha256,
and compare. Also diff the pipeline's own `results/F_train.npy`/`F_test.npy` between the two runs.

## Lint
`ruff check src` must print `All checks passed!` (config in `pyproject.toml`). To prove the config isn't vacuous,
run `ruff check src --config <branch>/pyproject.toml` inside the base worktree — it should report errors.
