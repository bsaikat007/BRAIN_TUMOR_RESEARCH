#!/usr/bin/env bash
# ============================================================
# NeuroDiffusion-XAI — Full Pipeline Runner with Output
# Usage:
#   ./run_full_pipeline.sh                        # full dataset
#   ./run_full_pipeline.sh --max_per_class 100    # subset
#   ./run_full_pipeline.sh --max_per_class 50 --no_supremacy
# ============================================================

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

echo "============================================================"
echo "  NeuroDiffusion-XAI — Full Pipeline + Final Output"
echo "============================================================"

# Install dependencies if needed
if ! python -c "import xgboost" 2>/dev/null; then
    echo "[INFO] Installing dependencies..."
    pip install -r requirements.txt --quiet || exit 1
fi

# Run pipeline and capture exit code (no `set -e`: the report below must be
# printed even when the pipeline fails, and the exit code is propagated at the end)
python src/main_pipeline.py "$@"
PIPELINE_EXIT=$?

echo ""
echo "============================================================"
echo "  PIPELINE EXIT CODE: $PIPELINE_EXIT"
echo "============================================================"

# Display final outputs regardless of exit code
FINAL_REPORT="$SCRIPT_DIR/results/final_report.txt"
CLASSIFICATION_CSV="$SCRIPT_DIR/results/classification_summary.csv"

if [ -f "$FINAL_REPORT" ]; then
    echo ""
    echo "──── FINAL REPORT ──────────────────────────────────────"
    cat "$FINAL_REPORT"
    echo "────────────────────────────────────────────────────────"
else
    echo "[WARN] final_report.txt not found."
fi

if [ -f "$CLASSIFICATION_CSV" ]; then
    echo ""
    echo "──── CLASSIFICATION SUMMARY ────────────────────────────"
    cat "$CLASSIFICATION_CSV"
    echo "────────────────────────────────────────────────────────"
else
    echo "[WARN] classification_summary.csv not found."
fi

echo ""
echo "──── FIGURES GENERATED ──────────────────────────────────"
ls -1 "$SCRIPT_DIR/figures" | sed 's/^/  /'
echo "────────────────────────────────────────────────────────"

echo ""
echo "Done. Check results/ and figures/ directories for full outputs."
exit $PIPELINE_EXIT