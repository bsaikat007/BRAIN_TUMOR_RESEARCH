#!/usr/bin/env bash
# ============================================================
# NeuroDiffusion-XAI — Pipeline Runner
# Usage:
#   ./run_pipeline.sh                     # full dataset
#   ./run_pipeline.sh --max_per_class 150 # quick test
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  NeuroDiffusion-XAI Pipeline"
echo "  Physics-Informed Fractal Diffusion Intelligence"
echo "============================================================"

# Install dependencies if needed
if ! python -c "import xgboost" 2>/dev/null; then
    echo "[INFO] Installing dependencies..."
    pip install -r requirements.txt --quiet
fi

# Run pipeline
python src/main_pipeline.py "$@"

echo ""
echo "============================================================"
echo "  Pipeline complete. Check figures/ and results/ directories."
echo "============================================================"
