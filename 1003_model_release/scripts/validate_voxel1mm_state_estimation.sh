#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="$PROJECT_ROOT/models/static_shape_transformer_large_voxel1mm"

"$PYTHON_BIN" "$PROJECT_ROOT/python/evaluate_sim_selected_state_estimation.py" \
  --checkpoint "$MODEL_DIR/static_shape_transformer.pt" \
  --training-csv "$PROJECT_ROOT/data/static/all_samples_Lact_0_5cm_cosserat_cpp_100000_uniform_voxel_1mm_first.csv" \
  --split-indices "$MODEL_DIR/split_indices.npz" \
  --latent-depth 2 \
  --device cuda \
  --output "$PROJECT_ROOT/reports/voxel1mm_sim_selected_state_estimation.json"
