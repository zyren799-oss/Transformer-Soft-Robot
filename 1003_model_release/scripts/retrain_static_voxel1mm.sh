#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FILTERED_CSV="$PROJECT_ROOT/data/static/all_samples_Lact_0_5cm_cosserat_cpp_100000_uniform_voxel_1mm_first.csv"
MODEL_DIR="$PROJECT_ROOT/models/static_shape_transformer_large_voxel1mm"

"$PYTHON_BIN" "$PROJECT_ROOT/python/filter_static_dataset_voxels.py" \
  --input "$PROJECT_ROOT/data/static/all_samples_Lact_0_5cm_cosserat_cpp_100000.csv" \
  --output "$FILTERED_CSV" \
  --voxel-mm 1 \
  --keep first

"$PYTHON_BIN" "$PROJECT_ROOT/python/train_static_shape_transformer.py" \
  --csv "$FILTERED_CSV" \
  --out-dir "$MODEL_DIR" \
  --d-model 320 \
  --nhead 8 \
  --num-layers 6 \
  --ff-dim 960 \
  --num-workers 0 \
  --device cuda
