#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="${OUT_DIR:-$PROJECT_ROOT/models/static_shape_transformer_retrained}"

exec "$PYTHON_BIN" "$PROJECT_ROOT/python/train_static_shape_transformer.py" \
  --csv "$PROJECT_ROOT/data/static/all_samples_Lact_0_5cm_cosserat_cpp_100000.csv" \
  --out-dir "$OUT_DIR" \
  "$@"
