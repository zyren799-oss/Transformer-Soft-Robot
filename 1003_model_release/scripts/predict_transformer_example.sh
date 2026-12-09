#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

exec "$PYTHON_BIN" "$PROJECT_ROOT/python/predict_static_shape_transformer.py" \
  --pull-mm 20 \
  --angles-deg 0 10 -5 0 20 0 0 -10 5 0 \
  "$@"
