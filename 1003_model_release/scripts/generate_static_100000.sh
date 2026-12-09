#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY="$PROJECT_ROOT/build/cosserat_dataset_cpp"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/data/generated_static_100000}"
THREADS="${THREADS:-24}"

bash "$PROJECT_ROOT/scripts/build_cpp.sh"
mkdir -p "$OUTPUT_DIR"

exec 9>"$OUTPUT_DIR/.generation.lock"
if ! flock -n 9; then
  echo "Another static generator is using $OUTPUT_DIR" >&2
  exit 1
fi

"$BINARY" \
  --config "$PROJECT_ROOT/config/default_parameters.json" \
  --samples 100000 \
  --lact-min-m 0.0 \
  --lact-max-m 0.05 \
  --angle-min-deg -180 \
  --angle-max-deg 180 \
  --tendon-azimuth-deg 0 \
  --seed 20260314 \
  --threads "$THREADS" \
  --output "$OUTPUT_DIR/all_samples_Lact_0_5cm_cosserat_cpp_100000.csv"
