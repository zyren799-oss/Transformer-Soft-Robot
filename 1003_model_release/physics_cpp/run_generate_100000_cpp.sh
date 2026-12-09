#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_SCRIPT="$PROJECT_ROOT/build_cpp.sh"
BINARY="$PROJECT_ROOT/cpp/build/cosserat_dataset_cpp"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/generated/static_100000}"
THREADS="${THREADS:-24}"

bash "$BUILD_SCRIPT"
mkdir -p "$OUTPUT_DIR"
cd "$PROJECT_ROOT"

# Prevent two collectors from writing the same dataset simultaneously.
exec 9>"$OUTPUT_DIR/.generation.lock"
if ! flock -n 9; then
  echo "Another C++ dataset generator is already using $OUTPUT_DIR" >&2
  exit 1
fi

"$BINARY" \
  --config "$PROJECT_ROOT/default_parameters.json" \
  --samples 100000 \
  --lact-min-m 0.0 \
  --lact-max-m 0.05 \
  --angle-min-deg -180 \
  --angle-max-deg 180 \
  --tendon-azimuth-deg 0 \
  --seed 20260314 \
  --threads "$THREADS" \
  --output "$OUTPUT_DIR/all_samples_Lact_0_5cm_cosserat_cpp_100000.csv"
