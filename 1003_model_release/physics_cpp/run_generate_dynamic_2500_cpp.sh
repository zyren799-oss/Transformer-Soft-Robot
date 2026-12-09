#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_SCRIPT="$PROJECT_ROOT/build_cpp.sh"
BINARY="$PROJECT_ROOT/cpp/build/cosserat_dynamics_dataset_cpp"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/generated/dynamic_2500x160}"
THREADS="${THREADS:-24}"

bash "$BUILD_SCRIPT"
mkdir -p "$OUTPUT_DIR"
cd "$PROJECT_ROOT"

exec 9>"$OUTPUT_DIR/.generation.lock"
if ! flock -n 9; then
  echo "Another C++ dynamic dataset generator is already using $OUTPUT_DIR" >&2
  exit 1
fi

"$BINARY" \
  --config "$PROJECT_ROOT/default_parameters.json" \
  --trajectories 2500 \
  --steps-per-trajectory 160 \
  --lact-min-m 0.0 \
  --lact-max-m 0.05 \
  --angle-min-deg -180 \
  --angle-max-deg 180 \
  --delta-lact-max-m 0.0004 \
  --delta-angle-max-deg 1.5 \
  --zero-start-ratio 0.45 \
  --near-zero-start-ratio 0.35 \
  --near-zero-lact-max-m 0.004 \
  --near-zero-angle-max-deg 12 \
  --increment-persistence 0.75 \
  --tendon-azimuth-deg 0 \
  --seed 42 \
  --threads "$THREADS" \
  --output "$OUTPUT_DIR/dynamic_transitions_cosserat_cpp_2500x160.csv"
