#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE_DIR="$PROJECT_ROOT/cpp"
BUILD_DIR="$PROJECT_ROOT/build"

cmake -S "$SOURCE_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --parallel "$(nproc)"

echo "Built: $BUILD_DIR/cosserat_dataset_cpp"
echo "Built: $BUILD_DIR/cosserat_dynamics_dataset_cpp"
