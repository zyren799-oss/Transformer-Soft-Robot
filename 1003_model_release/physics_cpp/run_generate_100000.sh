#!/usr/bin/env bash
set -euo pipefail

# The production 100k entry point now uses the compiled C++/OpenMP generator.
# Keep this filename as a compatibility alias for previously shared commands.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${WORKERS:-}" && -z "${THREADS:-}" ]]; then
  export THREADS="$WORKERS"
fi
exec bash "$PROJECT_ROOT/run_generate_100000_cpp.sh"
