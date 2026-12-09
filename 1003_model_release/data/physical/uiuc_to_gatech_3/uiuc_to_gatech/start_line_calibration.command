#!/bin/zsh
cd "$(dirname "$0")" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv || exit 1
fi
if ! .venv/bin/python -c 'import numpy, cv2, plotly' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r offline_line_calibration/requirements.txt || exit 1
fi
.venv/bin/python offline_line_calibration/app.py "$@"
