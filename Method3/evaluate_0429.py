"""Evaluate Method3 using the previous measured 0429 pose."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "Method2/evaluate_0429.py"
    import sys
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script))["main"](with_history=True)
