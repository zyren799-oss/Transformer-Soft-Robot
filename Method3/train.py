"""Train Method3: commands and previous shape to target shape."""

from pathlib import Path
import runpy


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "Method2/train.py"
    import sys
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script))["main"](with_history=True)
