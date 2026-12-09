"""Paths shared by the archived PCS ablation entry points."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
PCS = ROOT / "energy_elastic_pcs"
TRAINER = ROOT / "Method1/internal/train_next_shape.py"
sys.path[:0] = [str(TRAINER.parent), str(PCS)]
