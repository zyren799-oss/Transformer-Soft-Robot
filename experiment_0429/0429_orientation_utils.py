#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
0429 capture helpers: end-effector orientation from capture_meta + small-arm calibration R.

Orientation definition (matches interactive_3d_visualization_0429.m):
  ee = -rotation_matrix_new_frame[:, 0], then flip Y, normalize.

Small-arm point transform (from reconstruction_log_transformed_cm.txt):
  p_rot = s * (R @ p_mm),  p_rel = p_rot - p_rot_first
  s = 0.1,  R = [[0,0,-1],[1,0,0],[0,1,0]]

For a direction vector in the same frame as transformed relative points, map back to the
reconstruction/mm frame before calibration with:  v_mm = R.T @ v_vis
Then use v_mm as the target orientation for the physics / Transformer model frame.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Same ladder as real_data_0429_vs_transformer.py
LACT_MM_SEQUENCE = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
SKIP_FIRST_CAPTURE_FOR_LACT = True

# Fixed small-arm calibration used in all 0429 reconstruction_log_transformed_cm.txt files.
SMALL_ARM_R = np.array(
    [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
SMALL_ARM_S = 0.1


def normalize_vector(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < eps:
        raise ValueError("Cannot normalize near-zero vector.")
    return v / n


def parse_folder_angles_deg(folder_name: str, *, negate: bool = False) -> np.ndarray:
    """Disk2..Disk11 angles (length 10). Set negate=True to flip rotation sign (CW <-> CCW)."""
    angles = np.zeros(10, dtype=np.float64)
    base = folder_name.replace("_0429", "").strip()
    if base.lower() == "parallel":
        return angles

    parts = base.split("_")
    i = 0
    while i < len(parts):
        tok = parts[i]
        if not tok.isdigit():
            i += 1
            continue
        if i + 1 >= len(parts):
            break
        try:
            ang = float(parts[i + 1])
        except ValueError:
            i += 1
            continue

        spec = tok
        if len(spec) >= 2 and all(ch.isdigit() for ch in spec) and int(spec) > 11:
            for ch in spec:
                d = int(ch)
                if 2 <= d <= 11:
                    angles[d - 2] = ang
        elif spec.isdigit():
            d = int(spec)
            if 2 <= d <= 11:
                angles[d - 2] = ang
        i += 2
    if negate:
        angles = -angles
    return angles


def read_rotation_matrix_new_frame(meta_path: Path) -> np.ndarray:
    txt = meta_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(
        r"rotation_matrix_new_frame:\s*\n\s*\[([^\]]+)\]\s*\n\s*\[([^\]]+)\]\s*\n\s*\[([^\]]+)\]",
        txt,
        flags=re.MULTILINE,
    )
    if not m:
        raise ValueError(f"rotation_matrix_new_frame not found in {meta_path}")
    rows = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(i + 1))
        if len(nums) < 3:
            raise ValueError(f"Bad rotation matrix row in {meta_path}")
        rows[i, :] = [float(nums[0]), float(nums[1]), float(nums[2])]
    return rows


def ee_orientation_from_capture_meta(meta_path: Path, *, flip_y: bool = True) -> np.ndarray:
    """
    End-effector direction from capture_meta:
      reverse of rotation_matrix_new_frame first column (X axis), unit vector.

    When flip_y=True, matches interactive_3d_visualization_0429.m (display frame).
    """
    rot = read_rotation_matrix_new_frame(meta_path)
    vec = -rot[:, 0].copy()
    if flip_y:
        vec[1] = -vec[1]
    return normalize_vector(vec)


def target_orientation_for_estimator(
    meta_path: Path,
    *,
    flip_y: bool = True,
    apply_small_arm_rotation: bool = False,
    r_cal: np.ndarray | None = None,
) -> np.ndarray:
    """
    Target orientation fed to the Transformer-based Lact search.

    interactive_3d_visualization_0429.m draws transformed points and the EE arrow
    in the same frame WITHOUT applying R_cal to the orientation vector. Empirically,
    using the visualization-frame vector ( -X with optional Y flip ) matches the
    Transformer tip-chord proxy best. Set apply_small_arm_rotation=True to experiment
    with v_model = R_cal.T @ v_vis.
    """
    ori_vis = ee_orientation_from_capture_meta(meta_path, flip_y=flip_y)
    if apply_small_arm_rotation:
        return orientation_vis_to_model_frame(ori_vis, r_cal)
    return ori_vis


def parse_small_arm_transform_from_log(transformed_log_path: Path) -> tuple[np.ndarray, float]:
    txt = transformed_log_path.read_text(encoding="utf-8", errors="replace")
    m_s = re.search(r"^\s*s\s*=\s*([-\d.]+)\s*$", txt, flags=re.MULTILINE)
    m_r = re.search(r"^\s*R\s*=\s*(\[\[.*\]\])\s*$", txt, flags=re.MULTILINE)
    s = float(m_s.group(1)) if m_s else SMALL_ARM_S
    if m_r:
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m_r.group(1))
        if len(nums) == 9:
            r = np.array([float(x) for x in nums], dtype=np.float64).reshape(3, 3)
            return r, s
    return SMALL_ARM_R.copy(), s


def orientation_vis_to_model_frame(ori_vis: np.ndarray, r_cal: np.ndarray | None = None) -> np.ndarray:
    """
    Map orientation from 0429 visualization / transformed frame to model frame.

    Points satisfy p_vis = s * R @ p_mm (up to translation). Directions: v_vis = R @ v_mm,
    hence v_mm = R.T @ v_vis.
    """
    r_use = SMALL_ARM_R if r_cal is None else np.asarray(r_cal, dtype=np.float64)
    return normalize_vector(r_use.T @ np.asarray(ori_vis, dtype=np.float64))


def orientation_model_to_vis_frame(ori_model: np.ndarray, r_cal: np.ndarray | None = None) -> np.ndarray:
    r_use = SMALL_ARM_R if r_cal is None else np.asarray(r_cal, dtype=np.float64)
    return normalize_vector(r_use @ np.asarray(ori_model, dtype=np.float64))


def find_transformed_log(capture_dir: Path) -> Path:
    cands = sorted(capture_dir.rglob("reconstruction_log_transformed_cm.txt"))
    if not cands:
        raise FileNotFoundError(f"No reconstruction_log_transformed_cm.txt under {capture_dir}")
    return cands[0]


def parse_measured_disks_cm(transformed_log_path: Path) -> np.ndarray:
    """Parse Point 01..10 from transformed log -> Rot_Disk1..10, shape [10, 3] cm."""
    txt = transformed_log_path.read_text(encoding="utf-8", errors="replace")
    pts: list[list[float]] = []
    pat = re.compile(
        r"Point\s+(\d+):\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]"
    )
    for line in txt.splitlines():
        m = pat.search(line)
        if not m:
            continue
        idx = int(m.group(1))
        if 1 <= idx <= 10:
            while len(pts) <= idx - 1:
                pts.append([0.0, 0.0, 0.0])
            pts[idx - 1] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
    if len(pts) < 10:
        raise ValueError(f"Expected Point 01..10 in {transformed_log_path}, got {len(pts)}")
    return np.asarray(pts[:10], dtype=np.float64)


def kabsch_rigid_align(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align point set p to q (both Nx3). Returns aligned_p, R (3x3), t (3,)."""
    p_mean = p.mean(axis=0)
    q_mean = q.mean(axis=0)
    pc = p - p_mean
    qc = q - q_mean
    h = pc.T @ qc
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = q_mean - r @ p_mean
    aligned = (r @ p.T).T + t
    return aligned, r, t


def disk_position_metrics(pred: np.ndarray, measured: np.ndarray) -> dict[str, Any]:
    diff = pred - measured
    disk_err = np.linalg.norm(diff, axis=1)
    return {
        "disk_err_cm": disk_err.astype(float).tolist(),
        "shape_rmse_cm": float(np.sqrt(np.mean(diff**2))),
        "shape_mae_cm": float(np.mean(np.abs(diff))),
        "end_err_cm": float(disk_err[-1]),
        "axis_error_cm": diff.astype(float).tolist(),
    }


def evaluate_prediction_vs_measured(
    pred: np.ndarray,
    measured: np.ndarray,
    *,
    align: bool = False,
) -> dict[str, Any]:
    pred_use = pred.copy()
    if align:
        pred_use, _, _ = kabsch_rigid_align(pred_use, measured)
    m = disk_position_metrics(pred_use, measured)
    return {
        "aligned": align,
        "predicted_disks_cm": pred.tolist(),
        "compared_disks_cm": pred_use.tolist(),
        **m,
    }


def list_dataset_captures(dataset_dir: Path) -> list[Path]:
    cap_root = dataset_dir / "manual_captures"
    if not cap_root.is_dir():
        raise FileNotFoundError(f"Missing manual_captures under {dataset_dir}")
    return sorted(cap_root.glob("capture_*"))


def lact_mm_for_capture_index(capture_index: int) -> float | None:
    """
    Map sorted capture index to nominal Lact (mm).
    Index 0 -> zero pull (None if SKIP_FIRST_CAPTURE_FOR_LACT).
    Next six -> 5, 10, 15, 20, 25, 30 mm.
    """
    if SKIP_FIRST_CAPTURE_FOR_LACT and capture_index == 0:
        return 0.0 if not SKIP_FIRST_CAPTURE_FOR_LACT else None
    li = (capture_index - 1) if SKIP_FIRST_CAPTURE_FOR_LACT else capture_index
    if li < 0 or li >= len(LACT_MM_SEQUENCE):
        return None
    return float(LACT_MM_SEQUENCE[li])


def load_capture_record(
    capture_dir: Path,
    dataset_name: str,
    capture_index: int,
    *,
    negate_angles: bool = False,
) -> dict[str, Any]:
    meta_path = capture_dir / "capture_meta.txt"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}")

    transformed_log = find_transformed_log(capture_dir)
    r_cal, s_cal = parse_small_arm_transform_from_log(transformed_log)

    ori_vis = ee_orientation_from_capture_meta(meta_path)
    ori_estimator = target_orientation_for_estimator(meta_path, flip_y=True, apply_small_arm_rotation=False, r_cal=r_cal)

    lact_mm = lact_mm_for_capture_index(capture_index)
    return {
        "dataset": dataset_name,
        "capture": capture_dir.name,
        "capture_index": capture_index,
        "nominal_lact_mm": lact_mm,
        "angles_deg_disk2_11": parse_folder_angles_deg(dataset_name, negate=negate_angles).tolist(),
        "angles_negated": bool(negate_angles),
        "orientation_vis_unit": ori_vis.tolist(),
        "orientation_estimator_unit": ori_estimator.tolist(),
        "orientation_model_unit": ori_estimator.tolist(),  # backward-compatible alias
        "small_arm_R": r_cal.tolist(),
        "small_arm_s": s_cal,
        "meta_path": str(meta_path),
        "transformed_log_path": str(transformed_log),
    }
