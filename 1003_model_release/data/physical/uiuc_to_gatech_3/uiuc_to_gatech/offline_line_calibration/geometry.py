"""Stereo line reconstruction in physical Camera 2 coordinates, units: mm."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calibration_information as calibration


class GeometryError(ValueError):
    pass


def camera_model(camera_id):
    params = calibration.get_camera_params(camera_id)
    if camera_id == 2:
        R, t = np.eye(3), np.zeros(3)
    elif camera_id == 3:
        # Dataset logs use transposed stored rotations (MATLAB row-vector export).
        # Confirmed against logged camera centers and all 220 historical correspondences.
        R, t = calibration.R23.T, calibration.T23
    else:
        raise GeometryError('本数据集仅支持物理 Camera 2 / Camera 3。')
    return params[0], params[1], R, t


def fit_plane(points, camera_id):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not 2 <= len(p) <= 30 or not np.isfinite(p).all():
        raise GeometryError('每个视图需要 2–30 个有限像素坐标。')
    if np.max(np.linalg.norm(p[:, None] - p[None, :], axis=2)) <= 1e-9:
        raise GeometryError('点击点重合，无法定义直线；请至少选择两个不同的位置。')
    K, dist, R, t = camera_model(camera_id)
    q = cv2.undistortPoints(p.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    center = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - center, full_matrices=True)
    normal2 = vt[-1]
    line = np.r_[normal2, -normal2 @ center]
    n = R.T @ line
    scale = np.linalg.norm(n)
    # line.T @ (R @ X + t) = 0
    plane = np.r_[n / scale, float(line @ t) / scale]
    undistorted_pixels = cv2.undistortPoints(p.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    pixel_line = np.linalg.solve(K.T, line)
    residual = (undistorted_pixels @ pixel_line[:2] + pixel_line[2]) / np.linalg.norm(pixel_line[:2])
    return plane, q, float(np.sqrt(np.mean(residual ** 2)))


def reconstruct(annotations):
    if len(annotations) != 2 or {a['camera_id'] for a in annotations} != {2, 3}:
        raise GeometryError('必须同时标注 Camera 2 和 Camera 3。')
    fits = [fit_plane(a['points'], a['camera_id']) for a in annotations]
    normals = np.array([f[0][:3] for f in fits])
    cross = np.cross(*normals)
    sine = np.linalg.norm(cross)
    angle = float(np.degrees(np.arcsin(np.clip(sine, 0, 1))))
    if angle < 1.0:
        raise GeometryError(f'两个反投影平面夹角只有 {angle:.3f}°，无法可靠确定三维直线。请选取更清晰的直线；若直线接近极平面，需要更换视角。')
    direction = cross / sine
    if direction[np.argmax(np.abs(direction))] < 0:
        direction = -direction
    point = np.linalg.lstsq(normals, -np.array([f[0][3] for f in fits]), rcond=None)[0]
    parameters = []
    for annotation, fit in zip(annotations, fits):
        _, _, R, t = camera_model(annotation['camera_id'])
        origin = -np.linalg.solve(R, t)
        for uv in fit[1]:
            ray = np.linalg.solve(R, np.r_[uv, 1.0])
            ray /= np.linalg.norm(ray)
            matrix = np.column_stack((direction, -ray))
            if np.linalg.cond(matrix) > 1e6:
                raise GeometryError('所选点的视线与三维直线近乎平行，请重新选择。')
            parameter, depth = np.linalg.lstsq(matrix, origin - point, rcond=None)[0]
            if depth <= 0:
                raise GeometryError('重建点位于相机后方，请检查两幅图是否选择了同一条直线。')
            parameters.append(float(parameter))
    endpoints = point + np.array([min(parameters), max(parameters)])[:, None] * direction
    for camera_id in (2, 3):
        _, _, R, t = camera_model(camera_id)
        if np.any((endpoints @ R.T + t)[:, 2] <= 0):
            raise GeometryError('显示线段跨越相机后方，请检查标注。')
    warnings = []
    spans = []
    for annotation in annotations:
        pixels = np.asarray(annotation['points'], dtype=float)
        span = float(np.max(np.linalg.norm(pixels[:, None] - pixels[None, :], axis=2)))
        spans.append(span)
        if span < 20:
            warnings.append(f"Camera {annotation['camera_id']} 点选跨度为 {span:.3f} px（小于 20 px）。已允许重建并纳入统计，可用于短间距误差实验。")
    if angle < 5:
        warnings.append('反投影平面夹角小于 5°，方向估计对点击误差比较敏感。')
    residuals = [f[2] for f in fits]
    if max(residuals) > 2:
        warnings.append('去畸变后直线拟合残差超过 2 px，请确认点击的是直线。')
    return dict(point_mm=point.tolist(), direction=direction.tolist(), endpoints_mm=endpoints.tolist(),
                plane_angle_deg=angle, fit_rms_px=residuals, point_span_px=spans, warnings=warnings)


def statistics(results, reference=None):
    directions = np.array([r['direction'] for r in results], dtype=float)
    if len(directions) < 2:
        raise GeometryError('至少需要两次标定才能计算样本方差。')
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    eigenvalues, eigenvectors = np.linalg.eigh(directions.T @ directions / len(directions))
    mean = eigenvectors[:, -1]
    if mean[np.argmax(np.abs(mean))] < 0:
        mean = -mean
    aligned = directions * np.where(directions @ mean < 0, -1, 1)[:, None]
    angles = np.degrees(np.arccos(np.clip(np.abs(directions @ mean), 0, 1)))
    pairwise = np.degrees(np.arccos(np.clip(np.abs(directions @ directions.T), 0, 1)))
    np.fill_diagonal(pairwise, 0)
    pairs = pairwise[np.triu_indices(len(directions), 1)]
    out = dict(count=len(directions), mean_direction=mean.tolist(), angles_to_mean_deg=angles.tolist(),
               angle_mean_deg=float(angles.mean()), angle_std_deg=float(angles.std(ddof=1)),
               angle_sample_variance_deg2=float(angles.var(ddof=1)),
               angle_rms_deg=float(np.sqrt(np.mean(angles ** 2))), angle_max_deg=float(angles.max()),
               pairwise_angles_deg=pairwise.tolist(), pairwise_mean_deg=float(pairs.mean()),
               pairwise_max_deg=float(pairs.max()),
               direction_sample_covariance=np.cov(aligned.T, ddof=1).tolist(),
               axial_dispersion=float(1 - eigenvalues[-1]),
               mean_direction_defined=bool(eigenvalues[-1] - eigenvalues[-2] > 1e-6))
    if reference is not None:
        ref = np.asarray(reference, dtype=float)
        if ref.shape != (3,) or not np.isfinite(ref).all() or np.linalg.norm(ref) < 1e-12:
            raise GeometryError('参考方向必须是非零有限三维向量。')
        ref /= np.linalg.norm(ref)
        out['reference_direction'] = ref.tolist()
        out['angles_to_reference_deg'] = np.degrees(np.arccos(np.clip(np.abs(directions @ ref), 0, 1))).tolist()
    return out
