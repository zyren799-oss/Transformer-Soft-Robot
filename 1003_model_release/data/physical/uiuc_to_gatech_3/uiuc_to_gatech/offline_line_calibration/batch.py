"""Directed endpoint orientation, conservative angular clustering and batch mapping."""
import re
import numpy as np
import cv2
from geometry import camera_model, GeometryError


def matlab_mapping(root, groups):
    text = (root / 'expData_newfolder.m').read_text(encoding='utf-8')
    blocks = re.split(r'(?=expData\(\d+\)\.Lact\s*=)', text)[1:]
    available = {g['id'] for g in groups}
    entries = []
    for block in blocks:
        match = re.match(r'expData\((\d+)\)\.Lact\s*=\s*([\d.]+)', block)
        source = re.search(r'(_(?:123|567|91011)_90/manual_captures/[^/\s]+)', block)
        if not source:
            continue
        group = source[1]
        if group not in available:
            raise ValueError(f'MATLAB 条目对应图片缺失：{group}')
        entries.append(dict(group=group, matlab_index=int(match[1]), lact_m=float(match[2]), session=None))
    if len(entries) != 15 or [e['matlab_index'] for e in entries] != list(range(1, 16)):
        raise ValueError('无法唯一核对 MATLAB 的 15 组条目。')
    return entries


def orient_result(result, annotations):
    """Sign the reconstructed axis using both views' base-to-tip click order."""
    d, p = np.array(result['direction']), np.array(result['point_mm'])
    signs = []
    spans = []
    for a in annotations:
        if len(a['points']) != 2:
            raise GeometryError('末端朝向标定要求每幅图恰好点 2 个点：主体侧 → 末梢侧。')
        K, dist, R, t = camera_model(a['camera_id'])
        uv = cv2.undistortPoints(np.asarray(a['points'], float)[:, None], K, dist).reshape(-1, 2)
        pc, dc = R @ p + t, R @ d
        # Derivative of perspective projection along +d; denominator is z² > 0.
        tangent = dc[:2] * pc[2] - pc[:2] * dc[2]
        product = float(tangent @ (uv[1] - uv[0]))
        if abs(product) < 1e-12:
            raise GeometryError('无法确定末端朝向，请检查两点是否不同。')
        signs.append(1 if product > 0 else -1)
        spans.append(float(np.linalg.norm(np.asarray(a["points"])[1] - np.asarray(a["points"])[0])))
    consistent = signs[0] == signs[1]
    chosen = int(np.argmax(spans))
    result['orientation_consistent'] = consistent
    result['orientation_view_signs'] = {str(a['camera_id']): sign for a, sign in zip(annotations, signs)}
    result['orientation_sign_camera'] = annotations[chosen]['camera_id']
    if not consistent:
        result.setdefault('warnings', []).append(
            '两视图的重建方向符号不一致，可能与短线段、点击噪声或标定误差有关，不代表点选顺序一定错误。'
            '本次允许保存并计入次数；预览暂按点距较长的视图定向。方向符号不确定，本次不参与最终有向平均。')
    d *= signs[chosen]
    result['direction'] = d.tolist()
    result['directed'] = True
    result['click_order'] = 'proximal_to_distal'
    # Historical raw coordinates are Camera 1; MATLAB maps [-Z, X, Y].
    import calibration_information as c
    camera2_to_raw = np.linalg.inv(c.R12.T)
    raw_to_manipulator = np.array([[0., 0., -1.], [1., 0., 0.], [0., 1., 0.]])
    transform = raw_to_manipulator @ camera2_to_raw
    robot_d = transform @ d
    result['direction_manipulator'] = (robot_d / np.linalg.norm(robot_d)).tolist()
    result['camera2_to_manipulator_direction_matrix'] = transform.tolist()
    return result


def directed_statistics(results):
    directions = np.array([r['direction'] for r in results], dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    vector = directions.mean(axis=0)
    defined = np.linalg.norm(vector) > 1e-8
    mean = vector / np.linalg.norm(vector) if defined else directions[0]
    angles = np.degrees(np.arccos(np.clip(directions @ mean, -1, 1)))
    pairs = np.degrees(np.arccos(np.clip(directions @ directions.T, -1, 1)))
    np.fill_diagonal(pairs, 0)
    n = len(results)
    return dict(count=n, mean_direction=mean.tolist() if defined else None,
        mean_direction_defined=bool(defined), angles_to_mean_deg=angles.tolist() if defined else None,
        angle_mean_deg=float(angles.mean()) if defined else None,
        angle_std_deg=float(angles.std(ddof=1)) if defined and n > 1 else None,
        angle_sample_variance_deg2=float(angles.var(ddof=1)) if defined and n > 1 else None,
        angle_rms_deg=float(np.sqrt(np.mean(angles**2))) if defined else None,
        angle_max_deg=float(angles.max()) if defined else None,
        pairwise_angles_deg=pairs.tolist(), pairwise_max_deg=float(pairs.max()),
        pairwise_mean_deg=float(pairs[np.triu_indices(n, 1)].mean()) if n > 1 else None,
        direction_sample_covariance=np.cov(directions.T, ddof=1).tolist() if n > 1 else None)


def cluster_directions(results, threshold_deg=8.0, target_count=6):
    """Complete linkage on directed angular distance; require a strict majority."""
    if not np.isfinite(threshold_deg) or not 0 < threshold_deg < 90:
        raise ValueError('聚类阈值必须大于 0° 且小于 90°。')
    raw = directed_statistics(results)
    distances = np.array(raw['pairwise_angles_deg'])
    ambiguous = [i for i, r in enumerate(results) if r.get('orientation_consistent') is False]
    clusters = [[i] for i in range(len(results)) if i not in ambiguous]
    while len(clusters) > 1:
        candidates = [(float(distances[np.ix_(a, b)].max()), i, j)
                      for i, a in enumerate(clusters) for j, b in enumerate(clusters) if j > i]
        distance, i, j = min(candidates)
        if distance > threshold_deg:
            break
        clusters[i] = sorted(clusters[i] + clusters[j])
        clusters.pop(j)
    clusters.sort(key=lambda group: (-len(group), group))
    ready = len(results) >= target_count and bool(clusters) and len(clusters[0]) > len(results) / 2
    kept = clusters[0] if ready else []
    excluded = [i for i in range(len(results)) if i not in kept] if ready else []
    filtered = directed_statistics([results[i] for i in kept]) if ready else None
    robot_mean = None
    if ready and 'camera2_to_manipulator_direction_matrix' in results[0]:
        robot = np.array(results[0]['camera2_to_manipulator_direction_matrix']) @ filtered['mean_direction']
        robot_mean = (robot / np.linalg.norm(robot)).tolist()
    return dict(method='complete_linkage_directed_angle', threshold_deg=float(threshold_deg),
                status='accepted' if ready else ('collecting' if len(results) < target_count else 'needs_review'),
                clusters=[[i + 1 for i in group] for group in clusters],
                ambiguous_trials=[i + 1 for i in ambiguous],
                kept_trials=[i + 1 for i in kept], excluded_trials=[i + 1 for i in excluded],
                raw_statistics=raw, filtered_statistics=filtered,
                mean_direction_manipulator=robot_mean,
                note=f'簇内任意两方向夹角不超过阈值；必须超过半数形成主簇。目标 {target_count} 次。符号不确定的轮次不参与聚类和最终有向平均。排除仅用于平均，原始数据保留。')
