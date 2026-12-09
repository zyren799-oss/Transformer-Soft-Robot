"""Portable offline HTML report and numeric exports."""
import csv
import html
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from geometry import camera_model, statistics
from batch import directed_statistics, cluster_directions


def figure(results, reference=None, cluster=None):
    directed = all(r.get('directed') for r in results)
    fig = make_subplots(rows=2, cols=2,
        specs=[[{'type': 'scene'}, {'type': 'scene'}], [{'type': 'xy'}, {'type': 'heatmap'}]],
        subplot_titles=('三维位置 · Camera 2 坐标系 (mm)', '方向比较 · 平移至同一原点',
                        '每次方向与原始平均方向夹角 (°)', '两两夹角 (°)'))
    colors = ['#2563eb', '#dc2626', '#059669', '#9333ea', '#d97706', '#0891b2', '#db2777', '#4f46e5', '#65a30d', '#475569']
    stats = (directed_statistics(results) if directed else statistics(results, reference)) if len(results) >= 2 else None
    mean = np.array(stats['mean_direction']) if stats and stats['mean_direction'] is not None else np.array(results[0]['direction'])
    for index, result in enumerate(results):
        endpoints = np.asarray(result['endpoints_mm'])
        excluded = cluster and index + 1 in cluster['excluded_trials']
        color = '#b8bec8' if excluded else colors[index % len(colors)]
        label = f'第 {index + 1} 次' + (' · 已排除' if excluded else '')
        fig.add_trace(go.Scatter3d(x=endpoints[:, 0], y=endpoints[:, 1], z=endpoints[:, 2],
                                  mode='lines+markers', line=dict(color=color, width=5), marker=dict(size=3), name=label), row=1, col=1)
        direction = np.array(result['direction'])
        if not directed and direction @ mean < 0:
            direction = -direction
        fig.add_trace(go.Scatter3d(x=[0, direction[0]], y=[0, direction[1]], z=[0, direction[2]],
                                  mode='lines', line=dict(color=color, width=5), name=label, showlegend=False), row=1, col=2)
    for camera_id in (2, 3):
        _, _, R, t = camera_model(camera_id)
        origin = -np.linalg.solve(R, t)
        fig.add_trace(go.Scatter3d(x=[origin[0]], y=[origin[1]], z=[origin[2]], mode='markers+text',
                                  text=[f'Camera {camera_id}'], marker=dict(size=5), showlegend=False), row=1, col=1)
    if stats and stats['mean_direction_defined']:
        fig.add_trace(go.Scatter3d(x=[0, mean[0]], y=[0, mean[1]], z=[0, mean[2]], mode='lines',
                                  line=dict(color='black', width=7, dash='dash'), name='平均方向'), row=1, col=2)
        fig.add_trace(go.Bar(x=list(range(1, len(results) + 1)), y=stats['angles_to_mean_deg'],
                            marker_color=colors[:len(results)], showlegend=False), row=2, col=1)
        if reference is not None and not directed:
            fig.add_trace(go.Scatter(x=list(range(1, len(results) + 1)), y=stats['angles_to_reference_deg'],
                                    name='与参考方向夹角', mode='lines+markers'), row=2, col=1)
        fig.add_trace(go.Heatmap(z=stats['pairwise_angles_deg'], x=list(range(1, len(results) + 1)),
                                y=list(range(1, len(results) + 1)), colorscale='Blues', showscale=False,
                                hovertemplate='第 %{x} / %{y} 次：%{z:.5f}°<extra></extra>'), row=2, col=2)
    if cluster and cluster['filtered_statistics']:
        robust = cluster['filtered_statistics']['mean_direction']
        fig.add_trace(go.Scatter3d(x=[0, robust[0]], y=[0, robust[1]], z=[0, robust[2]],
            mode='lines+markers', line=dict(color='#16a34a', width=9), marker=dict(size=4),
            name='聚类后平均朝向'), row=1, col=2)
    fig.update_layout(height=850, margin=dict(l=30, r=20, t=50, b=30), template='plotly_white',
                      scene=dict(aspectmode='data', xaxis_title='X (mm)', yaxis_title='Y (mm)', zaxis_title='Z (mm)'),
                      scene2=dict(aspectmode='data', xaxis_title='dx', yaxis_title='dy', zaxis_title='dz'),
                      legend=dict(orientation='h'), uirevision='keep-camera')
    fig.update_xaxes(dtick=1)
    return fig


def write_report(session, directory):
    directory = Path(directory)
    results = [trial['result'] for trial in session['trials']]
    directed = session.get('directed', False)
    stats = directed_statistics(results) if directed else statistics(results, session.get('reference'))
    cluster = cluster_directions(results, session['cluster_threshold_deg'], session['target_count']) if directed else None
    if cluster:
        (directory / 'cluster.json').write_text(json.dumps(cluster, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    (directory / 'statistics.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    with (directory / 'trials.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['trial', 'px_mm', 'py_mm', 'pz_mm', 'dx', 'dy', 'dz', 'angle_to_mean_deg',
                         'plane_angle_deg', 'view0_fit_rms_px', 'view1_fit_rms_px', 'view0_span_px', 'view1_span_px'])
        for i, result in enumerate(results):
            writer.writerow([i + 1, *result['point_mm'], *result['direction'], stats['angles_to_mean_deg'][i] if stats['angles_to_mean_deg'] is not None else None,
                             result['plane_angle_deg'], *result['fit_rms_px'],
                             *result.get('point_span_px', [None, None])])
    with (directory / 'pairwise_angles_deg.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['trial', *range(1, len(results) + 1)])
        for i, row in enumerate(stats['pairwise_angles_deg']):
            writer.writerow([i + 1, *row])
    labels = [('平均夹角', 'angle_mean_deg', '°'), ('样本标准差', 'angle_std_deg', '°'),
              ('样本方差', 'angle_sample_variance_deg2', 'deg²'), ('RMS 角偏差', 'angle_rms_deg', '°'),
              ('最大角偏差', 'angle_max_deg', '°'), ('最大两两夹角', 'pairwise_max_deg', '°')]
    cards = ''.join(f'<div><b>{label}</b><p>{stats[key]:.6f} {unit}</p></div>' for label, key, unit in labels if stats[key] is not None)
    plot = figure(results, session.get('reference'), cluster).to_html(full_html=False, include_plotlyjs=True)
    cluster_html = ''
    convention = '无向夹角 acos(|d₁·d₂|)，范围 0–90°。平均方向取方向散布矩阵主特征向量。'
    if cluster:
        convention = '有向夹角 acos(d₁·d₂)，范围 0–180°，保持主体侧到末梢侧的方向。平均方向为单位向量算术均值再归一化。'
        filtered = cluster['filtered_statistics']
        cluster_html = f"<h2>末端朝向聚类</h2><p>阈值：{cluster['threshold_deg']}°；状态：{cluster['status']}<br>各簇：{cluster['clusters']}<br>方向符号不确定（不参与最终平均）：{cluster['ambiguous_trials']}<br>保留轮次：{cluster['kept_trials']}；排除轮次：{cluster['excluded_trials']}</p>"
        if filtered:
            cluster_html += f"<p>筛选后 Camera 2 平均方向：{filtered['mean_direction']}<br>机械臂坐标平均方向：{cluster['mean_direction_manipulator']}<br>筛选后角度样本方差：{filtered['angle_sample_variance_deg2']:.6f} deg²；RMS：{filtered['angle_rms_deg']:.6f}°</p>"
        else:
            cluster_html += '<p>没有超过半数的主簇，需复核；未生成最终平均朝向。</p>'
        cluster_html += '<p>所有原始测量均保留。灰色线表示未用于最终平均的轮次，绿色线表示聚类后平均。下列统计卡片为筛选前数据；完整筛选后统计见 cluster.json。MATLAB 原文件尚未写入。</p>' 
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>双目直线重复标定报告</title>
    <style>body{{font-family:system-ui;margin:32px;background:#f7f9fc;color:#17243b}}.cards{{display:flex;gap:16px;flex-wrap:wrap}}.cards div{{background:white;padding:16px;border-radius:12px}}p{{line-height:1.7}}</style>
    <h1>双目直线 · 重复标定</h1><p>数据：{html.escape(session['group'])}<br>完成次数：{len(results)} / {session['target_count']}</p>
    {cluster_html}<div class="cards">{cards}</div><p>平均单位方向：{html.escape(str(stats['mean_direction']))}</p>
    <p>采用{convention}
    角度标准差和方差使用 n−1 分母；RMS 表示相对平均方向的角扩散。方向协方差见 statistics.json。
    未提供真实参考方向时，这些指标反映重复性，不代表绝对测量准确度。两个点总能拟合一条直线，因此两点拟合残差不能反映点击准确度。</p>
    <p>三维直线为 X = p + t·d；p 是距 Camera 2 原点最近的直线上点。图中有限线段范围来自点击点投影，端点不表示跨视图匹配的物理端点。
    使用 Camera 2 的 OpenCV 坐标：X 向右、Y 向下、Z 向前，单位 mm。可拖动旋转、滚轮缩放，图表工具栏支持下载图片。本报告完全离线。</p>{plot}</html>'''
    (directory / 'report.html').write_text(page, encoding='utf-8')
    return stats
