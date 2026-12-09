#!/usr/bin/env python3
"""Local-only browser UI. Run: python offline_line_calibration/app.py."""
import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
from urllib.parse import parse_qs, urlparse
import uuid
import webbrowser

import cv2
import numpy as np
from plotly.offline import get_plotlyjs

from geometry import GeometryError, camera_model, reconstruct, statistics
from report import figure, write_report
from batch import matlab_mapping, orient_result, cluster_directions, directed_statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def discover(root):
    groups = []
    for directory in sorted(root.glob('*/manual_captures/*')):
        images = []
        for slot in range(2):
            matches = sorted(directory.glob(f'cam{slot}_input_camera*.jpg'))
            if len(matches) != 1:
                break
            match = re.fullmatch(r'cam[01]_input_camera(\d+)\.jpg', matches[0].name)
            if match:
                images.append(dict(camera_id=int(match[1]), path=str(matches[0].resolve())))
        if len(images) == 2 and {item['camera_id'] for item in images} == {2, 3}:
            groups.append(dict(id=directory.relative_to(root).as_posix(), images=images))
    return groups


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


class Application:
    def __init__(self, root, output, reference=None):
        self.root, self.output, self.reference = root, output, reference
        self.groups = discover(root)
        self.batch = None
        self.batch_directory = None
        self.session = None
        self.directory = None

    def start(self, group_id):
        group = next((group for group in self.groups if group['id'] == group_id), None)
        if group is None:
            raise ValueError('未找到指定数据组。')
        images = []
        for entry in group['images']:
            image = cv2.imread(entry['path'])
            if image is None or image.shape[:2] != (1080, 1920):
                raise ValueError('图片无法读取或分辨率不是标定所用的 1920×1080，不能直接使用现有内参。')
            images.append({**entry, 'width': image.shape[1], 'height': image.shape[0]})
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
        self.directory = (self.batch_directory or self.output) / (group_id.replace('/', '__') + '__' + stamp)
        self.directory.mkdir(parents=True, exist_ok=False)
        calibration = {}
        for camera_id in (2, 3):
            K, dist, R, t = camera_model(camera_id)
            calibration[str(camera_id)] = dict(K=K.tolist(), distortion=dist.tolist(), R=R.tolist(), T_mm=t.tolist())
        self.session = dict(version=1, group=group_id, created_at=datetime.now().isoformat(),
                            coordinate_frame='Camera 2; OpenCV X-right Y-down Z-forward; mm',
                            target_count=self.batch.get('target_count', 10) if self.batch else 10, rotation_convention='X3 = stored_R23.T @ X2 + T23; matches dataset logs',
                            reference=self.reference, images=images,
                            calibration=calibration, trials=[])
        if self.batch:
            entry = next(e for e in self.batch['entries'] if e['group'] == group_id)
            self.session.update(directed=True, matlab_index=entry['matlab_index'],
                                cluster_threshold_deg=self.batch['threshold_deg'])
        self.save()

    def new_batch(self, threshold=8.0, target_count=6):
        cluster_directions([{'direction': [1., 0., 0.]}], threshold)
        entries = matlab_mapping(self.root, self.groups)
        self.batch_directory = self.output / ('batch15_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
        self.batch_directory.mkdir(parents=True, exist_ok=False)
        self.batch = dict(version=1, created_at=datetime.now().isoformat(), threshold_deg=threshold, target_count=target_count,
                          current_group=entries[0]['group'], entries=entries,
                          matlab_target='expData_newfolder.m', matlab_written=False)
        self.start(entries[0]['group'])
        atomic_json(self.output / 'latest_batch.json', {'path': str(self.batch_directory / 'batch.json')})

    def sync_batch(self):
        if not self.batch:
            return
        if self.session:
            entry = next(e for e in self.batch['entries'] if e['group'] == self.session['group'])
            entry['session'] = str((self.directory / 'session.json').relative_to(self.batch_directory))
            self.batch['current_group'] = self.session['group']
        rows = []
        for entry in self.batch['entries']:
            record = {**entry, 'count': 0, 'status': 'pending', 'cluster': None}
            if entry['session']:
                saved = json.loads((self.batch_directory / entry['session']).read_text())
                results = [t['result'] for t in saved['trials']]
                record['count'] = len(results)
                if results:
                    record['cluster'] = cluster_directions(results, self.batch['threshold_deg'], self.batch.get('target_count', 10))
                    record['status'] = record['cluster']['status']
            rows.append(record)
        self.batch['progress'] = rows
        self.batch['completed_groups'] = sum(row['count'] >= self.batch.get('target_count', 10) for row in rows)
        self.batch['accepted_groups'] = sum(row['status'] == 'accepted' for row in rows)
        self.batch['total_trials'] = sum(row['count'] for row in rows)
        self.batch['ready_for_matlab_review'] = self.batch['accepted_groups'] == 15
        atomic_json(self.batch_directory / 'batch.json', self.batch)
        atomic_json(self.batch_directory / 'batch_summary.json', self.batch)

    def resume_batch(self, path):
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('version') != 1 or len(data['entries']) != 15:
            raise ValueError('批次文件格式无效。')
        expected = matlab_mapping(self.root, self.groups)
        if [(e['group'], e['matlab_index']) for e in expected] != [(e['group'], e['matlab_index']) for e in data['entries']]:
            raise ValueError('MATLAB 条目映射与批次不一致。')
        self.batch, self.batch_directory = data, path.parent
        self.session = None
        self.select_batch_group(data['current_group'])

    def select_batch_group(self, group_id):
        entry = next((e for e in self.batch['entries'] if e['group'] == group_id), None)
        if entry is None:
            raise ValueError('此图片不属于当前 15 组批次。')
        if entry['session']:
            self.resume(self.batch_directory / entry['session'])
        else:
            self.start(group_id)

    def set_threshold(self, threshold):
        if not self.batch:
            raise ValueError('请先创建批次。')
        cluster_directions([{'direction': [1., 0., 0.]}], threshold)
        self.batch['threshold_deg'] = threshold
        for entry in self.batch['entries']:
            if not entry['session']:
                continue
            path = self.batch_directory / entry['session']
            saved = json.loads(path.read_text())
            saved['cluster_threshold_deg'] = threshold
            atomic_json(path, saved)
            if len(saved['trials']) >= saved['target_count']:
                write_report(saved, path.parent)
            if self.session and saved['group'] == self.session['group']:
                self.session = saved
        self.sync_batch()

    def resume(self, path):
        loaded = json.loads(path.read_text(encoding='utf-8'))
        if loaded.get('version') != 1 or loaded.get('target_count') not in (6, 10) or not 0 <= len(loaded['trials']) <= 10:
            raise ValueError('会话格式或标定次数无效。')
        # Rebind image paths so a copied dataset can be resumed on a different computer.
        group = next((g for g in self.groups if g['id'] == loaded['group']), None)
        if group is None:
            raise ValueError('当前数据目录中找不到会话对应的图片组。')
        for camera_id in (2, 3):
            current = camera_model(camera_id)
            stored = loaded['calibration'][str(camera_id)]
            if any(not np.allclose(value, stored[key], rtol=0, atol=1e-12)
                   for value, key in zip(current, ['K', 'distortion', 'R', 'T_mm'])):
                raise ValueError('标定参数已变化，不能混合继续旧会话。')
        for previous, entry in zip(loaded['images'], group['images']):
            if previous['camera_id'] != entry['camera_id']:
                raise ValueError('相机顺序与旧会话不一致。')
            previous['path'] = entry['path']
        self.session, self.directory = loaded, path.parent
        self.reference = loaded.get('reference')
        self.save()
        if len(loaded['trials']) >= loaded['target_count']:
            write_report(self.session, self.directory)

    def save(self):
        atomic_json(self.directory / 'session.json', self.session)
        self.sync_batch()

    def state(self):
        session = self.session
        return dict(groups=[e['group'] for e in self.batch['entries']] if self.batch else [g['id'] for g in self.groups], session=session,
                    batch=self.batch, batch_output=str(self.batch_directory) if self.batch_directory else None,
                    cluster=cluster_directions([t['result'] for t in session['trials']], session['cluster_threshold_deg'], session['target_count'])
                    if session and session.get('directed') and session['trials'] else None,
                    output=str(self.directory) if self.directory else None,
                    statistics=(directed_statistics([t['result'] for t in session['trials']]) if session.get('directed')
                                else statistics([t['result'] for t in session['trials']], session.get('reference')))
                    if session and len(session['trials']) >= 2 else None)

    def compute(self, payload):
        if not self.session:
            raise ValueError('请先选择数据组并开始标定。')
        points = payload.get('points')
        if not isinstance(points, list) or len(points) != 2:
            raise ValueError('请在两个视图中分别点选。')
        annotations = []
        for image, selected in zip(self.session['images'], points):
            p = np.asarray(selected, dtype=float)
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
                raise ValueError('每个视图至少需要两个点。')
            if self.session.get('directed') and len(p) != 2:
                raise ValueError('末端朝向标定每幅图必须恰好点 2 个点：主体侧 → 末梢侧。')
            if np.any(p < 0) or np.any(p >= [image['width'], image['height']]):
                raise ValueError('点击坐标超出图像范围。')
            annotations.append(dict(camera_id=image['camera_id'], points=p.tolist()))
        result = reconstruct(annotations)
        if self.session.get('directed'):
            result = orient_result(result, annotations)
        return annotations, result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    @property
    def app(self):
        return self.server.app

    def respond(self, content, status=200, content_type='application/json; charset=utf-8'):
        if isinstance(content, (dict, list)):
            content = json.dumps(content, ensure_ascii=False, allow_nan=False).encode('utf-8')
        elif isinstance(content, str):
            content = content.encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        with self.server.state_lock:
            self.handle_get()

    def handle_get(self):
        request = urlparse(self.path)
        try:
            if request.path == '/':
                return self.respond((HERE / 'index.html').read_bytes(), content_type='text/html; charset=utf-8')
            if request.path == '/plotly.js':
                return self.respond(get_plotlyjs(), content_type='text/javascript; charset=utf-8')
            if request.path == '/api/state':
                return self.respond(self.app.state())
            if request.path == '/image' and self.app.session:
                slot = int(parse_qs(request.query)['slot'][0])
                if slot not in (0, 1):
                    raise ValueError('无效的相机视图。')
                return self.respond(Path(self.app.session['images'][slot]['path']).read_bytes(), content_type='image/jpeg')
            if request.path == '/api/plot' and self.app.session and self.app.session['trials']:
                trials = self.app.session['trials']
                return self.respond(json.loads(figure([t['result'] for t in trials], self.app.reference,
                    self.app.state()['cluster']).to_json()))
            if request.path == '/report' and self.app.session and len(self.app.session['trials']) >= self.app.session['target_count']:
                report = self.app.directory / 'report.html'
                if not report.exists():
                    write_report(self.app.session, self.app.directory)
                return self.respond(report.read_bytes(), content_type='text/html; charset=utf-8')
            self.respond({'error': 'Not found'}, 404)
        except (ValueError, KeyError, IndexError, OSError) as error:
            self.respond({'error': str(error)}, 400)

    def do_POST(self):
        with self.server.state_lock:
            self.handle_post()

    def handle_post(self):
        # Browser mutations must be same-origin JSON (no CORS / cross-site form submission).
        expected_origin = f'http://127.0.0.1:{self.server.server_port}'
        if self.headers.get('Origin') not in (None, expected_origin) or self.headers.get('Content-Type') != 'application/json':
            return self.respond({'error': '仅允许本地页面的 JSON 请求。'}, 403)
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 100_000:
                raise ValueError('请求大小无效。')
            payload = json.loads(self.rfile.read(size))
            if self.path == '/api/batch/new':
                self.app.new_batch(float(payload.get('threshold_deg', 8)))
            elif self.path == '/api/batch/threshold':
                self.app.set_threshold(float(payload['threshold_deg']))
            elif self.path == '/api/start':
                if self.app.batch:
                    self.app.select_batch_group(payload['group'])
                else:
                    self.app.start(payload['group'])
            elif self.path == '/api/preview':
                _, result = self.app.compute(payload)
                return self.respond(dict(result=result, plot=json.loads(figure([result]).to_json())))
            elif self.path == '/api/commit':
                if self.app.batch and payload.get('group') != self.app.session['group']:
                    raise ValueError('图片组已切换，请刷新界面后继续。')
                if not self.app.session or len(self.app.session['trials']) >= self.app.session['target_count']:
                    raise ValueError('当前会话未开始或已经完成目标次数。')
                if payload.get('trial_index') != len(self.app.session['trials']):
                    raise ValueError('界面进度已变化，请刷新后继续。')
                annotations, result = self.app.compute(payload)
                trial = dict(index=len(self.app.session['trials']) + 1, timestamp=datetime.now().isoformat(),
                             annotations=annotations, result=result)
                self.app.session['trials'].append(trial)
                try:
                    self.app.save()
                except OSError:
                    self.app.session['trials'].pop()
                    raise
                if len(self.app.session['trials']) >= self.app.session['target_count']:
                    write_report(self.app.session, self.app.directory)
            elif self.path == '/api/undo':
                if not self.app.session or not 0 < len(self.app.session['trials']) < self.app.session['target_count']:
                    raise ValueError('只可撤回尚未完成会话的上一轮。')
                trial = self.app.session['trials'].pop()
                try:
                    self.app.save()
                except OSError:
                    self.app.session['trials'].append(trial)
                    raise
            else:
                return self.respond({'error': 'Not found'}, 404)
            self.respond(self.app.state())
        except (ValueError, KeyError, TypeError, OSError, np.linalg.LinAlgError) as error:
            self.respond({'error': str(error)}, 400)


def main():
    parser = argparse.ArgumentParser(description='离线双目直线十次重复标定（物理 Camera 3 / Camera 2）')
    parser.add_argument('--root', type=Path, default=ROOT, help='数据根目录')
    parser.add_argument('--group', help='数据组完整相对路径或唯一匹配的名称片段')
    parser.add_argument('--list', action='store_true', help='列出所有图片组')
    parser.add_argument('--output', type=Path, default=ROOT / 'line_calibration_results')
    parser.add_argument('--new-batch', action='store_true', help='从零开始新的 15 组末端方向批次')
    parser.add_argument('--resume-batch', type=Path, help='恢复 batch.json')
    parser.add_argument('--resume', type=Path, help='继续已保存的 session.json')
    parser.add_argument('--reference', type=float, nargs=3, metavar=('DX', 'DY', 'DZ'), help='Camera 2 坐标系下的真实参考方向（可选）')
    parser.add_argument('--port', type=int, default=8765, help='本地端口，0 表示自动选择')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    app = Application(args.root.resolve(), args.output.resolve(), args.reference)
    if args.list:
        print('\n'.join(g['id'] for g in app.groups))
        return
    if sum(bool(v) for v in [args.new_batch, args.resume_batch, args.resume, args.group]) > 1:
        parser.error('批次新建、批次恢复、单组恢复和指定单组只能选择一种。')
    if args.resume and (args.group or args.reference):
        parser.error('--resume 不能与 --group 或 --reference 同时使用。')
    if args.reference and (not np.isfinite(args.reference).all() or np.linalg.norm(args.reference) < 1e-12):
        parser.error('--reference 必须为有限的非零向量。')
    if not app.groups:
        parser.error('没有找到完整的 Camera 3 / Camera 2 原始图片组。')
    try:
        if args.new_batch:
            app.new_batch()
        elif args.resume_batch:
            app.resume_batch(args.resume_batch.resolve())
        elif not args.resume and not args.group and (app.output / 'latest_batch.json').exists():
            app.resume_batch(Path(json.loads((app.output / 'latest_batch.json').read_text())['path']))
        elif args.resume:
            app.resume(args.resume.resolve())
        elif args.group:
            matches = [g for g in app.groups if args.group in g['id']]
            if len(matches) != 1:
                parser.error('--group 必须唯一匹配一个图片组；用 --list 查看完整列表。')
            app.start(matches[0]['id'])
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
        server.state_lock = threading.RLock()
    except (ValueError, OSError) as error:
        parser.error(str(error))
    server.app = app
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'离线标定界面：{url}\n结果目录：{app.output}\n按 Ctrl+C 停止。每轮提交后自动保存。', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止；已提交的轮次已保存在 session.json。')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
