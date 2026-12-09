"""Run with: .venv/bin/python -m unittest discover -s offline_line_calibration -v"""
import json
from pathlib import Path
import tempfile
import unittest
import threading
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import cv2
import numpy as np

from app import Application, Handler, ROOT, discover
from geometry import GeometryError, camera_model, reconstruct, statistics
from report import write_report


def projected_annotations(span_scale=1.0):
    point = np.array([0., -90., 650.])
    direction = np.array([.3, .92, -.25])
    direction /= np.linalg.norm(direction)
    annotations = []
    # Deliberately choose different endpoints in the two views.
    for camera_id, ts in [(3, [-90, 15, 120]), (2, [-60, 40, 100])]:
        K, dist, R, t = camera_model(camera_id)
        points = point + np.array(ts)[:, None] * span_scale * direction
        camera_points = points @ R.T + t
        pixels, _ = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), K, dist)
        annotations.append(dict(camera_id=camera_id, points=pixels.reshape(-1, 2).tolist()))
    return point, direction, annotations


class GeometryTests(unittest.TestCase):
    def test_recover_known_line_with_distortion_and_unmatched_endpoints(self):
        point, direction, annotations = projected_annotations()
        result = reconstruct(annotations)
        recovered = np.array(result['direction'])
        self.assertLess(np.linalg.norm(np.cross(direction, recovered)), 1e-5)
        self.assertLess(np.linalg.norm(np.cross(np.array(result['point_mm']) - point, direction)), .01)
        self.assertLess(max(result['fit_rms_px']), .01)

    def test_endpoint_reversal_and_view_order(self):
        _, _, annotations = projected_annotations()
        result = reconstruct(annotations)
        annotations.reverse()
        for a in annotations:
            a['points'].reverse()
        second = reconstruct(annotations)
        np.testing.assert_allclose(result['direction'], second['direction'], atol=1e-10)
        np.testing.assert_allclose(result['point_mm'], second['point_mm'], atol=1e-8)

    def test_reject_coincident_clicks_and_nonfinite(self):
        _, _, annotations = projected_annotations()
        annotations[0]['points'] = [[100, 100], [100, 100]]
        with self.assertRaises(GeometryError):
            reconstruct(annotations)
        annotations[0]['points'] = [[100, 100], [float('nan'), 102]]
        with self.assertRaises(GeometryError):
            reconstruct(annotations)

    def test_short_clicks_are_accepted_and_included_in_statistics(self):
        _, direction, annotations = projected_annotations(span_scale=.001)
        result = reconstruct(annotations)
        self.assertTrue(all(0 < span < 1 for span in result['point_span_px']))
        self.assertEqual(len(result['warnings']), 2)
        self.assertLess(np.linalg.norm(np.cross(direction, result['direction'])), 1e-5)
        stats = statistics([result] * 10)
        self.assertEqual(stats['count'], 10)
        self.assertLess(stats['angle_max_deg'], 1e-5)

    def test_reject_epipolar_line(self):
        # Construct a world line in the plane through both camera centers.
        _, _, R, t = camera_model(3)
        camera_center = -np.linalg.solve(R, t)
        point = np.array([0., 0., 700.])
        direction = camera_center / np.linalg.norm(camera_center)
        annotations = []
        for camera_id in (3, 2):
            K, dist, R, t = camera_model(camera_id)
            world = point + np.array([-100, 100])[:, None] * direction
            pixels, _ = cv2.projectPoints(world @ R.T + t, np.zeros(3), np.zeros(3), K, dist)
            annotations.append(dict(camera_id=camera_id, points=pixels.reshape(-1, 2).tolist()))
        with self.assertRaises(GeometryError):
            reconstruct(annotations)

    def test_rotation_convention_matches_logged_camera_centers(self):
        import calibration_information as c
        center2 = -c.R12 @ c.T12
        _, _, R, t = camera_model(3)
        center3 = center2 + c.R12 @ (-np.linalg.solve(R, t))
        np.testing.assert_allclose(center2, [384.99, 20.92, -8.99], atol=.01)
        np.testing.assert_allclose(center3, [446.22, -17.73, 431.07], atol=.06)

    def test_http_ten_trials_and_limit(self):
        _, _, annotations = projected_annotations()
        with tempfile.TemporaryDirectory() as temp:
            app = Application(ROOT, Path(temp))
            server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            server.app = app
            server.state_lock = threading.RLock()
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            def request(path, payload=None):
                data = json.dumps(payload).encode() if payload is not None else None
                req = Request(base + path, data=data, headers={'Content-Type': 'application/json'})
                with urlopen(req, timeout=10) as response:
                    return response.read()
            try:
                request('/api/start', {'group': app.groups[0]['id']})
                payload = {'points': [a['points'] for a in annotations]}
                preview = json.loads(request('/api/preview', payload))
                self.assertIn('plot', preview)
                for i in range(10):
                    state = json.loads(request('/api/commit', {**payload, 'trial_index': i}))
                    self.assertEqual(len(state['session']['trials']), i + 1)
                with self.assertRaises(HTTPError) as context:
                    request('/api/commit', {**payload, 'trial_index': 10})
                self.assertEqual(context.exception.code, 400)
                self.assertIn(b'plotly', request('/report'))
                self.assertIn('data', json.loads(request('/api/plot')))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)

    def test_axial_statistics_known_angles(self):
        angles = np.radians([-2, -1, 0, 1, 2] * 2)
        directions = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(10)])
        directions[::2] *= -1
        stats = statistics([dict(direction=d.tolist()) for d in directions], [1, 0, 0])
        expected = np.array([2, 1, 0, 1, 2] * 2)
        np.testing.assert_allclose(stats['angles_to_mean_deg'], expected, atol=1e-6)
        self.assertAlmostEqual(stats['angle_sample_variance_deg2'], expected.var(ddof=1), places=7)
        self.assertAlmostEqual(stats['pairwise_max_deg'], 4., places=7)
        self.assertAlmostEqual(stats['angle_rms_deg'], np.sqrt(2), places=7)

    def test_dataset_and_session_report_resume(self):
        groups = discover(ROOT)
        self.assertGreaterEqual(len(groups), 20)
        _, _, annotations = projected_annotations()
        with tempfile.TemporaryDirectory() as temp:
            app = Application(ROOT, Path(temp))
            app.start(groups[0]['id'])
            session_file = app.directory / 'session.json'
            for i in range(10):
                selected, result = app.compute({'points': [a['points'] for a in annotations]})
                app.session['trials'].append(dict(index=i + 1, annotations=selected, result=result))
                app.save()
            stats = write_report(app.session, app.directory)
            self.assertEqual(stats['count'], 10)
            self.assertLess(stats['angle_max_deg'], 1e-5)
            self.assertTrue((app.directory / 'report.html').stat().st_size > 1_000_000)
            self.assertEqual(len((app.directory / 'trials.csv').read_text(encoding='utf-8-sig').splitlines()), 11)
            resumed = Application(ROOT, Path(temp))
            resumed.resume(session_file)
            self.assertEqual(len(resumed.session['trials']), 10)
            self.assertEqual(json.loads(session_file.read_text())['group'], groups[0]['id'])


if __name__ == '__main__':
    unittest.main()
