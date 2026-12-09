import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from app import Application, ROOT
from batch import cluster_directions, orient_result
from geometry import reconstruct, GeometryError
from report import write_report
from test_calibration import projected_annotations


class BatchTests(unittest.TestCase):
    def test_outliers_and_reverse_direction_are_excluded(self):
        angles = np.radians([-.8, -.5, -.3, 0, .2, .4, .5, .8, 40, 180])
        result = cluster_directions([{'direction': [np.cos(a), np.sin(a), 0]} for a in angles], 5)
        self.assertEqual(result['status'], 'accepted')
        self.assertEqual(result['kept_trials'], list(range(1, 9)))
        self.assertEqual(result['excluded_trials'], [9, 10])
        self.assertLess(result['filtered_statistics']['angle_rms_deg'], 1)
        self.assertGreater(result['raw_statistics']['angle_rms_deg'], 30)

    def test_six_trials_eight_degrees(self):
        with tempfile.TemporaryDirectory() as temp:
            app = Application(ROOT, Path(temp))
            app.new_batch()
            self.assertEqual(app.session['target_count'], 6)
            self.assertEqual(app.batch['threshold_deg'], 8)
            _, _, annotations = projected_annotations(.01)
            points = [[a['points'][0], a['points'][-1]] for a in annotations]
            for i in range(6):
                selected, result = app.compute({'points': points})
                app.session['trials'].append(dict(index=i+1, annotations=selected, result=result))
                app.save()
            self.assertEqual(app.batch['completed_groups'], 1)
            self.assertEqual(app.state()['cluster']['status'], 'accepted')
            write_report(app.session, app.directory)
            self.assertIn('6 / 6', (app.directory / 'report.html').read_text())
        angles = np.radians([0, 2, 4, 7, 40, 90])
        vectors = [{'direction': [np.cos(a), np.sin(a), 0]} for a in angles]
        clustered = cluster_directions(vectors)
        self.assertEqual(clustered['kept_trials'], [1, 2, 3, 4])
        self.assertEqual(clustered['excluded_trials'], [5, 6])
        self.assertEqual(cluster_directions(vectors[:5])['status'], 'collecting')

    def test_no_majority_does_not_invent_average(self):
        vectors = [{'direction': [1, 0, 0]}] * 5 + [{'direction': [0, 1, 0]}] * 5
        result = cluster_directions(vectors)
        self.assertEqual(result['status'], 'needs_review')
        self.assertIsNone(result['filtered_statistics'])
        self.assertEqual(result['excluded_trials'], [])

    def test_clustering_does_not_chain_far_apart_directions(self):
        angles = np.radians(np.arange(10) * 4)
        result = cluster_directions([{'direction': [np.cos(a), np.sin(a), 0]} for a in angles], 5)
        self.assertEqual(result['status'], 'needs_review')
        for cluster in result['clusters']:
            self.assertLessEqual((max(cluster) - min(cluster)) * 4, 5)

    def test_two_point_order_controls_signed_direction(self):
        _, expected, annotations = projected_annotations(.01)
        for a in annotations:
            a['points'] = [a['points'][0], a['points'][-1]]
        result = orient_result(reconstruct(annotations), annotations)
        self.assertGreater(np.dot(result['direction'], expected), .99999)
        self.assertAlmostEqual(np.linalg.norm(result['direction_manipulator']), 1.)
        for a in annotations:
            a['points'].reverse()
        reverse = orient_result(reconstruct(annotations), annotations)
        np.testing.assert_allclose(reverse['direction'], -np.array(result['direction']), atol=1e-8)
        annotations[0]['points'].reverse()
        uncertain = orient_result(reconstruct(annotations), annotations)
        self.assertFalse(uncertain['orientation_consistent'])
        self.assertTrue(uncertain['warnings'])
        clustered = cluster_directions([result] * 4 + [uncertain] * 2)
        self.assertEqual(clustered['status'], 'accepted')
        self.assertEqual(clustered['kept_trials'], [1, 2, 3, 4])
        self.assertEqual(clustered['ambiguous_trials'], [5, 6])
        self.assertEqual(clustered['excluded_trials'], [5, 6])
        self.assertEqual(cluster_directions([uncertain] * 6)['status'], 'needs_review')

    def test_batch_150_records_resume_reset_and_no_matlab_mutation(self):
        matlab = ROOT / 'expData_newfolder.m'
        before = hashlib.sha256(matlab.read_bytes()).hexdigest()
        _, _, annotations = projected_annotations(.01)
        points = [[a['points'][0], a['points'][-1]] for a in annotations]
        with tempfile.TemporaryDirectory() as temp:
            app = Application(ROOT, Path(temp))
            app.new_batch(target_count=10)
            original_directory = app.batch_directory
            self.assertEqual([e['matlab_index'] for e in app.batch['entries']], list(range(1, 16)))
            with self.assertRaises(ValueError):
                app.compute({'points': [a['points'] for a in annotations]})
            for entry in list(app.batch['entries']):
                app.select_batch_group(entry['group'])
                for i in range(10):
                    selected, result = app.compute({'points': points})
                    app.session['trials'].append(dict(index=i+1, annotations=selected, result=result))
                    app.save()
            self.assertEqual(app.batch['total_trials'], 150)
            self.assertTrue(app.batch['ready_for_matlab_review'])
            self.assertFalse(app.batch['matlab_written'])
            write_report(app.session, app.directory)
            cluster = json.loads((app.directory / 'cluster.json').read_text())
            self.assertEqual(len(cluster['kept_trials']), 10)
            self.assertIsNotNone(cluster['mean_direction_manipulator'])
            app.set_threshold(3)
            resumed = Application(ROOT, Path(temp))
            resumed.resume_batch(original_directory / 'batch.json')
            self.assertEqual(resumed.batch['total_trials'], 150)
            self.assertEqual(resumed.session['cluster_threshold_deg'], 3)
            resumed.new_batch(target_count=10)
            self.assertEqual(resumed.batch['total_trials'], 0)
            self.assertNotEqual(resumed.batch_directory, original_directory)
            self.assertTrue((original_directory / 'batch.json').exists())
            self.assertEqual(json.loads((original_directory / 'batch.json').read_text())['total_trials'], 150)
        self.assertEqual(hashlib.sha256(matlab.read_bytes()).hexdigest(), before)


if __name__ == '__main__':
    unittest.main()
