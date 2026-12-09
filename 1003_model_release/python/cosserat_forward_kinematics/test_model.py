"""Regression tests for the standalone forward model."""

from __future__ import annotations

import unittest

import numpy as np

from cosserat_forward_kinematics import CosseratForwardKinematics


class ForwardModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = CosseratForwardKinematics()

    def test_rest_pose_is_a_straight_hanging_arm(self) -> None:
        result = self.model.forward(0.0, np.zeros(10))
        self.assertTrue(result.success)
        self.assertEqual(result.positions_m.shape, (11, 3))
        np.testing.assert_allclose(result.positions_m[0], 0.0, atol=1e-12)
        self.assertLess(np.max(np.abs(result.positions_m[:, :2])), 1e-5)
        self.assertAlmostEqual(result.positions_m[-1, 2], -0.27, delta=1e-3)
        determinants = np.linalg.det(result.orientations)
        np.testing.assert_allclose(determinants, 1.0, atol=1e-6)

    def test_all_ten_disk_angles_are_accepted(self) -> None:
        angles = np.deg2rad(np.linspace(-8.0, 8.0, 10))
        result = self.model.forward(0.003, angles)
        self.assertTrue(result.success)
        self.assertEqual(result.disk_positions_m.shape, (10, 3))
        self.assertTrue(np.isfinite(result.positions_m).all())
        self.assertLess(result.residual_norm, 1e-4)

    def test_batch_shapes_and_warm_start(self) -> None:
        pulls = np.array([0.001, 0.002])
        angles = np.zeros((2, 10))
        results = self.model.forward_batch(pulls, angles)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(result.success for result in results))
        self.assertGreater(results[1].effective_pull_length_m, results[0].effective_pull_length_m)

    def test_requires_exactly_ten_angles(self) -> None:
        with self.assertRaises(ValueError):
            self.model.forward(0.0, np.zeros(9))


if __name__ == "__main__":
    unittest.main()
