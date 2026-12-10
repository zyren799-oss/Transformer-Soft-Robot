"""Replay nominal Energy Elastic commands with the archived six-strain solver."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "energy_elastic_pcs"))
from generate_calibrated_scans import COMMAND_FIELDS, SPLITS
from pcs_solver import L, NOMINAL_E_PA, NOMINAL_NU, R, TENDON_EA

sys.path.insert(0, str(ROOT / "1003_model_release/python"))
from cosserat_forward_kinematics import CosseratForwardKinematics, PhysicalParameters, SolverOptions


@njit(cache=True)
def hat(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


@njit(cache=True)
def rhs(x, se, bt, se_inv, bt_inv):
    rot = x[3:12].reshape(3, 3)
    v, u = x[12:15], x[15:18]
    h = hat(u)
    force = se @ (v - np.array([0., 0., 1.]))
    out = np.empty(18)
    out[:3] = rot @ v
    out[3:12] = (rot @ h).ravel()
    out[12:15] = -se_inv @ (h @ force)
    out[15:18] = -bt_inv @ (h @ (bt @ u) + hat(v) @ force)
    return out


@njit(cache=True)
def integrate(x, steps, step, se, bt, se_inv, bt_inv):
    x = x.copy()
    for _ in range(steps):
        k1 = rhs(x, se, bt, se_inv, bt_inv)
        k2 = rhs(x + 0.5 * step * k1, se, bt, se_inv, bt_inv)
        k3 = rhs(x + 0.5 * step * k2, se, bt, se_inv, bt_inv)
        k4 = rhs(x + step * k3, se, bt, se_inv, bt_inv)
        x += (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


class MatchedCosserat(CosseratForwardKinematics):
    def __init__(self):
        params = PhysicalParameters(
            segment_length_m=L, young_modulus_pa=NOMINAL_E_PA, poisson_ratio=NOMINAL_NU,
            backbone_radius_m=R, tendon_stiffness_n_per_m=np.inf,
            tendon_rest_azimuth_rad=0., actuation_transmission_ratio=1.,
        )
        super().__init__(parameters=params, solver_options=SolverOptions(root_xtol=1e-13),
                         base_rotation=np.eye(3))
        np.testing.assert_allclose(self._rest_tendon_length, params.total_length_m, atol=1e-12, rtol=0)

    def _integrate_segment(self, initial):
        n = self.solver_options.integration_steps_per_segment
        return integrate(initial, n, self.parameters.segment_length_m / n,
                         self._kse, self._kbt, self._kse_inverse, self._kbt_inverse)

    def _residuals(self, state, angles, effective_pull):
        residual = super()._residuals(state, angles, effective_pull)
        # The base residual uses an inextensible tendon here. Restore its
        # elastic extension with the original EA / commanded target length.
        target = self.parameters.total_length_m - effective_pull
        residual[-1] -= state[-1] * target / (TENDON_EA * L * 1e-2)
        return residual


MODEL = None


def init_worker():
    global MODEL
    MODEL = MatchedCosserat()


def solve_scan(job):
    sid, angles, pulls = job
    previous = None
    rows = []
    for pull in pulls:
        result = MODEL.forward(float(pull) / 1000, np.deg2rad(angles),
                               previous=previous, raise_on_failure=False)
        xyz = result.positions_m * 1000
        axes = result.backbone_orientations[:, :, 2].copy()
        norms = np.linalg.norm(axes, axis=1)
        force, residual = result.tendon_tension_n, result.residual_norm
        target = MODEL.parameters.total_length_m - float(pull) / 1000
        length = np.linalg.norm(np.diff(result.tendon_points_m, axis=0), axis=1).sum()
        if (not np.isfinite(np.r_[xyz.ravel(), norms, force, residual]).all()
                or residual > 1e-6 or force < 0 or np.max(np.abs(norms - 1)) > 1e-3
                or abs(force - TENDON_EA * (length - target) / target) > 1e-6):
            raise RuntimeError(f"{sid} at {pull:.6f} mm: residual={residual}, tension={force}, "
                               f"message={result.message}")
        rows.append((xyz, axes / norms[:, None], force, residual))
        previous = result
    return tuple(map(np.asarray, zip(*rows, strict=True)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=ROOT / "simulation_datasets/energy_elastic_pcs/scans.npz")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--reuse-small", action="store_true",
                     help="Reuse matching archived routes and save progress in batches")
    args = cli.parse_args()
    if args.workers < 1 or (args.output.exists() and any(args.output.iterdir())
                            and (not args.reuse_small or (args.output / "scans.npz").exists())):
        cli.error("Use at least one worker and a new or empty output directory")

    model = MatchedCosserat()
    p = model.parameters
    probe = np.r_[np.zeros(3), np.eye(3).ravel(), [.001, .002, 1.001, 8., -10., 3.]]
    np.testing.assert_allclose(model._integrate_segment(probe),
                               CosseratForwardKinematics._integrate_segment(model, probe),
                               atol=1e-13, rtol=0)
    source_info = json.loads(args.source.with_name("metadata.json").read_text(encoding="utf-8"))
    physics = {
        "backbone_gpa": p.young_modulus_pa / 1e9, "poisson_ratio": p.poisson_ratio,
        "backbone_radius_m": p.backbone_radius_m, "num_segments": p.n_actuated_disks,
        "segment_length_m": p.segment_length_m, "disk_mass_kg": p.moving_disk_mass_kg,
        "routing_radius_m": p.tendon_routing_radius_m, "tendon_young_modulus_pa": 1.5e9,
        "tendon_diameter_m": 0.00045, "tendon_ea_n": TENDON_EA,
        "gravity_m_per_s2": p.gravity_m_per_s2,
    }
    if physics != source_info["physics"] or source_info["calibration"] is not None:
        raise ValueError("Expected identical nominal physical parameters")
    with np.load(args.source, allow_pickle=False) as source:
        fields = {key: source[key] for key in COMMAND_FIELDS}
    pulls, angles = fields["pull_mm"], fields["angles_deg"]
    if (pulls.ndim != 2 or pulls.shape[1] != 6 or not np.all((pulls > 0) & (pulls <= 30))
            or not np.allclose(np.diff(pulls, axis=1), 5) or angles.shape != (len(pulls), 10)):
        raise ValueError("Expected six ascending +5 mm pulls within 30 mm")
    counts = {s: int((fields["split"][fields["h1_scan_idx"]] == s).sum()) for s in SPLITS}
    if counts != source_info["pair_counts"]:
        raise ValueError("Unexpected split counts")

    frames = {}
    if args.reuse_small:
        with np.load(ROOT / "simulation_datasets/six_strain_cosserat/scans.npz", allow_pickle=False) as small:
            index = {sid: i for i, sid in enumerate(fields["scan_ids"])}
            keep = [index[sid] for sid in small["scan_ids"]]
            for key in ("scan_ids", "split", "angles_deg", "pull_mm"):
                np.testing.assert_array_equal(fields[key][keep], small[key])
            cached = zip(*(small[k] for k in ("positions_mm", "disk_axes", "tension_n",
                                               "residual_norm")), strict=True)
            frames.update(zip(keep, cached, strict=True))
    pending = [i for i in range(len(pulls)) if i not in frames]
    if args.reuse_small:
        args.output.mkdir(parents=True, exist_ok=True)
        print(f"{len(frames)} archived six-strain scans reused", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for start in range(0, len(pending), 20):
            rows = pending[start:start + 20]
            path = args.output / f"batch_{start:04d}.npz"
            if args.reuse_small and path.exists():
                with np.load(path, allow_pickle=False) as batch:
                    np.testing.assert_array_equal(batch["scan_id"], fields["scan_ids"][rows])
                    np.testing.assert_array_equal(batch["angles"], angles[rows])
                    np.testing.assert_array_equal(batch["pulls"], pulls[rows])
                    data = list(zip(*(batch[f"a{i}"] for i in range(4)), strict=True))
            else:
                jobs = zip(fields["scan_ids"][rows], angles[rows], pulls[rows], strict=True)
                data = list(pool.map(solve_scan, jobs))
                if args.reuse_small:
                    scratch = path.with_suffix(".tmp.npz")
                    np.savez_compressed(scratch, scan_id=fields["scan_ids"][rows],
                                        angles=angles[rows], pulls=pulls[rows],
                                        **{f"a{i}": v for i, v in enumerate(zip(*data, strict=True))})
                    scratch.replace(path)
            frames.update(zip(rows, data, strict=True))
            print(f"{len(frames)}/{len(pulls)} six-strain scans ready", flush=True)
    xyz, axes, tension, residual = map(np.stack, zip(*(frames[i] for i in range(len(pulls))), strict=True))
    np.testing.assert_allclose(xyz[:, :, 0], 0, atol=1e-10, rtol=0)
    metadata = source_info | {
        "simulator": "Six-strain Cosserat", "implementation": "Archived equations with elastic tendon law; JIT RK4",
        "command_source": str(args.source.resolve()), "pull_transmission_ratio": 1.,
        "tendon_rest_azimuth_rad": 0., "tendon_law": "EA / (270 mm - nominal pull)",
        "max_residual_norm": float(residual.max()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "scans.npz", **fields, positions_mm=xyz, disk_axes=axes,
                        tip_position_mm=xyz[:, :, -1], tip_axis=axes[:, :, -1],
                        tension_n=tension, residual_norm=residual, effective_pull_mm=pulls)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
