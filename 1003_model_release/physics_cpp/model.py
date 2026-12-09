"""Self-contained static Cosserat forward model.

The public input is one motor-side tendon pull and the independent rotations
of the ten moving guide disks.  Disk 0 is the clamped base, so a ten-segment
arm has eleven output disk centers.  The equilibrium calculation is copied
from the production ``pcs_cosserat.cosserat_rod`` model, but this module has no
dependency on rendering, Gaussian splatting, CUDA, or the rest of the project.

Internally, each rod segment retains all six Cosserat strains (two shear, one
extension, two bending, and one torsion).  A multiple-shooting root solve
enforces force/moment balance at every disk and the tendon-length constraint.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from scipy.optimize import root

_E3 = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class PhysicalParameters:
    """Adjustable physical and actuator parameters, all in SI units."""

    n_actuated_disks: int = 10
    segment_length_m: float = 0.027
    young_modulus_pa: float = 50.0e9
    poisson_ratio: float = 0.30
    backbone_radius_m: float = 0.0005
    tendon_routing_radius_m: float = 0.008
    tendon_stiffness_n_per_m: float = 4500.0
    moving_disk_mass_kg: float = 0.002
    gravity_m_per_s2: float = 9.81
    tendon_rest_azimuth_rad: float = -0.5005607718276045
    actuation_transmission_ratio: float = 0.6

    def validate(self) -> None:
        if self.n_actuated_disks < 1:
            raise ValueError("n_actuated_disks must be positive")
        positive = {
            "segment_length_m": self.segment_length_m,
            "young_modulus_pa": self.young_modulus_pa,
            "backbone_radius_m": self.backbone_radius_m,
            "tendon_routing_radius_m": self.tendon_routing_radius_m,
            "moving_disk_mass_kg": self.moving_disk_mass_kg,
            "actuation_transmission_ratio": self.actuation_transmission_ratio,
        }
        for name, value in positive.items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if np.isnan(self.tendon_stiffness_n_per_m) or self.tendon_stiffness_n_per_m <= 0:
            raise ValueError("tendon_stiffness_n_per_m must be positive; np.inf is allowed")
        if not np.isfinite(self.gravity_m_per_s2) or self.gravity_m_per_s2 < 0:
            raise ValueError("gravity_m_per_s2 must be finite and non-negative")
        if not np.isfinite(self.tendon_rest_azimuth_rad):
            raise ValueError("tendon_rest_azimuth_rad must be finite")
        if not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie in (-1, 0.5)")

    @property
    def n_disks(self) -> int:
        """Total disks including fixed disk 0."""
        return self.n_actuated_disks + 1

    @property
    def total_length_m(self) -> float:
        return self.n_actuated_disks * self.segment_length_m

    @property
    def bending_torsion_stiffness(self) -> np.ndarray:
        radius = self.backbone_radius_m
        area_moment = np.pi * radius**4 / 4.0
        polar_moment = np.pi * radius**4 / 2.0
        shear_modulus = self.young_modulus_pa / (2.0 * (1.0 + self.poisson_ratio))
        return np.diag(
            [
                self.young_modulus_pa * area_moment,
                self.young_modulus_pa * area_moment,
                shear_modulus * polar_moment,
            ]
        )

    @property
    def shear_extension_stiffness(self) -> np.ndarray:
        area = np.pi * self.backbone_radius_m**2
        shear_modulus = self.young_modulus_pa / (2.0 * (1.0 + self.poisson_ratio))
        return np.diag(
            [shear_modulus * area, shear_modulus * area, self.young_modulus_pa * area]
        )

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "PhysicalParameters":
        obj = cls(**values)
        obj.validate()
        return obj


@dataclass(frozen=True)
class SolverOptions:
    """Numerical settings; four RK4 steps are accurate to a few micrometres here."""

    integration_steps_per_segment: int = 4
    pull_continuation_step_m: float = 0.002
    angle_continuation_step_rad: float = np.deg2rad(15.0)
    residual_tolerance: float = 1.0e-4
    root_xtol: float = 1.0e-11
    max_function_evaluations: int = 20000

    def validate(self) -> None:
        if self.integration_steps_per_segment < 1:
            raise ValueError("integration_steps_per_segment must be >= 1")
        if self.pull_continuation_step_m <= 0:
            raise ValueError("pull_continuation_step_m must be positive")
        if self.angle_continuation_step_rad <= 0:
            raise ValueError("angle_continuation_step_rad must be positive")
        if self.residual_tolerance <= 0 or self.root_xtol <= 0:
            raise ValueError("solver tolerances must be positive")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "SolverOptions":
        obj = cls(**values)
        obj.validate()
        return obj


@dataclass
class ForwardResult:
    """One forward-model result.

    ``positions_m`` has shape ``(n_disks, 3)`` and includes the fixed base at
    row zero.  ``disk_positions_m`` is the ten moving disks only.
    """

    positions_m: np.ndarray
    orientations: np.ndarray
    backbone_orientations: np.ndarray
    tendon_points_m: np.ndarray
    curvature_per_m: np.ndarray
    shear_extension: np.ndarray
    commanded_pull_length_m: float
    effective_pull_length_m: float
    disk_angles_rad: np.ndarray
    tendon_tension_n: float
    residual_norm: float
    success: bool
    message: str
    _solver_state: np.ndarray

    @property
    def disk_positions_m(self) -> np.ndarray:
        return self.positions_m[1:]

    @property
    def disk_angles_deg(self) -> np.ndarray:
        return np.rad2deg(self.disk_angles_rad)

    def as_serializable_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "message": self.message,
            "commanded_pull_length_m": self.commanded_pull_length_m,
            "effective_pull_length_m": self.effective_pull_length_m,
            "disk_angles_rad": self.disk_angles_rad.tolist(),
            "disk_angles_deg": self.disk_angles_deg.tolist(),
            "positions_m": self.positions_m.tolist(),
            "disk_positions_m": self.disk_positions_m.tolist(),
            "tendon_tension_n": self.tendon_tension_n,
            "residual_norm": self.residual_norm,
        }


def _hat(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _rotation_z(angles: np.ndarray) -> np.ndarray:
    out = np.zeros((len(angles), 3, 3), dtype=float)
    cosine, sine = np.cos(angles), np.sin(angles)
    out[:, 0, 0], out[:, 0, 1] = cosine, -sine
    out[:, 1, 0], out[:, 1, 1] = sine, cosine
    out[:, 2, 2] = 1.0
    return out


def _right_handed_hanging_rotation() -> np.ndarray:
    """Rotate internal +Z-down coordinates to an external -Z-down frame."""
    return np.diag([1.0, -1.0, -1.0])


class CosseratForwardKinematics:
    """Forward map from a tendon command and ten disk angles to disk poses."""

    def __init__(
        self,
        parameters: Optional[PhysicalParameters] = None,
        solver_options: Optional[SolverOptions] = None,
        base_position_m: Optional[Iterable[float]] = None,
        base_rotation: Optional[np.ndarray] = None,
    ) -> None:
        self.parameters = parameters or PhysicalParameters()
        self.solver_options = solver_options or SolverOptions()
        self.parameters.validate()
        self.solver_options.validate()
        self.base_position_m = np.asarray(
            np.zeros(3) if base_position_m is None else base_position_m, dtype=float
        ).reshape(3)
        self.base_rotation = np.asarray(
            _right_handed_hanging_rotation() if base_rotation is None else base_rotation,
            dtype=float,
        ).reshape(3, 3)
        if not np.all(np.isfinite(self.base_position_m)):
            raise ValueError("base_position_m must contain finite values")
        should_be_identity = self.base_rotation.T @ self.base_rotation
        if not np.allclose(should_be_identity, np.eye(3), atol=1e-8):
            raise ValueError("base_rotation must be orthonormal")
        if np.linalg.det(self.base_rotation) < 0.0:
            raise ValueError("base_rotation must be right-handed (determinant +1)")
        # Cache constants used thousands of times by finite-difference root
        # iterations.  This matters substantially for large dataset runs.
        self._kse = self.parameters.shear_extension_stiffness
        self._kbt = self.parameters.bending_torsion_stiffness
        self._kse_inverse = np.linalg.inv(self._kse)
        self._kbt_inverse = np.linalg.inv(self._kbt)
        self._rest_tendon_length = self._calculate_reference_tendon_length()

    def forward(
        self,
        commanded_pull_length_m: float,
        disk_angles_rad: Iterable[float],
        *,
        previous: Optional[ForwardResult] = None,
        raise_on_failure: bool = True,
    ) -> ForwardResult:
        """Calculate all disk poses for one actuator command.

        Parameters
        ----------
        commanded_pull_length_m:
            Motor-side cable pull.  The calibrated transmission ratio is
            applied before the tendon constraint is solved.
        disk_angles_rad:
            Exactly ten independent rotations for moving disks 1..10.  Disk 0
            is fixed and intentionally absent from this input.
        previous:
            Optional nearby result used as a continuation/warm start.  This is
            the preferred path when generating a trajectory or large dataset.
        """
        pull = float(commanded_pull_length_m)
        if not np.isfinite(pull) or pull < 0.0:
            raise ValueError("commanded_pull_length_m must be finite and non-negative")
        angles = np.asarray(disk_angles_rad, dtype=float).reshape(-1)
        expected = self.parameters.n_actuated_disks
        if angles.size != expected:
            raise ValueError(
                f"disk_angles_rad must contain {expected} values for disks 1..{expected}; "
                f"got {angles.size}"
            )
        if not np.all(np.isfinite(angles)):
            raise ValueError("disk_angles_rad contains a non-finite value")

        effective_pull = pull * self.parameters.actuation_transmission_ratio
        if effective_pull >= self.parameters.total_length_m:
            raise ValueError("effective tendon pull must be less than total arm length")
        full_angles = np.concatenate([[0.0], angles])

        if previous is None:
            state = self._straight_state()
            start_pull = 0.0
            start_angles = np.zeros(self.parameters.n_disks)
        else:
            if previous.disk_angles_rad.size != expected:
                raise ValueError("previous result belongs to a model with a different size")
            state = previous._solver_state.copy()
            start_pull = previous.effective_pull_length_m
            start_angles = np.concatenate([[0.0], previous.disk_angles_rad])

        angle_delta = full_angles - start_angles
        options = self.solver_options
        n_pull = int(np.ceil(abs(effective_pull - start_pull) / options.pull_continuation_step_m))
        n_angle = int(
            np.ceil(np.max(np.abs(angle_delta)) / options.angle_continuation_step_rad)
        )
        fractions = np.linspace(0.0, 1.0, max(1, n_pull, n_angle) + 1)[1:]
        solution = None
        for fraction in fractions:
            pull_i = start_pull + fraction * (effective_pull - start_pull)
            angles_i = start_angles + fraction * angle_delta
            args = (angles_i, pull_i)
            solution = root(
                self._residuals,
                state,
                args=args,
                method="hybr",
                options={
                    "xtol": options.root_xtol,
                    "maxfev": options.max_function_evaluations,
                },
            )
            if not solution.success or np.linalg.norm(solution.fun) > 1e-6:
                fallback = root(
                    self._residuals,
                    solution.x,
                    args=args,
                    method="lm",
                    options={"xtol": 1e-13, "ftol": 1e-13, "maxiter": 2000},
                )
                if np.linalg.norm(fallback.fun) < np.linalg.norm(solution.fun):
                    solution = fallback
            state = solution.x

        assert solution is not None
        residual_norm = float(np.linalg.norm(solution.fun))
        success = bool(solution.success and residual_norm < options.residual_tolerance)
        internal = self._forward_pass(state, full_angles)
        positions, rod_rotations, disk_rotations, tendon_points = self._to_output_frame(
            internal["positions"],
            internal["rotations"],
            internal["tendon_points"],
            full_angles,
        )
        n = self.parameters.n_actuated_disks
        result = ForwardResult(
            positions_m=positions,
            orientations=disk_rotations,
            backbone_orientations=rod_rotations,
            tendon_points_m=tendon_points,
            curvature_per_m=internal["u_start"].copy(),
            shear_extension=internal["v_start"].copy(),
            commanded_pull_length_m=pull,
            effective_pull_length_m=effective_pull,
            disk_angles_rad=angles.copy(),
            tendon_tension_n=float(state[6 * n]),
            residual_norm=residual_norm,
            success=success,
            message=str(solution.message),
            _solver_state=state.copy(),
        )
        if raise_on_failure and not success:
            raise RuntimeError(
                f"Cosserat solve failed (residual={residual_norm:.3e}): {solution.message}"
            )
        return result

    def forward_effective_pull(
        self,
        effective_pull_length_m: float,
        disk_angles_rad: Iterable[float],
        **kwargs: Any,
    ) -> ForwardResult:
        """Solve when the input is already the effective geometric pull."""
        commanded = effective_pull_length_m / self.parameters.actuation_transmission_ratio
        return self.forward(commanded, disk_angles_rad, **kwargs)

    def forward_batch(
        self,
        commanded_pull_lengths_m: Iterable[float],
        disk_angles_rad: np.ndarray,
        *,
        warm_start: bool = True,
        raise_on_failure: bool = True,
    ) -> list[ForwardResult]:
        """Sequential batch solve with optional continuation between rows."""
        pulls = np.asarray(commanded_pull_lengths_m, dtype=float).reshape(-1)
        angles = np.asarray(disk_angles_rad, dtype=float)
        expected_shape = (len(pulls), self.parameters.n_actuated_disks)
        if angles.shape != expected_shape:
            raise ValueError(f"disk_angles_rad must have shape {expected_shape}; got {angles.shape}")
        results: list[ForwardResult] = []
        previous: Optional[ForwardResult] = None
        for pull, row in zip(pulls, angles):
            result = self.forward(
                pull,
                row,
                previous=previous if warm_start else None,
                raise_on_failure=raise_on_failure,
            )
            results.append(result)
            previous = result if result.success and warm_start else None
        return results

    def _straight_state(self) -> np.ndarray:
        n = self.parameters.n_actuated_disks
        state = np.zeros(6 * n + 1)
        state[: 6 * n].reshape(n, 6)[:, 2] = 1.0
        return state

    def _strain_rhs(self, state: np.ndarray) -> np.ndarray:
        rotation = state[3:12].reshape(3, 3)
        shear_extension = state[12:15]
        curvature = state[15:18]
        curvature_hat = _hat(curvature)
        dv = -self._kse_inverse @ (
            curvature_hat @ (self._kse @ (shear_extension - _E3))
        )
        du = -self._kbt_inverse @ (
            curvature_hat @ (self._kbt @ curvature)
            + _hat(shear_extension) @ (self._kse @ (shear_extension - _E3))
        )
        dp = rotation @ shear_extension
        d_rotation = rotation @ curvature_hat
        return np.concatenate([dp, d_rotation.reshape(9), dv, du])

    def _integrate_segment(self, initial: np.ndarray) -> np.ndarray:
        steps = self.solver_options.integration_steps_per_segment
        step_size = self.parameters.segment_length_m / steps
        state = initial.copy()
        for _ in range(steps):
            k1 = self._strain_rhs(state)
            k2 = self._strain_rhs(state + 0.5 * step_size * k1)
            k3 = self._strain_rhs(state + 0.5 * step_size * k2)
            k4 = self._strain_rhs(state + step_size * k3)
            state += (step_size / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return state

    def _forward_pass(self, solver_state: np.ndarray, full_angles: np.ndarray) -> dict[str, np.ndarray]:
        params = self.parameters
        n = params.n_actuated_disks
        strains = solver_state[: 6 * n].reshape(n, 6)
        v_start, u_start = strains[:, :3], strains[:, 3:]
        v_end, u_end = np.zeros_like(v_start), np.zeros_like(u_start)
        positions = np.zeros((n + 1, 3))
        rotations = np.zeros((n + 1, 3, 3))
        rotations[0] = np.eye(3)
        state = np.concatenate([np.zeros(3), np.eye(3).reshape(9), v_start[0], u_start[0]])
        for segment in range(n):
            state[12:15] = v_start[segment]
            state[15:18] = u_start[segment]
            state = self._integrate_segment(state)
            positions[segment + 1] = state[:3]
            rotations[segment + 1] = state[3:12].reshape(3, 3)
            v_end[segment], u_end[segment] = state[12:15], state[15:18]

        hole_angles = params.tendon_rest_azimuth_rad + full_angles
        local_offsets = np.column_stack(
            [
                params.tendon_routing_radius_m * np.cos(hole_angles),
                params.tendon_routing_radius_m * np.sin(hole_angles),
                np.zeros(n + 1),
            ]
        )
        tendon_points = positions + np.einsum("nij,nj->ni", rotations, local_offsets)
        return {
            "positions": positions,
            "rotations": rotations,
            "v_start": v_start,
            "u_start": u_start,
            "v_end": v_end,
            "u_end": u_end,
            "tendon_points": tendon_points,
        }

    def _calculate_reference_tendon_length(self) -> float:
        params = self.parameters
        azimuth = params.tendon_rest_azimuth_rad
        offset = np.array(
            [
                params.tendon_routing_radius_m * np.cos(azimuth),
                params.tendon_routing_radius_m * np.sin(azimuth),
                0.0,
            ]
        )
        points = np.tile(offset, (params.n_disks, 1))
        points[:, 2] = np.arange(params.n_disks) * params.segment_length_m
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    def _residuals(
        self,
        solver_state: np.ndarray,
        full_angles: np.ndarray,
        effective_pull: float,
    ) -> np.ndarray:
        params = self.parameters
        n = params.n_actuated_disks
        tension = float(solver_state[6 * n])
        values = self._forward_pass(solver_state, full_angles)
        positions = values["positions"]
        rotations = values["rotations"]
        tendon_points = values["tendon_points"]
        v_start, u_start = values["v_start"], values["u_start"]
        v_end, u_end = values["v_end"], values["u_end"]
        kse = self._kse
        kbt = self._kbt

        force_scale = max(params.moving_disk_mass_kg * params.gravity_m_per_s2, 1e-9)
        moment_scale = force_scale * params.segment_length_m
        length_scale = params.segment_length_m * 1e-2
        residual = np.zeros(6 * n + 1)
        for disk in range(1, n + 1):
            rotation = rotations[disk]
            force_in = rotation @ (kse @ (v_end[disk - 1] - _E3))
            moment_in = rotation @ (kbt @ u_end[disk - 1])
            if disk < n:
                force_out = rotation @ (kse @ (v_start[disk] - _E3))
                moment_out = rotation @ (kbt @ u_start[disk])
            else:
                force_out = np.zeros(3)
                moment_out = np.zeros(3)

            tendon_force = np.zeros(3)
            previous_direction = tendon_points[disk - 1] - tendon_points[disk]
            previous_norm = np.linalg.norm(previous_direction)
            if previous_norm > 1e-12:
                tendon_force += tension * previous_direction / previous_norm
            if disk < n:
                next_direction = tendon_points[disk + 1] - tendon_points[disk]
                next_norm = np.linalg.norm(next_direction)
                if next_norm > 1e-12:
                    tendon_force += tension * next_direction / next_norm
            tendon_moment = np.cross(tendon_points[disk] - positions[disk], tendon_force)
            gravity_force = np.array(
                [0.0, 0.0, params.moving_disk_mass_kg * params.gravity_m_per_s2]
            )
            start = 6 * (disk - 1)
            residual[start : start + 3] = (
                force_in - force_out - tendon_force - gravity_force
            ) / force_scale
            residual[start + 3 : start + 6] = (
                moment_in - moment_out - tendon_moment
            ) / moment_scale

        routed_length = float(np.linalg.norm(np.diff(tendon_points, axis=0), axis=1).sum())
        tendon_extension = tension / params.tendon_stiffness_n_per_m
        residual[6 * n] = (
            routed_length
            - (self._rest_tendon_length - effective_pull + tendon_extension)
        ) / length_scale
        return residual

    def _to_output_frame(
        self,
        positions: np.ndarray,
        rotations: np.ndarray,
        tendon_points: np.ndarray,
        full_angles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        output_positions = positions @ self.base_rotation.T + self.base_position_m
        output_tendon = tendon_points @ self.base_rotation.T + self.base_position_m
        backbone_rotations = np.einsum("ij,njk->nik", self.base_rotation, rotations)
        local_disk_spin = _rotation_z(full_angles)
        disk_rotations = np.einsum("nij,njk->nik", backbone_rotations, local_disk_spin)
        return output_positions, backbone_rotations, disk_rotations, output_tendon


def load_configuration(
    path: str | Path,
) -> tuple[PhysicalParameters, SolverOptions, np.ndarray, np.ndarray]:
    """Load the editable JSON configuration shipped with this package."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    parameters = PhysicalParameters.from_dict(payload.get("physical_parameters", {}))
    options = SolverOptions.from_dict(payload.get("solver_options", {}))
    frame = payload.get("output_frame", {})
    position = np.asarray(frame.get("base_position_m", [0.0, 0.0, 0.0]), dtype=float)
    rotation = np.asarray(
        frame.get("base_rotation", _right_handed_hanging_rotation().tolist()), dtype=float
    )
    return parameters, options, position, rotation


def configuration_dict(
    parameters: PhysicalParameters, solver_options: SolverOptions
) -> dict[str, Any]:
    """Useful for metadata and multiprocessing without private object state."""
    return {
        "physical_parameters": asdict(parameters),
        "solver_options": asdict(solver_options),
    }
