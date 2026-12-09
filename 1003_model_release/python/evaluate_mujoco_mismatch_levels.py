#!/usr/bin/env python3
"""Compare nominal and mismatched MuJoCo terminal poses.

This is a forward-simulation experiment only.  It does not load or evaluate
the Transformer, MLP, or chain-rule state estimator.  Fifty held-out commands
are simulated once with the nominal MuJoCo model and once with each of four
nested virtual-hardware mismatch levels (D1--D4).  The reported quantities are
the terminal-position distance and terminal-direction angle between the
nominal and mismatched simulations.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from generate_report1_mujoco_validation import (
    NUM_SEGMENTS,
    REFERENCE_TENDON_LENGTH_M,
    TENDON_ROUTING_RADIUS_M,
    RotatingDiskMuJoCo,
    select_test_commands,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
DEFAULT_SPLIT = (
    PROJECT_ROOT
    / "models/compact_0930_d192_l6_ff576_unfiltered/split_indices.npz"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/mujoco_mismatch_d1_d4_50"


@dataclass(frozen=True)
class MismatchLevel:
    name: str
    joint_stiffness_max_fraction: float
    tendon_kp_max_fraction: float
    body_mass_max_fraction: float
    routing_radius_max_fraction: float
    max_segment_rest_bend_deg: float
    max_routing_angle_offset_deg: float
    max_joint_frictionloss_nm: float
    max_pull_gain_fraction: float
    max_slack_mm: float
    max_hysteresis_mm: float
    use_bidirectional_approach: bool


LEVELS = (
    MismatchLevel("D1", 0.10, 0.05, 0.05, 0.01, 0.00, 0.0, 0.0, 0.00, 0.0, 0.0, False),
    MismatchLevel("D2", 0.20, 0.10, 0.10, 0.02, 0.75, 1.0, 1.0e-4, 0.00, 0.0, 0.0, False),
    MismatchLevel("D3", 0.30, 0.15, 0.15, 0.03, 1.50, 2.0, 4.0e-4, 0.05, 1.0, 0.5, True),
    MismatchLevel("D4", 0.40, 0.25, 0.20, 0.05, 2.00, 3.0, 1.0e-3, 0.10, 2.0, 1.0, True),
)


def _smooth_profile(rng: np.random.Generator, size: int) -> np.ndarray:
    """Return a bounded, smooth, zero-centered spatial profile."""
    values = rng.normal(size=size)
    for _ in range(3):
        padded = np.pad(values, (1, 1), mode="edge")
        values = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]
    values -= values.mean()
    scale = float(np.max(np.abs(values)))
    if scale < 1e-12:
        return np.zeros(size, dtype=np.float64)
    return values / scale


def _signed_magnitude(rng: np.random.Generator) -> float:
    return float(np.sign(rng.normal()) * rng.uniform(0.6, 1.0))


@dataclass(frozen=True)
class MismatchTemplate:
    stiffness_local: np.ndarray
    rest_x: np.ndarray
    rest_y: np.ndarray
    routing_radius: np.ndarray
    routing_angle: np.ndarray
    mass_local: np.ndarray
    friction_local: np.ndarray
    stiffness_global: float
    tendon_kp: float
    mass_global: float
    pull_gain: float
    slack: float
    hysteresis: float


def make_template(seed: int) -> MismatchTemplate:
    rng = np.random.default_rng(seed)
    return MismatchTemplate(
        stiffness_local=_smooth_profile(rng, NUM_SEGMENTS),
        rest_x=_smooth_profile(rng, NUM_SEGMENTS),
        rest_y=_smooth_profile(rng, NUM_SEGMENTS),
        routing_radius=_smooth_profile(rng, NUM_SEGMENTS + 1),
        routing_angle=_smooth_profile(rng, NUM_SEGMENTS + 1),
        mass_local=_smooth_profile(rng, NUM_SEGMENTS),
        friction_local=np.abs(_smooth_profile(rng, NUM_SEGMENTS)),
        stiffness_global=_signed_magnitude(rng),
        tendon_kp=_signed_magnitude(rng),
        mass_global=_signed_magnitude(rng),
        pull_gain=_signed_magnitude(rng),
        slack=float(rng.uniform(0.6, 1.0)),
        hysteresis=float(rng.uniform(0.6, 1.0)),
    )


class MismatchedMuJoCo(RotatingDiskMuJoCo):
    """A fixed virtual robot obtained by perturbing the nominal mjModel."""

    def __init__(
        self,
        timestep_s: float,
        level: MismatchLevel,
        template: MismatchTemplate,
    ) -> None:
        super().__init__(timestep_s)
        self.level = level
        self.template = template
        self.routing_radii_m = np.full(
            NUM_SEGMENTS + 1, TENDON_ROUTING_RADIUS_M, dtype=np.float64
        )
        self.routing_angle_offsets_deg = np.zeros(NUM_SEGMENTS + 1, dtype=np.float64)
        self._apply_fixed_hardware_mismatch()

    @staticmethod
    def _segment_from_joint_id(joint_id: int) -> int:
        # 4 sublinks/segment and 2 hinge axes/sublink -> 8 joints/segment.
        return joint_id // 8

    def _apply_fixed_hardware_mismatch(self) -> None:
        cfg = self.level
        tpl = self.template

        # Combine a robot-wide offset and a smooth segment-dependent offset.
        # The convex weights keep the requested maximum fraction bounded.
        stiffness_profile = 0.45 * tpl.stiffness_global + 0.55 * tpl.stiffness_local
        for joint_id in range(self.model.njnt):
            segment = self._segment_from_joint_id(joint_id)
            factor = 1.0 + cfg.joint_stiffness_max_fraction * stiffness_profile[segment]
            self.model.jnt_stiffness[joint_id] *= factor
            dof_id = int(self.model.jnt_dofadr[joint_id])
            self.model.dof_damping[dof_id] *= factor
            if cfg.max_joint_frictionloss_nm > 0.0:
                friction_scale = 0.35 + 0.65 * tpl.friction_local[segment]
                self.model.dof_frictionloss[dof_id] = (
                    cfg.max_joint_frictionloss_nm * friction_scale
                )

            qpos_id = int(self.model.jnt_qposadr[joint_id])
            axis_is_x = joint_id % 2 == 0
            rest_profile = tpl.rest_x if axis_is_x else tpl.rest_y
            total_segment_rest_rad = math.radians(
                cfg.max_segment_rest_bend_deg * rest_profile[segment]
            )
            self.model.qpos_spring[qpos_id] = total_segment_rest_rad / 4.0

        kp_factor = 1.0 + cfg.tendon_kp_max_fraction * tpl.tendon_kp
        self.model.actuator_gainprm[self.actuator_id, 0] *= kp_factor
        self.model.actuator_biasprm[self.actuator_id, 1] *= kp_factor

        # Mass is perturbed per segment.  Very small backbone bodies and the
        # disk attached to the final sublink receive the same segment factor.
        for body_id in range(1, self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if not name or not name.startswith("link_"):
                continue
            segment = int(name.split("_")[1]) - 1
            mass_profile = 0.45 * tpl.mass_global + 0.55 * tpl.mass_local[segment]
            factor = 1.0 + cfg.body_mass_max_fraction * mass_profile
            self.model.body_mass[body_id] *= factor
            self.model.body_inertia[body_id] *= factor

        radius_factor = 1.0 + cfg.routing_radius_max_fraction * tpl.routing_radius
        self.routing_radii_m = TENDON_ROUTING_RADIUS_M * radius_factor
        self.routing_radii_m[0] = TENDON_ROUTING_RADIUS_M
        self.routing_angle_offsets_deg = (
            cfg.max_routing_angle_offset_deg * tpl.routing_angle
        )
        self.routing_angle_offsets_deg[0] = 0.0

    def _set_disk_angles(self, angles_deg: np.ndarray) -> None:
        angles = np.concatenate([[0.0], np.asarray(angles_deg, dtype=np.float64)])
        angles = np.deg2rad(angles + self.routing_angle_offsets_deg)
        self.model.site_pos[self.route_ids, 0] = self.routing_radii_m * np.cos(angles)
        self.model.site_pos[self.route_ids, 1] = self.routing_radii_m * np.sin(angles)

    def _effective_pull(self, commanded_pull_m: float, approach_sign: int) -> float:
        cfg = self.level
        gain = 1.0 + cfg.max_pull_gain_fraction * self.template.pull_gain
        slack_m = 1.0e-3 * cfg.max_slack_mm * self.template.slack
        hysteresis_m = 1.0e-3 * cfg.max_hysteresis_mm * self.template.hysteresis
        value = gain * commanded_pull_m - slack_m - approach_sign * hysteresis_m
        return float(np.clip(value, 0.0, 0.05))

    def _ramp_and_settle(
        self,
        start_control: float,
        target_control: float,
        *,
        ramp_time_s: float,
        max_time_s: float,
        velocity_tolerance: float,
        stable_time_s: float,
    ) -> tuple[bool, int]:
        ramp_steps = max(1, int(round(ramp_time_s / self.timestep_s)))
        maximum_steps = max(ramp_steps + 1, int(round(max_time_s / self.timestep_s)))
        stable_steps_needed = max(1, int(round(stable_time_s / self.timestep_s)))
        stable_steps = 0
        converged = False
        for step in range(maximum_steps):
            if step < ramp_steps:
                fraction = (step + 1) / ramp_steps
                self.data.ctrl[self.actuator_id] = (
                    start_control + fraction * (target_control - start_control)
                )
            else:
                self.data.ctrl[self.actuator_id] = target_control
            mujoco.mj_step(self.model, self.data)
            if step >= ramp_steps:
                maximum_velocity = float(np.max(np.abs(self.data.qvel)))
                if maximum_velocity < velocity_tolerance:
                    stable_steps += 1
                    if stable_steps >= stable_steps_needed:
                        converged = True
                        break
                else:
                    stable_steps = 0
        return converged, step + 1

    def solve_mismatched(
        self,
        pull_m: float,
        angles_deg: np.ndarray,
        *,
        approach_sign: int,
        ramp_time_s: float,
        max_time_s: float,
        velocity_tolerance: float,
        stable_time_s: float,
    ) -> dict[str, np.ndarray | float | int | bool]:
        self._set_disk_angles(angles_deg)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        initial_length = float(self.data.ten_length[self.tendon_id])
        self.data.ctrl[self.actuator_id] = initial_length
        total_steps = 0
        preconditioned = False

        if approach_sign < 0 and self.level.use_bidirectional_approach:
            max_effective_pull = self._effective_pull(0.05, +1)
            precondition_target = REFERENCE_TENDON_LENGTH_M - max_effective_pull
            preconditioned, steps = self._ramp_and_settle(
                initial_length,
                precondition_target,
                ramp_time_s=ramp_time_s,
                max_time_s=max_time_s,
                velocity_tolerance=velocity_tolerance,
                stable_time_s=stable_time_s,
            )
            total_steps += steps
            start_control = precondition_target
        else:
            start_control = initial_length

        effective_pull = self._effective_pull(pull_m, approach_sign)
        target_length = REFERENCE_TENDON_LENGTH_M - effective_pull
        converged, steps = self._ramp_and_settle(
            start_control,
            target_length,
            ramp_time_s=ramp_time_s,
            max_time_s=max_time_s,
            velocity_tolerance=velocity_tolerance,
            stable_time_s=stable_time_s,
        )
        total_steps += steps

        mujoco.mj_forward(self.model, self.data)
        base_world = self.data.site_xpos[self.center_ids[0]].copy()
        world_positions = self.data.site_xpos[self.center_ids].copy() - base_world
        positions_cm = world_positions * np.asarray([100.0, 100.0, -100.0])
        tip_rotation = self.data.xmat[self.tip_body_id].reshape(3, 3)
        world_tip_direction = tip_rotation @ np.asarray([0.0, 0.0, -1.0])
        direction = world_tip_direction * np.asarray([1.0, 1.0, -1.0])
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        return {
            "positions_cm": positions_cm,
            "terminal_direction": direction,
            "converged": converged,
            "precondition_converged": preconditioned,
            "steps": total_steps,
            "simulated_time_s": total_steps * self.timestep_s,
            "max_abs_qvel": float(np.max(np.abs(self.data.qvel))),
            "effective_pull_m": effective_pull,
            "target_tendon_length_m": target_length,
            "final_tendon_length_m": float(self.data.ten_length[self.tendon_id]),
            "max_abs_joint_angle_rad": float(np.max(np.abs(self.data.qpos))),
        }

    def realized_parameters(self) -> dict:
        stiffness = np.asarray(self.model.jnt_stiffness)
        mass = np.asarray(self.model.body_mass)
        moving_mass = mass[mass > 0.0]
        return {
            "joint_stiffness_nm_per_rad": {
                "min": float(stiffness.min()),
                "mean": float(stiffness.mean()),
                "max": float(stiffness.max()),
            },
            "joint_frictionloss_nm": {
                "min": float(self.model.dof_frictionloss.min()),
                "mean": float(self.model.dof_frictionloss.mean()),
                "max": float(self.model.dof_frictionloss.max()),
            },
            "moving_body_mass_kg": {
                "min": float(moving_mass.min()),
                "mean": float(moving_mass.mean()),
                "max": float(moving_mass.max()),
            },
            "routing_radius_mm": {
                "min": float(1000.0 * self.routing_radii_m.min()),
                "mean": float(1000.0 * self.routing_radii_m.mean()),
                "max": float(1000.0 * self.routing_radii_m.max()),
            },
            "routing_angle_offset_deg": {
                "min": float(self.routing_angle_offsets_deg.min()),
                "mean": float(self.routing_angle_offsets_deg.mean()),
                "max": float(self.routing_angle_offsets_deg.max()),
            },
            "spring_reference_deg": {
                "min": float(np.rad2deg(self.model.qpos_spring).min()),
                "mean": float(np.rad2deg(self.model.qpos_spring).mean()),
                "max": float(np.rad2deg(self.model.qpos_spring).max()),
            },
            "tendon_position_kp_n_per_m": float(
                self.model.actuator_gainprm[self.actuator_id, 0]
            ),
        }


def distribution(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "min": float(values.min()),
    }


def angular_error_deg(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    dot = np.sum(first * second, axis=-1)
    return np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--command-seed", type=int, default=1004)
    parser.add_argument("--mismatch-seed", type=int, default=20261004)
    parser.add_argument("--timestep", type=float, default=0.0005)
    parser.add_argument("--ramp-time", type=float, default=0.6)
    parser.add_argument("--max-time", type=float, default=4.0)
    parser.add_argument("--stable-time", type=float, default=0.10)
    parser.add_argument("--velocity-tolerance", type=float, default=2.0e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    row_indices, sample_ids, pulls, angles = select_test_commands(
        args.csv, args.split, args.num_samples, args.command_seed
    )
    common_solve = {
        "ramp_time_s": args.ramp_time,
        "max_time_s": args.max_time,
        "velocity_tolerance": args.velocity_tolerance,
        "stable_time_s": args.stable_time,
    }

    nominal = RotatingDiskMuJoCo(args.timestep)
    nominal_positions = np.empty((args.num_samples, NUM_SEGMENTS + 1, 3))
    nominal_directions = np.empty((args.num_samples, 3))
    nominal_converged = np.zeros(args.num_samples, dtype=bool)
    print(f"[D0] nominal model: {args.num_samples} paired commands", flush=True)
    started = time.perf_counter()
    for index, (pull, disk_angles) in enumerate(zip(pulls, angles)):
        result = nominal.solve(float(pull), disk_angles, **common_solve)
        nominal_positions[index] = result["positions_cm"]
        nominal_directions[index] = result["terminal_direction"]
        nominal_converged[index] = bool(result["converged"])
        if index == 0 or (index + 1) % 10 == 0:
            print(f"  D0 {index + 1:2d}/{args.num_samples}", flush=True)

    template = make_template(args.mismatch_seed)
    actual_positions = np.empty(
        (len(LEVELS), args.num_samples, NUM_SEGMENTS + 1, 3), dtype=np.float64
    )
    actual_directions = np.empty((len(LEVELS), args.num_samples, 3), dtype=np.float64)
    converged = np.zeros((len(LEVELS), args.num_samples), dtype=bool)
    effective_pulls = np.empty((len(LEVELS), args.num_samples), dtype=np.float64)
    approach_signs = np.ones((len(LEVELS), args.num_samples), dtype=np.int8)
    level_reports: dict[str, dict] = {}

    for level_index, level in enumerate(LEVELS):
        simulator = MismatchedMuJoCo(args.timestep, level, template)
        print(f"[{level.name}] mismatched model: {args.num_samples} commands", flush=True)
        level_start = time.perf_counter()
        for index, (pull, disk_angles) in enumerate(zip(pulls, angles)):
            approach_sign = -1 if level.use_bidirectional_approach and index % 2 else +1
            approach_signs[level_index, index] = approach_sign
            result = simulator.solve_mismatched(
                float(pull),
                disk_angles,
                approach_sign=approach_sign,
                **common_solve,
            )
            actual_positions[level_index, index] = result["positions_cm"]
            actual_directions[level_index, index] = result["terminal_direction"]
            converged[level_index, index] = bool(result["converged"])
            effective_pulls[level_index, index] = float(result["effective_pull_m"])
            if index == 0 or (index + 1) % 10 == 0:
                print(
                    f"  {level.name} {index + 1:2d}/{args.num_samples}, "
                    f"approach={'decrease' if approach_sign < 0 else 'increase'}",
                    flush=True,
                )

        tip_position_error_mm = 10.0 * np.linalg.norm(
            actual_positions[level_index, :, -1] - nominal_positions[:, -1], axis=1
        )
        tip_direction_error_deg = angular_error_deg(
            actual_directions[level_index], nominal_directions
        )
        all_disk_error_mm = 10.0 * np.linalg.norm(
            actual_positions[level_index] - nominal_positions, axis=2
        )
        level_reports[level.name] = {
            "configured_mismatch": asdict(level),
            "realized_hardware_parameters": simulator.realized_parameters(),
            "quality": {
                "converged_count": int(converged[level_index].sum()),
                "converged_fraction": float(converged[level_index].mean()),
            },
            "nominal_vs_actual": {
                "terminal_position_error_mm": distribution(tip_position_error_mm),
                "terminal_direction_error_deg": distribution(tip_direction_error_deg),
                "all_disk_position_error_mm": distribution(all_disk_error_mm.reshape(-1)),
            },
            "runtime_seconds": float(time.perf_counter() - level_start),
        }
        pos = level_reports[level.name]["nominal_vs_actual"]["terminal_position_error_mm"]
        ori = level_reports[level.name]["nominal_vs_actual"]["terminal_direction_error_deg"]
        print(
            f"  {level.name} result: position mean/P90/max="
            f"{pos['mean']:.2f}/{pos['p90']:.2f}/{pos['max']:.2f} mm; "
            f"direction mean/P90/max={ori['mean']:.2f}/{ori['p90']:.2f}/"
            f"{ori['max']:.2f} deg",
            flush=True,
        )

    total_runtime = time.perf_counter() - started
    arrays_path = args.output_dir / "mujoco_mismatch_d1_d4_50.npz"
    report_path = args.output_dir / "mujoco_mismatch_d1_d4_50.json"
    np.savez_compressed(
        arrays_path,
        row_indices=row_indices,
        sample_ids=sample_ids,
        pulls_m=pulls,
        angles_deg=angles,
        nominal_positions_cm=nominal_positions,
        nominal_terminal_directions=nominal_directions,
        nominal_converged=nominal_converged,
        level_names=np.asarray([level.name for level in LEVELS]),
        actual_positions_cm=actual_positions,
        actual_terminal_directions=actual_directions,
        converged=converged,
        effective_pulls_m=effective_pulls,
        approach_signs=approach_signs,
    )
    report = {
        "protocol": {
            "purpose": "forward-only nominal-versus-mismatched MuJoCo comparison",
            "neural_or_state_estimation_models_used": False,
            "sensor_noise_added": False,
            "num_commands_per_level": int(args.num_samples),
            "paired_commands_across_levels": True,
            "command_seed": int(args.command_seed),
            "mismatch_seed": int(args.mismatch_seed),
            "simulator": f"MuJoCo {mujoco.__version__}",
            "timestep_s": float(args.timestep),
            "ramp_time_s": float(args.ramp_time),
            "max_time_s": float(args.max_time),
            "stable_time_s": float(args.stable_time),
            "velocity_tolerance": float(args.velocity_tolerance),
            "comparison": (
                "same command under D0 nominal hardware and a fixed D1--D4 "
                "virtual-hardware realization"
            ),
        },
        "nominal_quality": {
            "converged_count": int(nominal_converged.sum()),
            "converged_fraction": float(nominal_converged.mean()),
        },
        "levels": level_reports,
        "runtime_seconds": float(total_runtime),
        "files": {"arrays": str(arrays_path.resolve())},
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {arrays_path}", flush=True)
    print(f"Saved {report_path}", flush=True)
    print(f"Total runtime: {total_runtime:.2f} s", flush=True)


if __name__ == "__main__":
    main()
