#!/usr/bin/env python3
"""Generate an independent MuJoCo validation set for Report 1.

The model is a ten-segment elastic backbone with four rigid sublinks per
segment, eleven disk centers, and one continuous spatial tendon.  The ten
commanded disk angles rotate the tendon routing hole at disks 2--11; they are
not joint-angle commands.  This matches the actuation semantics of the
historical chain-rule model while keeping the MuJoCo rigid-link/elastic-joint
dynamics independent from that solver.

Run this script with the Python environment installed by OpenCR-MuJoCo.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data/simulation/static_100k_complete.csv"
DEFAULT_SPLIT = (
    PROJECT_ROOT
    / "models/compact_0930_d192_l6_ff576_unfiltered/split_indices.npz"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports/report1_mujoco_validation.npz"
DEFAULT_REPORT = PROJECT_ROOT / "reports/report1_mujoco_validation.json"

NUM_SEGMENTS = 10
SEGMENT_LENGTH_M = 0.027
SUBLINKS_PER_SEGMENT = 4
SUBLINK_LENGTH_M = SEGMENT_LENGTH_M / SUBLINKS_PER_SEGMENT
YOUNG_MODULUS_PA = 80.0e9
BACKBONE_RADIUS_M = 0.0006
POISSON_RATIO = 0.30
TENDON_ROUTING_RADIUS_M = 0.008
TENDON_YOUNG_MODULUS_PA = 1.5e9
TENDON_DIAMETER_M = 0.00045
DISK_MASS_KG = 0.002
REFERENCE_TENDON_LENGTH_M = NUM_SEGMENTS * SEGMENT_LENGTH_M


def physical_parameters() -> dict[str, float | int]:
    area_moment = math.pi * BACKBONE_RADIUS_M**4 / 4.0
    segment_bend_stiffness = (
        YOUNG_MODULUS_PA * area_moment / SEGMENT_LENGTH_M
    )
    # The sublink springs act in series.  Multiplying by their count preserves
    # the intended EI/L compliance over each complete 27-mm segment.
    joint_bend_stiffness = SUBLINKS_PER_SEGMENT * segment_bend_stiffness
    tendon_area = math.pi * TENDON_DIAMETER_M**2 / 4.0
    tendon_stiffness = (
        TENDON_YOUNG_MODULUS_PA * tendon_area / REFERENCE_TENDON_LENGTH_M
    )
    return {
        "num_segments": NUM_SEGMENTS,
        "segment_length_m": SEGMENT_LENGTH_M,
        "sublinks_per_segment": SUBLINKS_PER_SEGMENT,
        "sublink_length_m": SUBLINK_LENGTH_M,
        "young_modulus_pa": YOUNG_MODULUS_PA,
        "backbone_radius_m": BACKBONE_RADIUS_M,
        "poisson_ratio": POISSON_RATIO,
        "segment_bending_stiffness_nm_per_rad": segment_bend_stiffness,
        "joint_bending_stiffness_nm_per_rad": joint_bend_stiffness,
        "tendon_routing_radius_m": TENDON_ROUTING_RADIUS_M,
        "tendon_young_modulus_pa": TENDON_YOUNG_MODULUS_PA,
        "tendon_diameter_m": TENDON_DIAMETER_M,
        "tendon_position_servo_kp_n_per_m": tendon_stiffness,
        "moving_disk_mass_kg": DISK_MASS_KG,
        "reference_tendon_length_m": REFERENCE_TENDON_LENGTH_M,
    }


def make_model_xml(timestep_s: float) -> str:
    parameters = physical_parameters()
    stiffness = parameters["joint_bending_stiffness_nm_per_rad"]
    tendon_kp = parameters["tendon_position_servo_kp_n_per_m"]
    # A modest damping ratio suppresses ringing without altering the static
    # equilibrium.  The small armature improves conditioning of the light disks.
    joint_damping = 0.035 * float(stiffness)

    lines = [
        '<mujoco model="rotating_disk_continuum_robot">',
        '  <compiler angle="radian" autolimits="true"/>',
        (
            f'  <option timestep="{timestep_s:.9g}" gravity="0 0 -9.81" '
            'integrator="implicitfast" solver="Newton" iterations="80" '
            'tolerance="1e-10"/>'
        ),
        '  <size njmax="200" nconmax="20"/>',
        '  <default>',
        (
            f'    <joint type="hinge" limited="true" range="-0.6 0.6" '
            f'stiffness="{stiffness:.12g}" damping="{joint_damping:.12g}" '
            'armature="1e-6"/>'
        ),
        '    <geom contype="0" conaffinity="0" friction="0 0 0"/>',
        '    <site size="0.0012" rgba="0.2 0.5 0.8 0.35"/>',
        '  </default>',
        '  <worldbody>',
        '    <body name="base" pos="0 0 0.30">',
        '      <geom name="base_disk" type="cylinder" size="0.012 0.001" '
        'rgba="0.20 0.24 0.28 1" mass="0"/>',
        '      <site name="disk_center_0" pos="0 0 0" rgba="0 0 0 0"/>',
        (
            f'      <site name="route_0" pos="{TENDON_ROUTING_RADIUS_M:.9g} '
            '0 0" rgba="0.85 0.18 0.12 0.8"/>'
        ),
    ]
    indentation = "      "
    global_link = 0
    for segment in range(1, NUM_SEGMENTS + 1):
        for sublink in range(1, SUBLINKS_PER_SEGMENT + 1):
            global_link += 1
            body_position = (
                "0 0 0"
                if global_link == 1
                else f"0 0 -{SUBLINK_LENGTH_M:.9g}"
            )
            lines.extend(
                [
                    (
                        f'{indentation}<body name="link_{segment}_{sublink}" '
                        f'pos="{body_position}">'
                    ),
                    (
                        f'{indentation}  <joint name="joint_{segment}_{sublink}_x" '
                        'axis="1 0 0"/>'
                    ),
                    (
                        f'{indentation}  <joint name="joint_{segment}_{sublink}_y" '
                        'axis="0 1 0"/>'
                    ),
                    (
                        f'{indentation}  <geom name="backbone_{segment}_{sublink}" '
                        f'type="capsule" fromto="0 0 0 0 0 -{SUBLINK_LENGTH_M:.9g}" '
                        f'size="{BACKBONE_RADIUS_M:.9g}" '
                        'rgba="0.28 0.32 0.36 1" mass="0.00000025"/>'
                    ),
                ]
            )
            if sublink == SUBLINKS_PER_SEGMENT:
                lines.extend(
                    [
                        (
                            f'{indentation}  <geom name="disk_{segment}" '
                            f'type="cylinder" pos="0 0 -{SUBLINK_LENGTH_M:.9g}" '
                            f'size="0.012 0.001" rgba="0.42 0.47 0.52 1" '
                            f'mass="{DISK_MASS_KG:.9g}"/>'
                        ),
                        (
                            f'{indentation}  <site name="disk_center_{segment}" '
                            f'pos="0 0 -{SUBLINK_LENGTH_M:.9g}" '
                            'rgba="0 0 0 0"/>'
                        ),
                        (
                            f'{indentation}  <site name="route_{segment}" '
                            f'pos="{TENDON_ROUTING_RADIUS_M:.9g} 0 '
                            f'-{SUBLINK_LENGTH_M:.9g}" '
                            'rgba="0.85 0.18 0.12 0.8"/>'
                        ),
                    ]
                )
            indentation += "  "
    for _ in range(NUM_SEGMENTS * SUBLINKS_PER_SEGMENT, 0, -1):
        indentation = indentation[:-2]
        lines.append(f"{indentation}</body>")
    lines.extend(
        [
            '    </body>',
            '  </worldbody>',
            '  <tendon>',
            '    <spatial name="drive_tendon" width="0.0005" '
            'rgba="0.85 0.18 0.12 0.85">',
        ]
    )
    for disk in range(NUM_SEGMENTS + 1):
        lines.append(f'      <site site="route_{disk}"/>')
    lines.extend(
        [
            '    </spatial>',
            '  </tendon>',
            '  <actuator>',
            (
                f'    <position name="tendon_length" tendon="drive_tendon" '
                f'kp="{tendon_kp:.12g}" ctrllimited="true" '
                'ctrlrange="0.20 0.30" forcelimited="true" '
                'forcerange="-80 0"/>'
            ),
            '  </actuator>',
            '</mujoco>',
        ]
    )
    return "\n".join(lines)


class RotatingDiskMuJoCo:
    def __init__(self, timestep_s: float) -> None:
        self.timestep_s = float(timestep_s)
        self.model = mujoco.MjModel.from_xml_string(make_model_xml(timestep_s))
        self.data = mujoco.MjData(self.model)
        self.route_ids = np.asarray(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"route_{i}")
                for i in range(NUM_SEGMENTS + 1)
            ],
            dtype=np.int32,
        )
        self.center_ids = np.asarray(
            [
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_SITE, f"disk_center_{i}"
                )
                for i in range(NUM_SEGMENTS + 1)
            ],
            dtype=np.int32,
        )
        self.tip_body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"link_{NUM_SEGMENTS}_{SUBLINKS_PER_SEGMENT}",
        )
        self.actuator_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "tendon_length"
        )
        self.tendon_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_TENDON, "drive_tendon"
        )

    def _set_disk_angles(self, angles_deg: np.ndarray) -> None:
        angles = np.concatenate([[0.0], np.deg2rad(angles_deg)])
        self.model.site_pos[self.route_ids, 0] = (
            TENDON_ROUTING_RADIUS_M * np.cos(angles)
        )
        self.model.site_pos[self.route_ids, 1] = (
            TENDON_ROUTING_RADIUS_M * np.sin(angles)
        )

    def solve(
        self,
        pull_m: float,
        angles_deg: np.ndarray,
        *,
        ramp_time_s: float,
        max_time_s: float,
        velocity_tolerance: float,
        stable_time_s: float,
    ) -> dict[str, np.ndarray | float | int | bool]:
        if not 0.0 <= pull_m <= 0.05:
            raise ValueError(f"pull must be in [0, 0.05] m, got {pull_m}")
        angles_deg = np.asarray(angles_deg, dtype=np.float64)
        if angles_deg.shape != (NUM_SEGMENTS,):
            raise ValueError(f"angles must have shape ({NUM_SEGMENTS},)")

        self._set_disk_angles(angles_deg)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        initial_tendon_length = float(self.data.ten_length[self.tendon_id])
        target_length = REFERENCE_TENDON_LENGTH_M - float(pull_m)
        self.data.ctrl[self.actuator_id] = initial_tendon_length

        ramp_steps = max(1, int(round(ramp_time_s / self.timestep_s)))
        maximum_steps = max(ramp_steps + 1, int(round(max_time_s / self.timestep_s)))
        stable_steps_needed = max(1, int(round(stable_time_s / self.timestep_s)))
        stable_steps = 0
        converged = False
        for step in range(maximum_steps):
            if step < ramp_steps:
                fraction = (step + 1) / ramp_steps
                self.data.ctrl[self.actuator_id] = (
                    initial_tendon_length
                    + fraction * (target_length - initial_tendon_length)
                )
            else:
                self.data.ctrl[self.actuator_id] = target_length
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

        mujoco.mj_forward(self.model, self.data)
        base_world = self.data.site_xpos[self.center_ids[0]].copy()
        world_positions = self.data.site_xpos[self.center_ids].copy() - base_world
        # Publication/data frame: straight arm points along +z (downward).
        positions_cm = world_positions * np.asarray([100.0, 100.0, -100.0])
        tip_rotation = self.data.xmat[self.tip_body_id].reshape(3, 3)
        world_tip_direction = tip_rotation @ np.asarray([0.0, 0.0, -1.0])
        direction = world_tip_direction * np.asarray([1.0, 1.0, -1.0])
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        actuator_force = float(self.data.actuator_force[self.actuator_id])
        return {
            "positions_cm": positions_cm,
            "terminal_direction": direction,
            "converged": converged,
            "steps": step + 1,
            "simulated_time_s": float((step + 1) * self.timestep_s),
            "max_abs_qvel": float(np.max(np.abs(self.data.qvel))),
            "initial_tendon_length_m": initial_tendon_length,
            "target_tendon_length_m": target_length,
            "final_tendon_length_m": float(self.data.ten_length[self.tendon_id]),
            "tendon_force_n": -actuator_force,
            "max_abs_joint_angle_rad": float(np.max(np.abs(self.data.qpos))),
        }


def read_commands(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.genfromtxt(
        csv_path,
        delimiter=",",
        skip_header=1,
        usecols=tuple(range(12)),
        dtype=np.float64,
    )
    return values[:, 0].astype(np.int64), values[:, 1], values[:, 2:12]


def select_test_commands(
    csv_path: Path,
    split_path: Path,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sample_ids, pulls, angles = read_commands(csv_path)
    split = np.load(split_path)
    test_indices = np.asarray(split["test"], dtype=np.int64)
    if count > len(test_indices):
        raise ValueError(f"requested {count} samples from {len(test_indices)} test rows")
    rng = np.random.default_rng(seed)
    # Stratify the independent commands by tendon pull so all actuation levels
    # are represented without selecting on any model output.
    order = test_indices[np.argsort(pulls[test_indices])]
    bins = np.array_split(order, count)
    selected = np.asarray([rng.choice(group) for group in bins], dtype=np.int64)
    rng.shuffle(selected)
    return selected, sample_ids[selected], pulls[selected], angles[selected]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=930)
    parser.add_argument("--timestep", type=float, default=0.0005)
    parser.add_argument("--ramp-time", type=float, default=0.6)
    parser.add_argument("--max-time", type=float, default=4.0)
    parser.add_argument("--stable-time", type=float, default=0.10)
    parser.add_argument("--velocity-tolerance", type=float, default=2.0e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row_indices, sample_ids, pulls, angles = select_test_commands(
        args.csv, args.split, args.num_samples, args.seed
    )
    simulator = RotatingDiskMuJoCo(args.timestep)
    positions = np.empty((args.num_samples, NUM_SEGMENTS + 1, 3), dtype=np.float64)
    directions = np.empty((args.num_samples, 3), dtype=np.float64)
    converged = np.empty(args.num_samples, dtype=bool)
    steps = np.empty(args.num_samples, dtype=np.int32)
    simulated_time = np.empty(args.num_samples, dtype=np.float64)
    maximum_velocity = np.empty(args.num_samples, dtype=np.float64)
    tendon_lengths = np.empty((args.num_samples, 3), dtype=np.float64)
    tendon_force = np.empty(args.num_samples, dtype=np.float64)
    maximum_angle = np.empty(args.num_samples, dtype=np.float64)

    started = time.perf_counter()
    for index, (pull, disk_angles) in enumerate(zip(pulls, angles), start=1):
        result = simulator.solve(
            float(pull),
            disk_angles,
            ramp_time_s=args.ramp_time,
            max_time_s=args.max_time,
            velocity_tolerance=args.velocity_tolerance,
            stable_time_s=args.stable_time,
        )
        slot = index - 1
        positions[slot] = result["positions_cm"]
        directions[slot] = result["terminal_direction"]
        converged[slot] = result["converged"]
        steps[slot] = result["steps"]
        simulated_time[slot] = result["simulated_time_s"]
        maximum_velocity[slot] = result["max_abs_qvel"]
        tendon_lengths[slot] = (
            result["initial_tendon_length_m"],
            result["target_tendon_length_m"],
            result["final_tendon_length_m"],
        )
        tendon_force[slot] = result["tendon_force_n"]
        maximum_angle[slot] = result["max_abs_joint_angle_rad"]
        if index == 1 or index % max(1, args.num_samples // 20) == 0:
            print(
                f"{index:4d}/{args.num_samples}: pull={100*pull:5.2f} cm, "
                f"converged={bool(converged[slot])}, "
                f"t={simulated_time[slot]:.3f} s, "
                f"|qdot|max={maximum_velocity[slot]:.2e}",
                flush=True,
            )
    wall_time = time.perf_counter() - started

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        row_indices=row_indices,
        sample_ids=sample_ids,
        pulls_m=pulls,
        angles_deg=angles,
        positions_cm=positions,
        terminal_directions=directions,
        converged=converged,
        steps=steps,
        simulated_time_s=simulated_time,
        max_abs_qvel=maximum_velocity,
        tendon_lengths_m=tendon_lengths,
        tendon_force_n=tendon_force,
        max_abs_joint_angle_rad=maximum_angle,
    )
    report = {
        "protocol": {
            "simulator": f"MuJoCo {mujoco.__version__}",
            "model": (
                "ten-segment elastic backbone, four sublinks per segment, "
                "with a continuous spatial tendon"
            ),
            "independence": (
                "MuJoCo rigid-link dynamics; no Cosserat labels are used as truth"
            ),
            "command_source": "Report 1 held-out split, selected before simulation",
            "num_samples": int(args.num_samples),
            "seed": int(args.seed),
            "timestep_s": float(args.timestep),
            "ramp_time_s": float(args.ramp_time),
            "max_time_s": float(args.max_time),
            "stable_time_s": float(args.stable_time),
            "velocity_tolerance": float(args.velocity_tolerance),
            "coordinate_frame": "base at origin, +z vertically downward",
        },
        "physical_parameters": physical_parameters(),
        "quality": {
            "converged_count": int(np.count_nonzero(converged)),
            "converged_fraction": float(np.mean(converged)),
            "max_final_abs_qvel": float(np.max(maximum_velocity)),
            "max_abs_joint_angle_rad": float(np.max(maximum_angle)),
            "joint_limit_rad": 0.6,
            "joint_limit_hit": bool(np.any(maximum_angle >= 0.599)),
            "tendon_force_n": {
                "min": float(np.min(tendon_force)),
                "mean": float(np.mean(tendon_force)),
                "max": float(np.max(tendon_force)),
            },
        },
        "runtime": {
            "wall_seconds": float(wall_time),
            "mean_wall_ms_per_case": float(1000.0 * wall_time / args.num_samples),
        },
        "files": {"arrays": str(args.output.resolve())},
    }
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")
    print(f"Saved {args.report}")
    print(json.dumps(report["quality"], indent=2))


if __name__ == "__main__":
    main()
