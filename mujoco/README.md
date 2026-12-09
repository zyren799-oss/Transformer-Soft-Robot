# MuJoCo temporal training dataset

## PCS Calibration Transfer

The standard static `evaluate_0429_physics.py` entry point now defaults to
the complete PCS profile, including axial torsion, corrected pulls, tendon
EA, and output rotation. Use `--nominal` for the original model. This change
does not affect the archived simulator or the temporal dataset generator.

```powershell
uv run --offline --python 3.12 --with "mujoco==3.14.0" --with torch --with scipy python -B mujoco/evaluate_0429_physics.py --output output/mujoco_0429_default_recheck
```

The [0429 transfer report](../output/mujoco_vs_calibrated_pcs_0429/report.json)
preserves the complete source PCS profile and its SHA-256. It compares the
original MuJoCo model, parameter transfer with the original bending-only
joints, and transfer with added axial torsion springs. Nothing is refit in
MuJoCo. The full-data profile was fit on 0429; the held-out replay instead
uses the PCS profile fit on the other five routing groups for each case.

Over 35 captures, mean ten-disk error is 13.38 mm for original MuJoCo and
7.89 mm for held-out torsion transfer. Tip error is 30.53 vs. 18.84 mm.
The matched calibrated PCS replay scores 8.22 mm over ten disks and
19.94 mm at the tip on the same held-out groups. The two simulations
differ directly by 1.35 mm over ten disks and 2.63 mm at the tip on average.
All 35 cases converged. The parallel routing group worsens from 13.65 to
16.62 mm after transfer.

```powershell
uv run --offline --python 3.12 --with "mujoco==3.14.0" --with torch --with scipy --with numba python -B mujoco/transfer_pcs_0429.py --output output/mujoco_pcs_transfer_0429_recheck
```

## Temporal Dataset

`random_offset_100k/trajectories.npz` stores continuous MuJoCo motion,
independently of the static PCS data in `../energy_elastic_pcs/`. The
dataset directory name denotes the 100k-scale target count, not a random
offset pull schedule. Four full trajectories per fixed angle vector use
10 or 25 mm/s and reverse at 25 or 30 mm. Each trajectory starts from
10 mm, passes 20 mm during pull and release, and ends at 10 mm. Angle
vectors are sampled uniformly and independently in `[-180, 180]` degrees.

Raw observations are stored every 0.01 s. Training targets are taken
every 0.1 s, plus the two exact arrivals at 20 mm. Targets on the same
trajectory are correlated. Splits are fixed and disjoint by angle vector;
they do not hold out whole command protocols. `metadata.json` gives
actual counts and simulator settings. This is nominal simulation, not
hardware measurements or evidence of persistent physical hysteresis.

The archive is packed by trajectory. `trajectory_offsets` indexes raw
frames; `target_offsets` indexes trajectory-local `target_local_indices`.
`trajectory_routing` maps each trajectory to `angles_deg` and
`split_by_routing` (`0`: train, `1`: validation, `2`: test).
`positions_mm` is `[frame, 11, 3]` in the base frame (+Z down).
Disk 1 is the fixed base, disks 2–10 are shape labels, and disk 11 and
`tip_axis` provide the observed endpoint pose. `max_abs_qvel_rad_s` is
a simulation diagnostic, not a model input.

Generate and verify from the project root:

```powershell
uv run --no-project --python 3.12 --with "mujoco==3.14.0" python mujoco/generate_dataset.py
uv run --no-project --python 3.12 --with numpy python mujoco/verify_dataset.py
```

Train the 1.5 s Transformer comparison model using the fixed split:

```powershell
uv run --no-project --python 3.12 --with torch --with scipy python experiments/ablations/continuous/train_temporal_pilot.py --data-root mujoco/random_offset_100k --split routing --matched-command --query-study --model transformer_long --epochs 35 --output output/mujoco_100k_transformer
```

Omit `--model transformer_long` to run the matched comparison models as
well. Create a new output directory for each run.

## Matched-command history probe

```powershell
uv run --no-project --python 3.12 --with "mujoco==3.14.0" python -B mujoco/probe_matched_suffix.py --output output/mujoco_matched_suffix_repro
```

The direct and reversal branches start at the same 10 mm equilibrium.
They reach 17 mm at the same elapsed time, then follow identical sampled
commands to 20 mm and during a 2 s hold. The default probe uses 12 angle
vectors, three speeds and two reversal peaks (72 pairs, 144 trajectories).
`report.json` contains trajectory-pair metrics at 17 mm, 20 mm, and
several hold times. `trajectories.npz` stores the raw trajectories; the
two adjacent entries of each pair have the same routing and speed/peak.
This is a diagnostic dataset, not a train/test benchmark. The tip
matching thresholds in the report are sensitivity checks, not measured
hardware tolerances.

Before making a larger training set, repeat each branch on hardware
with synchronized command timestamps, measured tip XYZ and axis, and
intermediate-disk XYZ labels. Alternate branch order and use the same
starting condition for each run. Start with fixed angle vectors and a
speed in the robot's verified operating range. Compare within-branch
repeatability to between-branch differences, and check the tip-match
criterion using measured repeatability. Keep moving and held snapshots
separate. See `experiments/ablations/continuous/analyze_matched_pull.py` for the repeated
branch snapshot CSV format (`up` and `down` can label the two protocols).

If a useful repeatable signal survives, collect more independent angle
vectors and motion protocols rather than oversampling nearby frames.
On held-out angle vectors and protocols, compare current-only,
history MLP and history Transformer with the same observed inputs
and causal time windows. Train against the nine middle-disk coordinates
or their residuals from the same common prior. Use 0429 as a separate
static check, not as a substitute for a timestamped dynamic test.

## Per-disk attention benchmark

Run from the project root. These runs reuse the original packed routing split.

```powershell
uv run --no-project --python 3.12 --with torch --with scipy python -B experiments/ablations/continuous/train_temporal_pilot.py --data-root mujoco/random_offset_100k --split routing --matched-command --disk-study --epochs 18 --batch-size 512 --output output/mujoco_100k_disk_study
uv run --no-project --python 3.12 --with torch --with scipy python -B experiments/ablations/continuous/train_temporal_pilot.py --data-root mujoco/random_offset_100k --split routing --matched-command --disk-study --model disk_spatial_current --epochs 18 --batch-size 512 --output output/mujoco_100k_disk_spatial
uv run --no-project --python 3.12 --with torch --with scipy python -B experiments/ablations/continuous/train_temporal_pilot.py --data-root mujoco/random_offset_100k --split routing --matched-command --disk-study --history-residual-base output/mujoco_100k_disk_study/disk_mlp_current.pt --epochs 18 --batch-size 512 --output output/mujoco_100k_disk_residual
```

For a rerun, use new output directories and point the residual run to the
current-only checkpoint from the first run. All history models receive the
same causal observations and command features. The current-only per-disk
MLP receives no history-derived command features. The residual study freezes
that same current-only model for both history mixers and includes the
unmodified base as an epoch-zero validation candidate.

Seed 42, test mean position error over the nine intermediate disks:

| Setup | MLP (mm) | Attention (mm) |
|---|---:|---:|
| Current only, per-disk | 2.9033 | 3.2556 (spatial) |
| History, per-disk | 3.2012 | 2.9356 (temporal) |
| History residual on frozen current-only base | 2.8324 | 2.8326 (temporal) |

The temporal attention residual has 60,438 total parameters versus 77,190
for the MLP residual. Its paired mean difference versus the MLP residual is
+0.0003 mm (95% routing bootstrap interval: -0.0149 to +0.0150 mm).
This is exploratory, on the same offline simulation split, with one seed.
The split holds out angle vectors, not motion protocols; there is no
hardware or runtime claim. Reports include the full error metrics,
including reversal subsets, and saved predictions for matched comparisons.

### Matched parameter budget

```powershell
uv run --no-project --python 3.12 --with torch --with scipy python -B experiments/ablations/continuous/train_temporal_pilot.py --data-root mujoco/random_offset_100k --split routing --matched-command --disk-study --history-residual-base output/mujoco_100k_disk_study/disk_mlp_current.pt --residual-mlp-width 41 --epochs 8 --batch-size 512 --output output/mujoco_100k_disk_budget
```

Width 41 matches the trainable residual parameter budget (33,340 MLP vs
33,363 attention). On the same split and seed, the MLP scored 2.8430 mm
and attention scored 2.8326 mm. The paired difference was -0.0104 mm
(95% routing bootstrap interval: -0.0389 to +0.0179 mm). The original
width-96 MLP remains a separate, stronger reference (2.8324 mm).
This is a numerical lead at matched budget, not a demonstrated general
accuracy advantage.
