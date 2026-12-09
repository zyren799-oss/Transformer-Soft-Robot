# MuJoCo trajectory pilot

`trajectories.csv` contains time-ordered trajectories, sampled every 10 ms
from the existing nominal MuJoCo arm (0.5 ms integrator step). Each trajectory
starts from a settled 10 mm pull, then runs without another reset. Disk angles
stay fixed. The sweep uses three routings, three pull speeds (5, 10, 25 mm/s),
two reversal points (25 and 30 mm), and either zero or two seconds of dwell on
each of the two visits to 20 mm. Angles follow the 1003 model convention.

Use pull and disk-angle history through the current frame, plus current
`tip_*` measurements, as model inputs. Score on the current `disk2` through
`disk10` centers. `disk1` is the fixed base; `disk11` duplicates the tip
position. IDs, phase labels and simulated joint speed are bookkeeping or
diagnostics, not model inputs. Coordinates are in the robot base frame, in mm.

`matched_20mm.csv` compares the two arrivals at 20 mm and, where applicable,
the ends of the two dwell periods. Use the recorded velocity to check how
close each dwell endpoint is to equilibrium. Differences in this nominal
model are not evidence of physical tendon friction or hardware hysteresis.
`metadata.json` records settings. This is a pilot, not a training benchmark;
split by whole trajectory before creating overlapping history windows.

## Check whether branch differences persist

```powershell
uv run --no-project --python 3.12 --with numpy python experiments/ablations/continuous/analyze_matched_pull.py --pilot --output output/matched_pull_pilot.json
```

The script recomputes the shape and tip differences from the matched raw
frames. The hardware mode (`--hardware-csv PATH` instead of `--pilot`) compares
up vs. down within each cycle and compares repeated captures within each
direction. It reports descriptive distances, not a significance test.

For the first hardware trial, keep the ten disk angles fixed and use the
same speed and dwell on both visits. Record the arrival at 20 mm from 15 mm
and from 25 mm, and record another snapshot after the same dwell on each
visit. Verify settling and log timestamps, actual commands, fixed angles,
cycle IDs and directions. Repeat at least five complete cycles with a common
reset procedure; keep this pilot out of training. The full downstream history
test needs the command and tip-pose sequence, not just the endpoint snapshots.
The 0429 archive has no verified opposite-direction repeat at a fixed pull.

The input CSV has `routing`, `cycle_id`, `direction` (`up`/`down`),
`snapshot` (`arrival`/`hold_end`), `pull_mm`, and the same `disk2` through
`disk10` XYZ, `tip_*_mm` and `tip_axis_*` column names as `trajectories.csv`.
Use the same base coordinate frame and nominal target pull in every paired
row. A routing label must represent one fixed angle vector and one acquisition
protocol. Compare between-branch distances with same-branch repeat distances;
also inspect the tip differences before attributing any prediction gain to
history beyond what the current tip already tells the model.

From the archive root, regenerate with:

```powershell
uv run --no-project --python 3.12 --with "mujoco==3.14.0" python experiments/ablations/continuous/generate_trajectories.py
```

## Temporal training pilot

Run from the workspace root, using empty output directories:

```powershell
foreach ($fold in 0..2) {
    uv run --no-project --python 3.12 --with torch --with scipy python experiments/ablations/continuous/train_temporal_pilot.py --fold $fold --output "output/mujoco_temporal_pilot_repro_$fold"
}
```

The 36 trajectories are grouped by routing, speed and peak pull before
splitting. Both dwell variants stay together. Each fold trains on 12
trajectories, validates on 12 and tests on 12. All three routings appear
in every split. This tests held-out protocol combinations, not entirely
new routings or hardware. Each model predicts the correction to the frozen
1003 shape at the current frame. It sees no future observations or past
middle-disk labels. Compare current-only, 0.3 s and 1.5 s windows with
0.1 s sampling. The 1.5 s window does not necessarily cover the last
reversal. The kinematic MLP instead gets current observations plus causal
command features: speed, direction, reversal age and flag, and running
maximum pull.

In the first three-fold pilot, pooled test mean error for the Transformer
was 0.359, 0.352 and 0.332 mm from shortest to longest window. Long-window
GRU had 0.350 mm mean error. The kinematic MLP had 0.352 mm overall, but had
the lowest mean error after reversal (0.631 mm) and at the descending
20-mm arrival (0.219 mm). These are exploratory simulation results from
one training seed. The next useful comparison is to give both the
kinematic MLP and the Transformer the same command features, then ablate
the Transformer history on independent trajectories.

## Matched command features

```powershell
foreach ($split in @("protocol", "routing")) {
    foreach ($fold in 0..2) {
        uv run --no-project --python 3.12 --with torch --with scipy python experiments/ablations/continuous/train_temporal_pilot.py --matched-command --split $split --fold $fold --threads 2 --output "output/mujoco_matched_repro_${split}_$fold"
    }
}
```

All models receive the same current command features. `protocol` holds out
routing/speed/peak combinations; `routing` holds out a whole angle vector
and uses one of the two remaining vectors for validation. Both dwell
variants stay together. The reported mean and P90 pool disk distances from
out-of-fold predictions, not per-fold percentiles.

| Model | Protocol mean / P90 (mm) | Routing mean / P90 (mm) |
|---|---:|---:|
| Current MLP | 0.352 / 0.798 | 0.903 / 2.018 |
| 1.5 s MLP | 0.323 / 0.683 | 0.832 / 1.974 |
| 1.5 s GRU | 0.315 / 0.714 | 0.917 / 2.136 |
| Current Transformer | 0.313 / 0.714 | 1.045 / 2.567 |
| 0.3 s Transformer | 0.314 / 0.715 | 1.032 / 2.541 |
| 1.5 s Transformer | 0.314 / 0.711 | 1.026 / 2.533 |

The longer window reaches before the latest reversal in 30 of 36 descending
20-mm arrivals. With matched command features, adding a long window does
not lower the Transformer mean error on held-out protocol combinations.
On held-out routings it improves over current-only Transformer but does
not beat the matched long-window MLP. This pilot has only three angular
configurations and one training seed; expand independent routing and
motion profiles before tuning encoder depth.

## Random-routing comparison

```powershell
uv run --no-project --python 3.12 --with "mujoco==3.14.0" python experiments/ablations/continuous/generate_trajectories.py --random-routings 24 --output output/mujoco_random24
foreach ($seed in @(42, 73)) {
    uv run --no-project --python 3.12 --with torch --with scipy python experiments/ablations/continuous/train_temporal_pilot.py --data-root output/mujoco_random24 --split routing --matched-command --query-study --epochs 35 --seed $seed --output "output/mujoco_query24_repro$seed"
}
```

The dataset has 96 trajectories (35,136 frames before subsampling) across
24 random angle configurations. Train, validation and test use 16, 4 and
4 disjoint angle configurations, respectively, with 600 sampled test
targets. The two seeds share this split. Full-window architectures receive
the same absolute observations, differences relative to the current
observation, and causal command features. Current-only models still get
the causal command summaries, but no historical observation frames.

| Model | Seed 42 mean / P90 (mm) | Seed 73 mean / P90 (mm) |
|---|---:|---:|
| Frozen 1003 prior | 13.216 / 32.788 | 13.216 / 32.788 |
| Current MLP | 10.594 / 25.622 | 11.189 / 25.878 |
| 1.5 s MLP | 11.842 / 27.753 | 10.705 / 24.519 |
| 1.5 s GRU | 9.593 / 22.395 | 11.004 / 24.676 |
| Current Transformer | 9.374 / 20.899 | 8.625 / 19.243 |
| 1.5 s Transformer | 9.179 / 21.639 | 8.615 / 19.353 |
| 1.5 s current-query attention | 11.468 / 25.352 | 9.827 / 22.539 |

The standard Transformer beats the MLP and GRU baselines on aggregate
metrics for these runs, but not on every individual angle configuration.
The long window gives a small mean improvement over the current-only
Transformer and a higher P90 in both runs. This does not establish a
long-history advantage. For the next experiment, freeze these settings
and reserve an independently generated set of angle configurations and
command profiles for confirmation.
