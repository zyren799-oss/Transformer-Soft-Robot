# Fixed-routing PCS training scans

`pcs_solver.solve()` defaults to a linear-elastic NiTi backbone at 80 GPa
and Poisson ratio 0.33, with the 0.60 mm radius unchanged. The 0429 grid
used the Jacques Allemann JAS-036 austenite modulus range (75-80 GPa) and
swept Poisson ratio from the archived 0.30 to the American Elements Nitinol
data-sheet value of 0.33 (CAS 52013-44-2). These are reference values, not measurements
on the installed wire. The earlier 90 GPa fit is historical only.
Archive checks and training scan generators retain 80 GPa and 0.30.
Pass `--calibrated-backbone` to `evaluate_next_step_physics.py` to select
the current material setting for 0429.

For the unrotated, base-fixed 0429 comparison and leave-one-routing-group-out
check, see `output/pcs_backbone_0429_niti/report.json`. Reproduce it with:

```powershell
uv run --offline --python 3.12 --with scipy --with numba python -B energy_elastic_pcs/calibrate_backbone_0429.py --output output/pcs_backbone_0429_recheck/report.json
```

## 0429 system calibration

The [system calibration report](../output/pcs_system_0429_parallel/report.json)
compares six shared correction models on 35 captures, leaving one routing
group out at a time. The best tested model uses tendon effective EA, an
affine pull correction, and one base-fixed rotation. Its held-out mean
ten-disk error is 8.22 mm versus 14.45 mm for the uncorrected NiTi setting.
The parallel routing group worsens from 13.64 to 17.90 mm. The EA estimate
hits the search lower bound and must not be treated as a measured property.
The report includes both held-out predictions and an all-data fit; selecting
the model on this dataset is not an independent hardware test.

The solver defaults and legacy scan generation are unchanged. Apply the
all-data profile to the next-step evaluator with the following command.
Scores from this command are in-sample on 0429.

```powershell
uv run --offline --python 3.12 --with torch --with scipy --with numba python -B experiments/ablations/pcs/evaluate_next_step_physics.py --system-calibration output/pcs_system_0429_parallel/report.json --output output/pcs_system_0429_next_step_recheck
```

The [historical large PCS and 0429 comparison](../README.md#历史结果大-pcs-数据集与-0429-实测输入布线角度)
reports Timer, iTransformer, the original two- and five-layer MLPs, and the
five-layer MLP with width 32, including parameter counts and coordinate RMSE.
The experiments below document earlier runs and reproduction commands.

## Next-step prediction from the previous tip

Before observing the target shape, use the ten routing angles, the previous
and target pull commands, and optionally the previous Disk11 XYZ. The
training labels are the target XYZ and axis unit vectors of Disk2 through
Disk11. The pilot uses 9,600 small PCS training pairs and 1,200 validation
and test pairs each, with 30 epochs and seed 42. No target measurement or
previous interior position is used at inference. On the 29 held-out 0429
pairs, the loader supplies only the tip axis for orientation scoring.

| Method | 0429 ten-disk mean (mm) | 0429 interior-nine mean (mm) | 0429 tip mean (mm) | 0429 tip-axis mean (deg) |
| --- | ---: | ---: | ---: | ---: |
| Copy previous tip | n/a | n/a | 38.416 | n/a |
| Nominal PCS | 15.192 | 12.756 | 37.116 | 21.046 |
| PCS with previous-tip offset | 5.511 | 4.846 | 11.487 | 21.046 |
| Timer with previous tip | 32.535 | 34.786 | 12.282 | 19.292 |
| Original five-layer MLP with previous tip | 9.268 | 9.548 | 6.744 | 16.320 |

The PCS offset baseline adds the previous measured-minus-PCS tip error
to the target PCS shape, weighted by `(disk_index / 10)^2` for Disk2
through Disk11. It does not change the PCS axis predictions. At the tip
this is the previous measured tip plus the nominal PCS displacement.
This heuristic tests whether the previous offset carries over by one
step; it is not a fit to the target measurement or proof of hysteresis.

Training reports and predictions are under
`output/pcs_command_pose_pilot42/` (commands only) and
`output/pcs_command_pose_previous_tip42/` (with previous tip).
The [matched 0429 physics comparison](../output/pcs_next_step_physics42/report.json)
uses the same target IDs and labels as the learned models.

### Matched data-size and observation comparison

All runs use seed 42, 20 epochs and batch size 512, with 1,200 shared
PCS validation pairs, 1,200 shared PCS test pairs, and the same 29 measured
0429 test pairs. The small and large runs use 9,600 and 87,600 training
pairs, respectively. The large runs also receive more optimizer updates
at the same epoch budget. All models predict current XYZ and axes directly.
The new Timer routes the previous tip to every disk's prediction head;
the matched legacy Timer does not. Unused observation slots are zeroed
so parameter counts remain fixed across the new conditions for each model.

| Training and previous observation | Model | PCS ten positions (mm) | PCS ten axes (deg) | 0429 nine positions (mm) | 0429 tip position (mm) | 0429 tip axis (deg) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Small, tip XYZ | Legacy Timer | 13.309 | 12.844 | 32.166 | 20.438 | 27.937 |
| Small, tip XYZ | Timer | 12.036 | 11.572 | 23.396 | 11.578 | 15.473 |
| Small, tip XYZ | iTransformer | 13.477 | 16.960 | 11.648 | 18.292 | 16.243 |
| Small, tip XYZ | Five-layer MLP | 27.172 | 22.467 | 23.126 | 44.742 | 31.251 |
| Large, tip XYZ | Timer | 6.239 | 7.287 | 13.188 | 8.614 | 8.948 |
| Large, tip XYZ | iTransformer | 3.745 | 5.788 | 6.277 | 10.473 | 12.843 |
| Large, tip XYZ | Five-layer MLP | 4.731 | 9.843 | 5.717 | 8.994 | 9.938 |
| Large, tip XYZ + axis | Timer | 5.281 | 6.081 | 8.733 | 12.882 | 3.979 |
| Large, tip XYZ + axis | iTransformer | 3.452 | 5.225 | 4.956 | 10.631 | 7.180 |
| Large, tip XYZ + axis | Five-layer MLP | 4.772 | 9.414 | 5.158 | 6.722 | 8.379 |
| Large, all ten XYZ | Timer | 1.807 | 3.275 | 4.572 | 12.618 | 8.439 |
| Large, all ten XYZ | iTransformer | 1.964 | 5.289 | 3.785 | 10.567 | 11.357 |
| Large, all ten XYZ | Five-layer MLP | 3.617 | 9.170 | 3.788 | 7.789 | 7.890 |

With only previous-tip sensing, iTransformer with tip XYZ and axis is
closest to the PCS offset baseline for the 0429 interior (4.956 vs
4.846 mm). Full previous XYZ improves the interior predictions but
requires observing all ten previous disks. iTransformer and the five-layer
MLP are effectively tied for that setting on 0429. These single-seed
results do not test multi-step forecasting or hysteresis.
The [full CSV](../output/pcs_pose_factorial42/summary.csv) also includes
ten-disk real errors, coordinate RMSE, parameter counts, and update counts.

### Joint position and tip-axis prediction

Each model uses one shared trunk and two output heads. Inputs are the
routing angles, previous and target pull, previous ten disk centers, and
previous Disk11 axis. Labels are the target ten disk centers and target
Disk11 axis only. No target observations or endpoint correction are used.
The runs use 9,600 small PCS training pairs, 1,200 validation pairs,
1,200 test pairs, seed 42, batch size 256, and 30 epochs. The same 29
measured 0429 pairs are evaluated without fine-tuning.

| Model | Parameters | PCS ten positions (mm) | PCS tip axis (deg) | 0429 ten positions (mm) | 0429 interior nine (mm) | 0429 tip position (mm) | 0429 tip axis (deg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Timer | 47,622 | 3.521 | 2.984 | 6.392 | 5.438 | 14.978 | 6.812 |
| iTransformer | 47,910 | 3.745 | 3.055 | 6.204 | 5.211 | 15.148 | 7.442 |
| Original five-layer MLP | 28,961 | 10.731 | 4.064 | 5.783 | 5.354 | 9.648 | 7.525 |
| Copy previous | 0 | 10.232 | 8.899 | 15.788 | 13.273 | 38.416 | 17.007 |

Run `train_command_pose.py` with `--observation all_xyz_tip_axis` and
`--model timer`, `--model itransformer`, or `--model mlp_five`. Reports,
checkpoints, and matched predictions are under `output/pcs_joint_tip_small42/`.

#### Large PCS repeat

`random_offset_15000/scans.npz` contains 15,000 fixed-angle scans and
105,000 quasistatic states, yielding 90,000 adjacent +5 mm pairs:
87,600 train, 1,200 validation, and 1,200 test. The validation and test
pairs and the 29 measured 0429 pairs are identical to the small run.
The model settings, seed, batch size, and 30 epochs are unchanged;
the larger training split increases updates from 1,140 to 10,290.

| Model | PCS ten positions (mm) | PCS tip axis (deg) | 0429 ten positions (mm) | 0429 interior nine (mm) | 0429 tip position (mm) | 0429 tip axis (deg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Timer | 1.021 | 1.616 | 3.935 | 3.419 | 8.579 | 3.171 |
| iTransformer | 0.964 | 1.411 | 3.817 | 3.429 | 7.306 | 5.262 |
| Original five-layer MLP | 2.809 | 1.690 | 4.092 | 3.661 | 7.973 | 4.516 |
| Copy previous | 10.232 | 8.899 | 15.788 | 13.273 | 38.416 | 17.007 |

Positions report mean Euclidean distance, not coordinate RMSE. iTransformer
has the lowest PCS errors and the lowest 0429 ten-disk position error.
Timer has the lowest 0429 tip-axis error. Its 0.010 mm lead over
iTransformer on 0429 interior position is descriptive only: this run uses
one seed and six measured angle configurations. This is a single-step
quasistatic comparison, not a test of multi-step history or hysteresis.
Reports (including P90 and coordinate RMSE), checkpoints, and predictions
are under `output/pcs_joint_tip_15k42/`.

### Previous-state-only prediction of all disk centers and axes

`train_previous_pose.py` predicts the next ten disk centers and unit axes
from fixed routing angles and the immediately preceding pull, centers, and
axes. The +5 mm step defines pairing only. No target pull, position, or
axis is supplied to the model, and no endpoint correction is applied.
The axis ablation zeros the 30 previous-axis input slots without changing
the model or the output labels. The small PCS split is 9,600 / 1,200 /
1,200 pairs, with seed 42, batch size 256, and 30 epochs per model.

| Model | Previous axes | Ten centers (mm) | Tip center (mm) | Ten axes (deg) | Tip axis (deg) |
| --- | --- | ---: | ---: | ---: | ---: |
| Timer | All | 2.391 | 5.932 | 2.751 | 4.325 |
| Timer | None | 2.857 | 6.976 | 4.868 | 8.409 |
| iTransformer | All | 3.749 | 8.796 | 2.216 | 3.916 |
| iTransformer | None | 3.598 | 8.257 | 11.271 | 16.766 |
| Five-layer MLP | All | 5.888 | 7.195 | 11.637 | 15.595 |
| Five-layer MLP | None | 6.916 | 10.394 | 12.974 | 19.852 |
| Copy previous pose | All | 10.232 | 21.941 | 6.199 | 8.899 |

Positions are mean Euclidean distances and axes are mean angular errors.
The full-axis input and output are not evaluated on 0429, whose current
loader provides only a measured tip axis. Reports, weights, and matched
predictions are in `output/pcs_previous_pose_small42/`. From the workspace
root, reproduce in a fresh directory:

```powershell
uv run --offline --no-project --python 3.12 --with torch --with scipy --with reformer-pytorch python -B experiments/ablations/pcs/train_previous_pose.py --model timer --history-axes all --output output/pcs_previous_pose_reproduced/timer_all
```

#### Tip-only axis input and output

The models still use the previous ten centers and predict the next ten
centers. They now predict only the next Disk11 axis. No target pull,
position, or axis enters the input. The small PCS split and training budget
are unchanged. The matched control changes only the previous axis input:
all ten axes versus Disk11 only, with the other nine axis slots zeroed.

| Model | PCS ten centers, all axes input to tip only (mm) | PCS tip axis, all axes input to tip only (deg) | 0429 ten centers, tip only (mm) | 0429 tip axis, tip only (deg) |
| --- | ---: | ---: | ---: | ---: |
| Timer | 2.402 to 3.588 | 2.508 to 2.507 | 6.168 | 7.842 |
| iTransformer | 3.450 to 3.631 | 2.433 to 2.423 | 4.923 | 8.204 |
| Five-layer MLP | 10.227 to 11.125 | 3.980 to 4.260 | 5.968 | 5.222 |

Only the tip-input models can use the measured 0429 inputs (29 pairs,
6 configurations). No fine-tuning or tip correction was used. Reports,
weights, and predictions are under `output/pcs_previous_tip_small42/`.
Use `--history-axes tip --target-axes tip` with `train_previous_pose.py`
to reproduce the tip-only runs, or `--history-axes all --target-axes tip`
for the matched PCS control.

#### Explicit target pull on small PCS

Add `--include-target-pull` to the tip-only command to provide the next
pull command without supplying any next-state XYZ or axis observations.
The small PCS split, 30-epoch budget, and 0429 evaluation pairs are
unchanged. The next pull is always the previous pull plus 5 mm in these
pairs; this run does not test varying step sizes.

| Model | PCS ten centers, without to with target pull (mm) | PCS tip axis (deg) | 0429 ten centers (mm) | 0429 tip axis (deg) |
| --- | ---: | ---: | ---: | ---: |
| Timer | 3.588 to 3.757 | 2.507 to 2.618 | 6.168 to 6.494 | 7.842 to 8.468 |
| iTransformer | 3.631 to 3.682 | 2.423 to 2.645 | 4.923 to 5.632 | 8.204 to 6.932 |
| Five-layer MLP | 11.125 to 11.650 | 4.260 to 4.075 | 5.968 to 6.665 | 5.222 to 4.915 |

Reports, weights, and predictions are in `output/pcs_target_pull_small42/`.

## Spatial attention backbone screen

These models predict the next ten disk centers directly from the previous
ten disk centers, fixed disk angles, and the previous and target pull
commands. The ten ordered positions are physical disks, not timestamps.
The adapters reuse upstream embedding and attention modules with a PCS XYZ
head; they do not reproduce the original forecasting pipelines or load
pretrained weights. Timer uses its official causal backbone from scratch.

To prepare the upstream checkouts from the project root (skip clone and
checkout when the pinned versions are already present):

```powershell
git clone https://github.com/thuml/Time-Series-Library.git output/upstream_tsl
git -C output/upstream_tsl checkout --detach 4e938a1767106324dd753b2a44832bf870a0252e
git clone https://github.com/thuml/Large-Time-Series-Model.git output/upstream_timer
git -C output/upstream_timer checkout --detach 1ff8d1afc073182e6d46022069ff32470ab47945
```

```powershell
foreach ($model in @("itransformer", "timexer", "patchtst", "crossformer", "timer")) {
    uv run --no-project --python 3.12 --with torch --with scipy --with reformer-pytorch python -B Method1/internal/train_next_shape.py --model $model --history-shape all --epochs 80 --output "output/pcs_spatial_repro/$model"
    if ($LASTEXITCODE -ne 0) { throw "$model failed" }
}
uv run --no-project --python 3.12 --with torch --with scipy --with reformer-pytorch python -B Method1/internal/train_next_shape.py --model itransformer --history-shape all --epochs 240 --upstream-dropout 0 --output output/pcs_itransformer_repro
```

Use a fresh output path per run. `train_next_shape.py` defaults to
`random_offset_2000/scans.npz`. The retired fixed-grid pilot and its results
are not used for model selection or reported comparisons.

### Large PCS adapter sweep

Run from the workspace root with the pinned upstream checkouts above:

```powershell
uv run --no-project --python 3.12 --with torch --with scipy --with reformer-pytorch python -B experiments/ablations/pcs/run_transformer_sweep.py --device auto --screen-epochs 15 --final-epochs 80
```

The sweep defaults to `random_offset_15000/scans.npz`: 105,000 static
states in 15,000 scans, yielding 90,000 previous-to-target pairs
(87,600 train, 1,200 validation, 1,200 test). Both stages train from
scratch on the same scan-level split. Inputs and direct XYZ targets
match the small spatial benchmark.

| Profile | Width | Layers | Heads | FFN width | Dropout | AdamW LR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 32 | 2 | 4 | 64 | 0.05 | 0.001 |
| wide | 64 | 2 | 4 | 192 | 0.05 | 0.0005 |
| deep | 64 | 4 | 4 | 128 | 0.10 | 0.0003 |

Screening ranks each adapter's profiles by best validation mean
distance, without scoring test samples. The final stage reruns the
original and selected profiles at the same epoch budget (once if they
are identical), plus the original two-layer and retained five-layer
MLPs. The run uses seed 42 and batch size 256 by default. Use
`--models timer timexer` to limit a run, `--batch-size 128` to reduce
memory, or `--smoke` to check one epoch on 32 pairs per split. Run
without `--smoke` for usable accuracy results.

Each run writes to a fresh `output/pcs_transformer_sweep_*` directory.
`selected.json` records validation selections, `summary.csv` contains
screening and final metrics, and `final/` contains checkpoints and test
predictions. Compare the `final` rows of the same run; the small-data
screen is not a matched baseline for the large split. To try a custom
single configuration, use `train_next_shape.py` with `--history-shape all`,
the large `--data` path, and `--upstream-width`, `--upstream-layers`,
`--upstream-heads`, `--upstream-ff-mult`, `--upstream-dropout`, or `--lr`.
Use a new `--output` path for each experiment.

## V1: one previous tip observation

`train_one_history.py` compares a current-only MLP, a previous/current MLP,
and a two-token Transformer on the same target states. Each token contains
pull, tip position, and tip axis. Fixed routing and the frozen 1003 nominal
shape are shared across models. No previous or current middle-disk labels
are used as inputs. The nine current middle-disk positions supervise the
residual prediction using Smooth L1. Both MLPs are plain feedforward
networks without skip connections; both predict a correction to the same
nominal shape. Only their observation inputs differ. Checkpoints are selected by validation
mean disk error; test mean and P90 are saved with paired predictions.

```powershell
uv run --no-project --python 3.12 --with torch --with scipy python Method1/internal/train_one_history.py --smoke --output output/one_history_smoke
uv run --no-project --python 3.12 --with torch --with scipy python Method1/internal/train_one_history.py --output output/one_history_v1
```

Smoke results only check the pipeline. The nominal PCS test measures
in-domain performance, not hardware transfer or hysteresis. Compare the
two MLPs first for the value of history, then the history MLP and Transformer
for the architecture comparison. Next use fixed 0429 5 mm pairs for hardware
evaluation without tuning on them. Consider variable-length history only
after the one-history results justify it.

## Common-target history ablation

```powershell
uv run --no-project --python 3.12 --with torch --with scipy python Method1/internal/train_one_history.py --history-ablation --epochs 40 --transformer-size small --output output/history_ablation_013
```

Trains an MLP and a Transformer separately with 0, 1 and 3 previous
observations. All six use the same common targets in every split. The
report includes paired 95% bootstrap intervals for test mean-error
differences, resampling complete scans; these intervals do not capture
variation across training seeds. A negative difference favors the first model.

To run the 1D CNN baseline on the same 15k common-target split:

```powershell
uv run --no-project --python 3.12 --with torch --with scipy python Method1/internal/train_one_history.py --cnn-baseline --epochs 40 --seed 42 --data energy_elastic_pcs/random_offset_15000/scans.npz --output output/pcs_15k_cnn_h3
```

The CNN convolves across the current and three previous 5 mm pull
steps. Like the MLP and Transformer, it predicts coordinate corrections
to the frozen 1003 shape and does not receive intermediate disk labels.
These are ordered equilibrium samples, not time-series measurements.

The default `--transformer-size 1003` uses the archived 1003 encoder
configuration: 6 layers, width 192, 8 heads, FFN width 576, dropout 0.10,
and GELU. The new encoder is trained from scratch and retains the temporal
input and residual prediction head, so its total parameter count differs
from the archived model. The frozen 1003 prior is unchanged. Use
`--transformer-size small` for the earlier 2-layer, width-48 models and
checkpoints. The MLP architecture and training settings are unchanged.

## Random offset dataset

The active PCS training path uses the original Energy Elastic parameters
without the 0429 system calibration. `replay_elastic_scans.py` defaults to
the 2,000-route random-offset archive as its command source; it does not
require the calibrated PCS output. The calibrated runs are historical.

`random_offset_2000/` uses ten independent continuous uniform angles in
`[-180, 180]` degrees per scan, without adjacent-angle filtering. It draws
an anchor uniformly from 0 to 35 mm and includes every point at integer
multiples of 5 mm from the anchor within that range. All seven states in
each scan share the same angle vector. Exact multiples of 5 mm are a
measure-zero boundary case and are resampled to keep seven states.

The CSV/NPZ output includes history indices. `pull_mm` has shape
`[scan, step]`, not a shared vector. Use the actual
pull for each scan and step. `anchor_pull_mm` identifies the original
random draw. `rejected_scans.csv` records candidates not used in the data.
Splits are by entire scan: 1600 training, 200 validation, 200 test.
`common_target_idx` selects the final four states in each scan, all of
which have at least three previous states. For a comparison with 0429,
use the measured nominal pull values and evaluate the same targets across
methods; the integer-grid real data were not used to train this set.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
uv run --no-project --python 3.12 --with scipy --with numba python energy_elastic_pcs/generate_random_offset_scans.py
```

### Extended training set

`random_offset_15000/` adds 13,000 new configurations to the original
2,000-scan dataset. All new scans go to training; the original scans,
IDs and split assignments are retained. The extended set contains 105,000
quasistatic states over 15,000 angle vectors, not 105,000 unique routings.
On the common-target history ablation it gives 58,400 training targets
and the same 800 validation and 800 test targets as before.

To reproduce the dataset, run from the workspace root into an empty
output directory:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
uv run --no-project --python 3.12 --with scipy --with numba python energy_elastic_pcs/generate_random_offset_scans.py --scans 15000 --seed 20261204 --extend-from energy_elastic_pcs/random_offset_2000/scans.npz --output energy_elastic_pcs/random_offset_15000
```

Use the existing ablation command with
`--data energy_elastic_pcs/random_offset_15000/scans.npz` and a fresh
output directory to test scaling at fixed model settings. The larger
set improves nominal routing coverage, not coverage of dynamic effects
or load/unload hysteresis.

To train the 1003-sized history model on the extended set:

```powershell
uv run --no-project --python 3.12 --with torch --with scipy python Method1/internal/train_one_history.py --history-ablation --epochs 40 --transformer-size 1003 --data energy_elastic_pcs/random_offset_15000/scans.npz --output output/history_ablation_013_15k_1003
```

## Five-layer MLP for next-shape prediction

The retained five-layer comparison uses hidden widths `128 64 128 32 16`.
It predicts the next ten disk centers directly from the routing, previous
and target pull, and all ten previous disk centers. This is a separate
experiment from the residual models above.

The original two-layer `144 144` MLP remains the script default and a
separate baseline. To train the five-layer model on the random-offset data:

```powershell
uv run --no-project --python 3.12 --with torch --with scipy python -B Method1/internal/train_next_shape.py --model mlp --history-shape all --epochs 240 --device cpu --seed 42 --mlp-hidden-sizes 128 64 128 32 16 --output output/pcs_mlp_five_layer_reproduced
```
