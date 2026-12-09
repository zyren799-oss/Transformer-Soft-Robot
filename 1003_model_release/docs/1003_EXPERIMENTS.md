# 1003 model experiment bundle

## Model definition

The **1003 model** is the 2,305,734-parameter Transformer initialized from the
best 1 mm voxel-filtered checkpoint and then fine-tuned on the complete
100,000-row simulation dataset. The trained filtered checkpoint and all three
standardizers were loaded exactly; the 608 restored rows were added only to
training. Physical and MuJoCo data were used only for evaluation.

- Fine-tuning rows: 70,182
- Fixed validation/test rows: 14,909 / 14,909
- Epoch-0 validation loss: 0.0144842
- Best validation loss: 0.0112099 at epoch 90
- Training time: 607.9 s
- Initial-state SHA-256:
  `b5f4820b96a6ac4c38089d60ea2b0fa890c4445bceea8fe047a34d96e788e80c`

## Forward surrogate

On the 14,909 fixed simulation test samples:

| Metric | Filtered model | Unfiltered from scratch | 1003 |
|---|---:|---:|---:|
| Coordinate RMSE (mm) | 0.764 | 0.773 | **0.656** |
| All-disk mean (mm) | 0.973 | 1.003 | **0.837** |
| All-disk P90 (mm) | 1.990 | 1.968 | **1.665** |
| Direction mean (deg) | 0.767 | 0.798 | **0.613** |
| Direction P90 (deg) | 1.483 | 1.557 | **1.230** |

The paired RMSE improvement is -0.108 mm versus the filtered initializer
(95% CI [-0.113, -0.103]) and -0.117 mm versus the unfiltered-from-scratch
model (95% CI [-0.123, -0.111]).

## Physical state estimation

The fixed optimizer observes terminal 3-D position and terminal unit direction.
Intermediate disks are used only for scoring.

| Metric | Filtered model | Unfiltered from scratch | 1003 |
|---|---:|---:|---:|
| Shape mean (mm) | **3.227** | 3.562 | 3.256 |
| Shape P90 (mm) | **5.466** | 6.358 | 5.532 |
| Shape max (mm) | **10.441** | 10.850 | 10.853 |
| Fraction at or below 5.4 mm | **89.14%** | 82.00% | 88.57% |
| Direction mean (deg) | **2.382** | 2.747 | 2.402 |
| Direction P90 (deg) | 5.268 | 5.877 | **5.150** |

Relative to the filtered initializer, the 1003 mean difference is +0.030 mm
(95% CI [-0.025, 0.094]) and the P90 difference is +0.066 mm
(95% CI [-0.315, 0.234]); the physical results are statistically compatible.
Relative to unfiltered-from-scratch, 1003 improves mean by 0.306 mm
(95% CI [0.133, 0.471]) and P90 by 0.827 mm
(95% CI [0.457, 1.193]).

## MuJoCo state estimation

| Metric | Filtered model | Unfiltered from scratch | 1003 |
|---|---:|---:|---:|
| Shape mean (mm) | **4.442** | 4.464 | 4.475 |
| Shape P90 (mm) | 9.692 | **9.386** | 9.620 |
| Shape max (mm) | **30.900** | 31.343 | 31.110 |
| Direction mean (deg) | 0.995 | 1.114 | **0.932** |
| Direction P90 (deg) | 2.038 | 2.383 | **1.676** |

The MuJoCo shape differences are small. The 1003-minus-filtered mean difference
is +0.033 mm (95% CI [0.002, 0.062]); its P90 confidence interval crosses zero.
The 1003-minus-unfiltered-from-scratch mean and P90 confidence intervals both
cross zero. The 1003 model has the best terminal-direction metrics.

## Interpretation

The experiment supports a two-stage training interpretation:

1. voxel-filtered training finds a parameter basin with stronger physical
   transfer;
2. low-rate fine-tuning on the complete dataset improves simulation forward
   fidelity without materially changing physical state-estimation error.

The 1003 model is therefore the strongest forward surrogate in the current
comparison. For the paper's physical state-estimation headline, the filtered
model remains numerically best, while 1003 is statistically indistinguishable
from it on mean and P90 and substantially better than the original Report 1.

## Figure bundle

All publication figures use PDF, SVG, and 400-dpi PNG formats. Visible labels
avoid internal dataset date codes. Error summaries use P90 rather than maximum
unless a maximum is explicitly listed as a numeric metric.

- `figures/1003/1003_main_figures.pdf`: 14-page main figure collection.
- `figures/1003/physical_all_previews/physical_all_cases.pdf`: all 35 physical
  captures over 12 four-panel pages.
- `figures/1003/simulation_all_previews/simulation_all_cases.pdf`: all 128
  MuJoCo cases over 32 four-panel pages.
- `reports/1003_paired_model_comparison.json`: 20,000-resample paired bootstrap
  results.

