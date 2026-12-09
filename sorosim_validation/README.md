# SoRoSim independent validation

This project builds an independent SoRoSim/GVS static model of the 270 mm
continuum arm and evaluates three frozen state estimators:

- 1003 Transformer;
- parameter-matched residual MLP;
- chain-rule physical model.

No SoRoSim sample is used for training or checkpoint selection. Each estimator
receives the nominal tendon pull, the ten nominal guide-disk rotations, and only
the SoRoSim terminal position and axial direction during state estimation. The
ten downstream SoRoSim disk centers are scoring-only ground truth.

## Model configuration

- 10 segments, 27 mm per segment;
- 0.5 mm Nitinol backbone radius;
- Young's modulus 50 GPa and Poisson ratio 0.30;
- one routed tendon at an 8 mm radius;
- 2 g point mass at each downstream guide disk;
- gravity along Robot +Z (downward);
- optional three-dimensional terminal force;
- piecewise-linear tendon routing through the independently rotated guide holes;
- two GVS soft divisions with the eleven disk stations placed exactly on the
  spatial integration grid.

The benchmark contains 48 converged configurations over 2.5--30 mm pull. It
balances parallel routing, localized rotations of disks 8 and 9, smooth random
rotations, and moderate independent rotations. It also balances no payload, a
10 g axial payload, and lateral terminal loads. Two candidate configurations
entered discontinuous buckling branches and were automatically re-solved with
half angle amplitude. The stored dataset passes both a tendon-length residual
threshold of 0.01 mm and a static-equilibrium residual threshold of `1e-6`.

An additional unloaded protocol is provided by
`matlab/generate_sorosim_no_load.m`. It samples 250 configurations over the
complete 1003 input domain (0--40 mm pull and ten independent -180--180 degree
guide rotations), keeps gravity and disk self weight, and sets the external
terminal force to zero. Failed SoRoSim candidates are rejected and resampled;
the requested disk angles are not scaled. `python/evaluate_no_load_noise.py`
evaluates exact observations (N0) and paired bounded terminal-observation noise
of 1 mm/1 degree (N1) and 2 mm/2 degrees (N2).

## Reproduce

Run the following commands from this `sorosim_validation` directory. Generate
the benchmark:

```bash
matlab -batch "addpath('matlab'); generate_sorosim_benchmark('results/sorosim_benchmark_48.mat');"
```

Evaluate the three frozen estimators:

```bash
python python/evaluate_three_estimators.py \
  --device cuda \
  --regenerate-priors
```

Regenerate the figures:

```bash
python python/plot_results.py
```

Generate and evaluate the 250-case unloaded protocol:

```bash
matlab -batch "addpath('matlab'); generate_sorosim_no_load;"

python python/evaluate_no_load_noise.py \
  --device cuda \
  --regenerate-priors
```

## Original 48-case load-disturbance result

| Method | Coordinate RMSE | All-disk mean | All-disk P90 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| 1003 Transformer | 20.774 mm | 22.939 mm | 50.512 mm | 173.163 mm |
| Parameter-matched MLP | 23.853 mm | 26.333 mm | 60.745 mm | 185.615 mm |
| Chain-rule physics | 7.565 mm | 7.500 mm | 22.857 mm | 49.706 mm |

The near-zero physical-model terminal residual is not an independent endpoint
prediction result: terminal position and direction are optimization targets.
Its all-disk and hidden-disk errors are the meaningful shape metrics.

## Unloaded 250-case result

The following all-disk errors use the noise-free SoRoSim shape as ground truth.
N0 uses the exact terminal pose; N1 and N2 use paired bounded observation noise.

| Noise | Method | Coordinate RMSE | All-disk mean | All-disk P90 | Maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| N0 | 1003 Transformer | 28.987 mm | 39.052 mm | 80.754 mm | 225.438 mm |
| N0 | Parameter-matched MLP | 33.831 mm | 45.819 mm | 95.650 mm | 258.438 mm |
| N0 | Chain-rule physics | 20.680 mm | 25.014 mm | 60.254 mm | 147.551 mm |
| N1 | 1003 Transformer | 28.987 mm | 39.058 mm | 80.734 mm | 225.437 mm |
| N1 | Parameter-matched MLP | 33.829 mm | 45.816 mm | 95.570 mm | 258.438 mm |
| N1 | Chain-rule physics | 20.727 mm | 25.086 mm | 60.737 mm | 147.485 mm |
| N2 | 1003 Transformer | 28.987 mm | 39.066 mm | 80.685 mm | 225.441 mm |
| N2 | Parameter-matched MLP | 33.827 mm | 45.814 mm | 95.515 mm | 258.440 mm |
| N2 | Chain-rule physics | 20.637 mm | 25.049 mm | 60.106 mm | 148.271 mm |

The small differences among N0, N1, and N2 show that bounded sensor noise is
not the dominant error in this experiment. The dominant effect is the model
domain shift between the SoRoSim equilibrium shapes and the chain-rule data on
which the frozen neural models were trained. In particular, the independently
sampled full-range guide rotations form a substantially harder stress test than
the earlier 48-case moderate-angle benchmark.

## Toolbox compatibility

The vendored toolbox is the official `GVSRobotics/SoRoSim` revision
`24d573a3e864ffda87c42ee462a6ed620133cc7b`. The local MATLAB installation
lacks MATLAB Coder and Symbolic Math Toolbox, so `matlab/compat` supplies thin
fallback wrappers that call the official MATLAB implementations instead of the
Windows-only generated MEX binaries. Two upstream point-wrench lines used the
invalid MATLAB index `(0)`; only the vendored copy was corrected to pass the
full six-dimensional wrench vector.
