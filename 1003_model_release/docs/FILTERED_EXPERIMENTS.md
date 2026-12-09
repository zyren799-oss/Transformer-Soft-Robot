# Voxel-filtered training experiment set

This experiment set evaluates the compact Transformer and its parameter-matched
MLP after both networks were trained on the 1 mm voxel-filtered simulation
dataset.  It is the filtered counterpart of `REPORT1_EXPERIMENTS.md`.

## Fair-comparison protocol

- Filtered simulation rows: 99,392 (608 of the original 100,000 rows removed).
- Training/validation/test rows: 69,574 / 14,909 / 14,909.
- Transformer parameters: 2,305,734.
- MLP parameters: 2,302,657.
- The two networks use identical filtered-data SampleIDs in every split.
- The independent state-estimation populations are unchanged: 128 fixed
  MuJoCo equilibria and 35 fixed physical captures.
- State estimation uses only terminal 3-D position and terminal unit direction.
  Intermediate disks are used for scoring, not by the optimizer.
- Neural refinement optimizes the post-token-projection state H0 with the same
  fixed `offset_0p20` setting used for the unfiltered experiment set.

## Main results

Forward surrogate test:

- Transformer: coordinate RMSE 0.764 mm; all-disk mean 0.973 mm; all-disk P90
  1.990 mm; mean orientation error 0.767 deg; median latency 0.577 ms/sample.
- MLP: coordinate RMSE 2.443 mm; all-disk mean 2.866 mm; all-disk P90 6.588 mm;
  mean orientation error 2.771 deg; median latency 0.220 ms/sample.
- MATLAB physics model: median latency 221.896 ms/sample on 20 fixed controls.

Independent MuJoCo state estimation:

- Transformer: mean 4.442 mm; P90 9.692 mm; maximum 30.900 mm; 22.401 ms/case.
- MLP: mean 4.606 mm; P90 10.570 mm; maximum 43.650 mm; 4.882 ms/case.
- Physics model: mean 3.620 mm; P90 8.137 mm; maximum 42.034 mm;
  267.217 ms/case.

Physical state estimation:

- Transformer: mean 3.227 mm; P90 5.466 mm; maximum 10.441 mm; mean terminal
  direction error 2.382 deg; 39.006 ms/case.
- MLP: mean 4.357 mm; P90 6.798 mm; maximum 9.502 mm; mean terminal direction
  error 6.836 deg; 15.119 ms/case.
- Physics model: mean 5.229 mm; P90 10.332 mm; maximum 15.083 mm;
  285.718 ms/case.

Compared on the same independent state-estimation populations, voxel-filtered
training improves the Transformer's physical mean/P90 errors from 3.562/6.358
mm to 3.227/5.466 mm.  Its MuJoCo mean error changes only slightly from 4.464
to 4.442 mm, while MuJoCo P90 changes from 9.386 to 9.692 mm.

## Outputs

All figures are in
`paper/robosoft2027_shape_estimation/figures/filtered/`, with PDF, SVG, and
400-dpi PNG versions for each of the following:

- terminal-workspace x-z and y-z projections;
- grouped disk-workspace projections (disks 1-4, 5-8, and 9-11);
- forward accuracy, runtime, and diskwise error comparison;
- simulation state-estimation comparison;
- four simulation 3-D shape examples;
- physical state-estimation comparison;
- four physical 3-D shape examples.

Machine-readable reports and prediction arrays are in `reports/filtered/`.

## Reproduction

Run the filtered evaluations:

```bash
/home/robot/miniconda3/envs/physgaussian/bin/python \
  /home/robot/PhysGaussian/cosserat_robot_model_project/python/evaluate_filtered_models.py
```

Regenerate the figures:

```bash
/home/robot/miniconda3/bin/python \
  /home/robot/PhysGaussian/cosserat_robot_model_project/paper/robosoft2027_shape_estimation/tools/generate_filtered_figures.py
```
