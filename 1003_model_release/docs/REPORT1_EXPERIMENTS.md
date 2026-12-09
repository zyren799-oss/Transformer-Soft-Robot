# Report 1 experiment bundle

`Report 1` is the internal name of the compact Transformer checkpoint. Paper
figures label it simply as **Transformer**.

## Fixed protocol

- Training: simulation only, unfiltered 100,000-shape historical MATLAB set.
- Split: 70,182 train / 14,909 validation / 14,909 held-out test.
- Transformer: 2,305,734 parameters, width 192, 8 heads, 6 encoder blocks,
  feed-forward width 576.
- Matched MLP: 2,302,657 parameters; same input tokens, targets, split, and
  training set.
- State estimation: commanded actuation plus measured terminal 3-D position
  and unit direction. Intermediate disks are used only for scoring.
- Neural optimization variable: bounded post-token-projection state
  `H0 [sample,11,192]`; 300 Adam steps, learning rate 0.05, bound 0.20.

## Main results

### Forward surrogate, 14,909 held-out samples

- Transformer: 0.773 mm coordinate RMSE, 1.003 mm pooled mean Euclidean error,
  1.968 mm P90, 0.545 ms batch-one latency.
- MLP: 2.298 mm coordinate RMSE, 2.512 mm pooled mean Euclidean error,
  5.932 mm P90, 0.220 ms latency.
- MATLAB physical model: 221.896 ms median solver time.

### Independent MuJoCo state estimation, 128 cases

- Transformer: mean 4.464 mm, P90 9.386 mm, max 31.343 mm, 22.680 ms/case.
- MLP: mean 4.676 mm, P90 10.603 mm, max 36.965 mm, 4.761 ms/case.
- Physics model: mean 3.620 mm, P90 8.137 mm, max 42.034 mm,
  267.592 ms/case.

### Physical state estimation, 35 captures

- Transformer: mean 3.562 mm, P90 6.358 mm, max 10.850 mm,
  39.690 ms/case.
- MLP: mean 4.131 mm, P90 6.670 mm, max 9.206 mm, 14.246 ms/case.
- Physics model: mean 5.229 mm, P90 10.332 mm, max 15.083 mm,
  285.718 ms/case.

## Reproduce

```bash
# Independent MuJoCo truth (OpenCR-MuJoCo environment)
external/opencr-mujoco/.venv/bin/python \
  cosserat_robot_model_project/python/generate_report1_mujoco_validation.py \
  --num-samples 128

# Three-method MuJoCo state-estimation comparison
/home/robot/miniconda3/envs/physgaussian/bin/python \
  cosserat_robot_model_project/python/evaluate_report1_mujoco_state_estimation.py

# All paper figures
python \
  cosserat_robot_model_project/paper/robosoft2027_shape_estimation/tools/generate_report1_figures.py
```

The generated paper figures are under
`paper/robosoft2027_shape_estimation/figures/report1/` in PDF, SVG, and PNG.
