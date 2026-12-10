# Method2 matched small-data benchmark

Historical run. For the retrained Timer and iTransformer direct-prediction scores, see the [root benchmark](../README.md).

Four models were trained from scratch for each of the three simulation sources (12 runs). Each run used the same 800 training, 100 validation, and 100 test targets as Method1, with 80 epochs, batch size 64, and seed 42. The checkpoint was selected by validation mean disk distance. The 29 measured 0429 targets were held out from training and checkpoint selection.

Each cell shows **mean 3D distance / coordinate RMSE**, both in mm. Simulation results use each model's own simulator test set; 0429 results all use the same measured targets.

| Training source | Model | Simulation: ten disks | Simulation: tip | 0429: ten disks | 0429: tip |
| --- | --- | ---: | ---: | ---: | ---: |
| Energy Elastic PCS | Timer | 14.413 / 11.771 | 31.991 / 21.673 | 38.836 / 27.518 | 67.041 / 42.206 |
| Energy Elastic PCS | iTransformer | 17.874 / 13.441 | 35.545 / 23.708 | 36.160 / 25.672 | 68.487 / 41.503 |
| Energy Elastic PCS | Five-layer MLP | 22.293 / 18.443 | 52.906 / 34.133 | 71.957 / 53.290 | 166.276 / 97.468 |
| Energy Elastic PCS | Five-layer MLP, width 32 | 23.870 / 18.896 | 48.796 / 32.853 | 65.348 / 45.533 | 131.941 / 76.905 |
| Six-strain Cosserat | Timer | 11.512 / 9.380 | 25.734 / 17.463 | **31.383 / 22.461** | **53.570 / 34.423** |
| Six-strain Cosserat | iTransformer | 14.158 / 10.863 | 29.553 / 19.863 | 31.936 / 23.065 | 62.411 / 38.063 |
| Six-strain Cosserat | Five-layer MLP | 17.613 / 14.532 | 42.403 / 27.546 | 56.567 / 42.100 | 128.665 / 76.088 |
| Six-strain Cosserat | Five-layer MLP, width 32 | 21.305 / 16.784 | 43.162 / 29.148 | 54.395 / 38.068 | 110.732 / 64.886 |
| MuJoCo | Timer | 11.467 / 9.244 | 25.206 / 17.022 | 34.211 / 24.120 | 58.286 / 36.826 |
| MuJoCo | iTransformer | 13.805 / 10.438 | 28.406 / 18.847 | 35.989 / 25.543 | 66.996 / 40.914 |
| MuJoCo | Five-layer MLP | 18.386 / 15.090 | 43.093 / 27.861 | 57.894 / 43.771 | 137.615 / 80.955 |
| MuJoCo | Five-layer MLP, width 32 | 21.071 / 16.895 | 44.543 / 29.705 | 60.724 / 42.220 | 122.392 / 71.440 |

The best Method2 0429 ten-disk mean was 31.383 mm (six-strain Timer), versus 6.406 mm for the best Method1 direct prediction and 15.788 mm for the copy-previous baseline. Both comparison baselines have access to the measured previous shape, which Method2 does not use. No tip correction is used in this comparison. These results cover one split and one seed.

Each `Method2/<model>/<simulator>/` directory holds the checkpoint, simulation test predictions, and training report. `eval_0429/` records direct scores and `eval_0429_tip_anchor/` adds the nine-disk before/after scores. See the [root benchmark](../README.md) for the correction and shared MuJoCo comparisons with Method1.
