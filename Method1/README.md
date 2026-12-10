# Method1

Previous pull, target pull, and previous ten disk centers in; target ten disk centers out. Optional tip correction uses the observed target tip after inference, with no weight changes. Its before/after comparison scores the same nine non-tip disks.

Checkpoints are grouped by network and training simulator. The [root benchmark](../README.md) compares both methods on 0429 and on one common MuJoCo test set. Tip correction is evaluated only on 0429.

The current Timer and iTransformer checkpoints use the original 800/100/100 pair split per simulator and learning rate `0.002`. To reproduce one checkpoint, run `python Method1/train.py --source pcs --model timer --lr 0.002 --output output/timer_pcs_retrain`. Use `pcs`, `six_strain`, or `mujoco`, and a separate output directory for each run.

From the repository root, after installing `requirements.txt`. Timer and iTransformer use the existing upstream checkouts in `output/upstream_timer/` and `output/upstream_tsl/`, respectively.

```powershell
python Method1/train.py --model mlp_5layer_w32 --source pcs --output Method1/mlp_5layer_w32/energy_elastic_pcs
python Method1/evaluate_0429.py --tip-anchor --output output/method1_0429_recheck
python evaluate_common_mujoco.py --output output/shared_mujoco_recheck
```

## 10x dataset experiment

Each simulator uses the same 2,000 routing groups: 1,600 train, 200 validation, and 200 test. Each group yields five adjacent +5 mm pairs, for 8,000 / 1,000 / 1,000 pairs per simulator. The original 200 groups keep their assignments. Training uses the same four networks, seed, batch size and 80 epochs as the small benchmark, so the larger runs also have more optimizer updates. The comparison re-scores both checkpoint sizes on the same held-out targets; 0429 is never used for training.

```powershell
python mujoco/generate_nominal_small30.py --scans 2000 --reuse-small --output output/method1_scale10x/nominal314
python six_strain_cosserat/generate_scans.py --reuse-small --source output/method1_scale10x/nominal314/pcs/data/scans.npz --output output/method1_scale10x/nominal314/six_strain/data
python Method1/run_scale10x.py
```

Use MuJoCo 3.14.0 for this experiment. The larger datasets, checkpoints and reports stay under `output/method1_scale10x/` without replacing the small benchmark. The common MuJoCo test reports direct scores only; the 0429 report also includes the optional tip correction.
