# Method1

Previous pull, target pull, and previous ten disk centers in; target ten disk centers out. Optional tip correction uses the observed target tip after inference, with no weight changes. Its before/after comparison scores the same nine non-tip disks.

Checkpoints are grouped by network and training simulator. The [root benchmark](../README.md) compares both methods on 0429 and on one common MuJoCo test set. Tip correction is evaluated only on 0429.

From the repository root, after installing `requirements.txt`. Timer and iTransformer use the existing upstream checkouts in `output/upstream_timer/` and `output/upstream_tsl/`, respectively.

```powershell
python Method1/train.py --model mlp_5layer_w32 --source pcs --output Method1/mlp_5layer_w32/energy_elastic_pcs
python Method1/evaluate_0429.py --tip-anchor --output output/method1_0429_recheck
python evaluate_common_mujoco.py --output output/shared_mujoco_recheck
```
