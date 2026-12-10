# Method2

Input: target pull in mm and ten commanded rotation angles in degrees, ordered from base to tip. Output: ten moving disk centers as absolute XYZ in mm, shape `[10, 3]`, including the tip.

Training and direct inference use no previous pose, observed target tip, or terminal-axis label. The trainer uses the same simulation files and target indices as Method1: 800 training, 100 validation, and 100 test targets per simulator. Angles are encoded internally as sine and cosine. The models are trained from scratch with AdamW and position-only Smooth L1 loss, and checkpoints are selected by validation mean disk distance.

See [benchmark results](RESULTS.md) for all 12 trained model and simulator combinations.

From the project root, with the dependencies and upstream checkouts described in `Method1/README.md`:

```powershell
python Method2/train.py --model timer --source pcs --lr 0.002 --output output/method2_timer_pcs_repro
python Method2/evaluate_0429.py --checkpoint Method2/timer/energy_elastic_pcs/model.pt --tip-anchor --output output/method2_timer_pcs_0429
python evaluate_common_mujoco.py --output output/shared_mujoco_recheck
```

Sources: `pcs`, `six_strain`, `mujoco`. Models: `timer`, `itransformer`, `mlp_5layer_128_64_128_32_16`, `mlp_5layer_w32`. The default run uses 80 epochs, batch size 64, and seed 42. Use `--smoke` with a separate output directory for a one-epoch pipeline check, not a benchmark.

The 0429 evaluator uses the same 29 target poses as Method1. With `--tip-anchor` it additionally uses the measured target tip to adjust the predictions and compares the same nine non-tip disks before and after correction. Weights and direct predictions are unchanged. The shared MuJoCo test uses direct prediction only.
