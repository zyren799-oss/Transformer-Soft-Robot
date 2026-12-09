# plain_mlp forward baseline

This directory contains the independently trained, direct fully connected
baseline used for comparison with the 1003 Transformer.  It is an experimental
baseline defined for this project, not a reproduction of a particular paper.

## Architecture

- Input: the same standardized `11 x 7` legacy-token tensor as 1003, flattened
  once to 77 features.
- Hidden trunk: `77 -> 858 -> 858 -> 858 -> 858`, with GELU and dropout 0.1
  after every hidden linear layer.
- Heads: one linear 858-to-30 position head and one linear 858-to-3 terminal
  direction-component head.
- No token-wise shared projection, LayerNorm, learned position embedding,
  attention, convolution, or residual connection.
- Trainable parameters: 2,306,337 versus 2,305,734 for 1003, a difference of
  +603 (+0.0262%).

Position and direction labels use the same training-only standardizers as
1003.  Direction components are de-standardized and unit-normalized only for
physical-unit evaluation.

## Training protocol

The two-stage schedule mirrors how the current 1003 checkpoint was obtained,
but no Transformer prediction, feature, or weight is used:

1. Train from scratch on the 99,392-row 1 mm voxel-filtered simulation set for
   at most 300 epochs.
2. Initialize from that *plain_mlp* checkpoint and fine-tune on the complete
   100,000-row simulation set for at most 100 epochs.  The extra 608 rows are
   training-only; validation and test SampleIDs remain unchanged.

Both stages use AdamW (`lr=8e-4`, `weight_decay=1e-5`), batch size 512,
10-epoch linear warm-up, cosine decay to 5% of the base learning rate,
SmoothL1 beta 0.01, equal position/orientation loss weights, gradient-norm
clipping at 5, dropout 0.1, FP32, patience 40, and minimum validation loss for
checkpoint selection.

The filtered stage selected epoch 285.  Complete-data fine-tuning did not beat
the protected epoch-0 validation score and stopped after 40 epochs, so
`plain_mlp.pt` retains the independently trained filtered-stage weights.

## Reproduce training

From `/home/robot/PhysGaussian`:

```bash
/home/robot/miniconda3/envs/physgaussian/bin/python \
  cosserat_robot_model_project/1003_model_release/python/train_plain_mlp.py \
  --csv cosserat_robot_model_project/1003_model_release/data/simulation/static_1mm_voxel_filtered.csv \
  --reference-split cosserat_robot_model_project/1003_model_release/models/compact_0930_d192_l6_ff576/split_indices.npz \
  --out-dir cosserat_robot_model_project/1003_model_release/models/plain_mlp_stage1_filtered \
  --epochs 300 --patience 40 --batch-size 512 --eval-batch-size 4096 \
  --no-amp --device cuda

/home/robot/miniconda3/envs/physgaussian/bin/python \
  cosserat_robot_model_project/1003_model_release/python/train_plain_mlp.py \
  --csv cosserat_robot_model_project/1003_model_release/data/simulation/static_100k_complete.csv \
  --reference-split cosserat_robot_model_project/1003_model_release/models/report1_mlp_2305k/split_indices.npz \
  --out-dir cosserat_robot_model_project/1003_model_release/models/plain_mlp \
  --initial-checkpoint cosserat_robot_model_project/1003_model_release/models/plain_mlp_stage1_filtered/plain_mlp.pt \
  --reuse-initial-scalers --epochs 100 --patience 40 \
  --batch-size 512 --eval-batch-size 4096 --no-amp --device cuda
```

## Reproduce held-out evaluation

```bash
/home/robot/miniconda3/envs/physgaussian/bin/python \
  cosserat_robot_model_project/1003_model_release/python/evaluate_plain_mlp_forward.py \
  --device cuda --no-amp
```

The comparison is capacity-matched and protocol-matched.  It should not be
described as a strict isolation of the contribution of self-attention because
the architectures differ in more ways than attention alone.

## State-estimation experiment

The optional state estimator optimizes the 858-dimensional activation after
the first `Linear + GELU` block.  The remaining three hidden layers and both
heads stay frozen.  Its objective uses terminal position, terminal direction,
an elementwise bounded hidden correction, a global hidden-vector L2 prior, and
an output-shape prior.  It deliberately has no token/disk smoothness term.

```bash
/home/robot/miniconda3/envs/physgaussian/bin/python \
  cosserat_robot_model_project/1003_model_release/python/evaluate_plain_mlp_state_estimation.py \
  --device cuda
```

The hidden-offset bound is selected using simulation validation shapes only;
the selected configuration is then frozen before simulation-test, SOFA, and
0429 evaluation.
