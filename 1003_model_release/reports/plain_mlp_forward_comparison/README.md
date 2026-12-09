# Forward comparison outputs

- `metrics.json`: metrics, actual parameter counts, hardware, and common timing
  protocol for the 1003 Transformer, existing residual MLP, and `plain_mlp`.
- `predictions_and_errors.npz`: all 14,909 held-out SampleIDs, commands, truth,
  full predictions, predicted directions, coordinate errors, per-disk Euclidean
  errors, terminal errors, and direction errors for every model.

Timing was performed on an NVIDIA GeForce RTX 4060 Laptop GPU in FP32 with
batch size 1, normalized inputs resident on the GPU, 200 warm-up forwards, and
five repetitions of 1,000 model-only forwards.  CUDA was synchronized outside
each timed range.
