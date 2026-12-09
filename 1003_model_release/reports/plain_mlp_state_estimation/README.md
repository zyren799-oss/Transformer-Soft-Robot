# plain_mlp state estimation

The experiment optimizes `h1[858]`, the activation after the first dense GELU
layer.  It does not alter the commanded pull or disk rotations, update network
weights, or apply the Transformer token-smoothness regularizer.

Configuration selection uses 512 fixed samples from the simulation validation
partition.  Intermediate disk positions are used only to rank candidates on
that simulation-validation subset.  SOFA and 0429 shapes are not used for
configuration selection.

Files:

- `metrics.json`: selection candidates, selected configuration, and frozen
  metrics on the full simulation test set, SOFA, and 0429 physical captures.
- `selection_indices.npz`: exact simulation validation rows and SampleIDs used
  for configuration selection.
- `*_predictions_and_errors.npz`: IDs, commands, actual terminal observations,
  full truth, direct predictions, estimated shapes, per-disk errors, direction
  errors, hidden corrections, and terminal objective for each frozen dataset.
