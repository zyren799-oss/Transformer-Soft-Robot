# Filtered-best initialized unfiltered-data experiment

## Naming

- `Report 1` is the 2,305,734-parameter Transformer trained from scratch on
  the unfiltered 100,000-row simulation dataset.
- The initialization used here is the best seed-42 model trained on the
  99,392-row 1 mm terminal-position-voxel-filtered dataset. It is not
  `Report 1`.

## Protocol

- Architecture: `d_model=192`, 8 heads, 6 encoder layers, `ff_dim=576`.
- Initialization: strict tensor load from the filtered best checkpoint.
- Initial model-state SHA-256:
  `b5f4820b96a6ac4c38089d60ea2b0fa890c4445bceea8fe047a34d96e788e80c`.
- Preprocessing: the filtered checkpoint's input, position, and orientation
  standardizers were reused so the epoch-0 network function was unchanged.
- Training data: the unfiltered 100,000-row simulation CSV only.
- Split: the same 14,909 validation and 14,909 test SampleIDs as the filtered
  model; the 608 restored rows were added to training, giving 70,182 rows.
- Fine-tuning: AdamW, batch size 512, 100 epochs, learning rate cosine-decayed
  from `4e-5` to `1e-5`, no AMP, best validation checkpoint selection.
- Physical and MuJoCo measurements were not used for training or checkpoint
  selection.

The epoch-0 validation loss was `0.0144842`, exactly reproducing the loaded
filtered model. The best loss was `0.0112099` at epoch 90, a 22.6% reduction.
Training took 607.9 seconds.

## Fixed forward test set (14,909 simulation samples)

| Model | Coordinate RMSE (mm) | All-disk mean (mm) | All-disk P90 (mm) | Orientation mean (deg) | Orientation P90 (deg) |
|---|---:|---:|---:|---:|---:|
| Filtered best | 0.764 | 0.973 | 1.990 | 0.767 | 1.483 |
| Report 1, unfiltered from scratch | 0.773 | 1.003 | 1.968 | 0.798 | 1.557 |
| Unfiltered from filtered best | **0.656** | **0.837** | **1.665** | **0.613** | **1.230** |

The new model improves all listed forward metrics. Relative to the filtered
initializer, coordinate RMSE decreases by 14.1%, all-disk mean by 13.9%, and
all-disk P90 by 16.3%.

## Fixed physical state-estimation set (35 captures)

The optimizer observes only terminal 3-D position and terminal unit direction;
intermediate disks are used only for scoring. The fixed `offset_0p20` H0
configuration is reused without retuning.

| Model | Shape mean (mm) | Shape P90 (mm) | Shape max (mm) | Direction mean (deg) | Direction P90 (deg) |
|---|---:|---:|---:|---:|---:|
| Filtered best | **3.227** | **5.466** | **10.441** | **2.382** | 5.268 |
| Report 1 | 3.562 | 6.358 | 10.850 | 2.747 | 5.877 |
| Unfiltered from filtered best | 3.256 | 5.532 | 10.853 | 2.402 | **5.150** |

The new model retains almost all of the filtered model's physical-transfer
advantage and is substantially better than Report 1. It does not surpass the
filtered model on physical mean or P90: the differences are +0.030 mm and
+0.066 mm, respectively.

## Fixed MuJoCo state-estimation set (128 cases)

| Model | Shape mean (mm) | Shape P90 (mm) | Shape max (mm) | Direction mean (deg) | Direction P90 (deg) |
|---|---:|---:|---:|---:|---:|
| Filtered best | **4.442** | 9.692 | **30.900** | 0.995 | 2.038 |
| Report 1 | 4.464 | **9.386** | 31.343 | 1.114 | 2.383 |
| Unfiltered from filtered best | 4.475 | 9.620 | 31.110 | **0.932** | **1.676** |

MuJoCo shape error is effectively unchanged; the new model has the best
direction metrics but does not dominate the shape metrics.

## Interpretation

The unfiltered dataset is useful when optimization starts from the strong
filtered solution and uses a fine-tuning learning rate. This produces the best
forward surrogate in the current comparison. The physical state-estimation
result remains statistically close to the filtered initializer rather than
clearly improving it, while it decisively improves over the original
unfiltered-from-scratch Report 1 model. This separates two effects:

1. voxel-filtered training finds a stronger physical-transfer basin;
2. restoring the 608 rows can refine simulation fidelity after that basin has
   already been found.

The experiment should be described as sequential filtered-to-unfiltered
training, not as an ordinary unfiltered-from-scratch run.
