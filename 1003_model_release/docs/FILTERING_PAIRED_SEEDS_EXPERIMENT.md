# Paired-seed evaluation of 1 mm workspace filtering

## Question

Does retaining one simulation sample per 1 mm terminal-position voxel improve
the 2,305,734-parameter Transformer, or was the original filtered model merely
a favorable random initialization?

## Controlled design

Two matched seed pairs were trained.  Within each pair, architecture, model
initialization seed, data split, optimizer, learning-rate schedule, loss,
batch size, and 300-epoch budget were held fixed.  The only intended condition
change was the training CSV:

- unfiltered: 100,000 simulation rows, 70,182 used for training;
- filtered: 99,392 simulation rows, 69,574 used for training;
- validation and test: the same 14,909 + 14,909 SampleIDs in every run;
- physical and MuJoCo data were never used for training or model selection;
- online H0 refinement used the same fixed `offset_0p20` configuration.

## What the filter actually does

The filter is not random deletion.  It maps the simulated terminal position to
`floor([x_cm, y_cm, z_cm] / 0.1 cm)` and retains the first CSV row in each
occupied voxel.  The output was checked against this rule exactly.

- 100,000 samples occupy 99,392 terminal-position voxels.
- 604 voxels contain more than one sample.
- 600 of those voxels contain two samples and four contain three samples.
- 608 duplicate-voxel rows are removed (0.608% of the original data).

The removed rows are spatially non-random.  Their terminal z median is
23.267 cm versus 19.429 cm in the complete dataset, while their x-y radial
median is 9.481 cm versus 12.484 cm.  Duplicate samples are therefore
concentrated toward higher-z, smaller-radius, more nearly straight shapes.

## Matched results

Seed 42:

- filtered forward RMSE 0.764 mm versus unfiltered 0.773 mm;
- filtered physical mean/P90 3.227/5.466 mm versus unfiltered 3.562/6.358 mm;
- paired physical mean difference -0.335 mm, 95% CI [-0.489, -0.187];
- paired physical P90 difference -0.893 mm, 95% CI [-1.262, -0.375].

Seed 43:

- filtered forward RMSE 0.881 mm versus unfiltered 0.900 mm;
- filtered physical mean/P90 3.335/6.023 mm versus unfiltered 4.156/7.522 mm;
- paired physical mean difference -0.821 mm, 95% CI [-1.007, -0.635];
- paired physical P90 difference -1.500 mm, 95% CI [-2.022, -0.982].

Across the two seeds, the descriptive averages are:

- forward RMSE: filtered 0.822 mm, unfiltered 0.837 mm (1.7% lower);
- physical mean: filtered 3.281 mm, unfiltered 3.859 mm (15.0% lower);
- physical P90: filtered 5.744 mm, unfiltered 6.940 mm (17.2% lower);
- MuJoCo mean: filtered 4.367 mm, unfiltered 4.399 mm (0.7% lower);
- MuJoCo P90: filtered 9.499 mm, unfiltered 9.281 mm (2.3% higher).

Both physical matched-seed comparisons favor filtering, and their paired
bootstrap confidence intervals exclude zero.  The original filtered seed-42
result is therefore not explained by a single lucky initialization.

## Mechanistic interpretation

The defensible explanation is **spatial density reweighting**, with a related
regularization effect.  Under ordinary empirical-risk minimization, every row
has equal weight; consequently, terminal-position regions with multiple nearly
identical samples receive more aggregate gradient weight.  Voxel filtering
changes the effective objective toward approximately one vote per occupied
1 mm cell.  This can reduce redundant gradients from the dense, relatively
straight region and improve coverage of less frequent shapes, which is
consistent with the observed physical-domain gain.

Calling this simply "local overfitting" is plausible but stronger than the
evidence supports.  The current results show a density imbalance and a
repeatable physical generalization gain; they do not yet show that the network
memorized the duplicated voxels.  "Reduced local sampling bias and redundant
gradient weighting" is the safer paper wording.

The effect is also domain-specific.  MuJoCo mean changes little and MuJoCo P90
is slightly worse after filtering for both seeds.  Thus filtering should be
reported as improving physical transfer, not as universally improving every
metric.

## Controls needed for a causal claim

1. Randomly remove exactly 608 training rows while preserving the same
   validation/test sets.  If voxel filtering beats random deletion, the result
   is not merely caused by using fewer samples.
2. Train on all 100,000 rows using inverse voxel-occupancy sample weights.  If
   this matches voxel filtering, density reweighting is strongly supported.
3. Compare `first` against random within-voxel representative selection to
   rule out CSV-order effects.
4. Add matched seeds 44-46 for both filtered and unfiltered conditions before
   claiming a population-level training effect.

## Artifacts

- Filtered seed-43 checkpoint:
  `models/compact_0930_d192_l6_ff576_filtered_seed43/compact_0930_transformer.pt`
- Filtered seed-43 reports and arrays: `reports/filtered_seed43/`
- Four-run paired analysis: `reports/filtering_seed_comparison.json`
- Voxel-density audit: `reports/voxel_filter_density_analysis.json`
