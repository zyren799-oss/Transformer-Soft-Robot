# 1003 figure catalog

## Main figures

- `workspace_terminal_100k`: terminal workspace in x-z and y-z projections.
- `workspace_disks_grouped_100k`: workspace of disks 1-4, 5-8, and 9-11.
- `fine_tuning_convergence`: complete-data fine-tuning and fixed-validation loss.
- `training_strategy_comparison`: filtered, unfiltered-from-scratch, and 1003
  forward/physical/MuJoCo summary.
- `training_strategy_diskwise_forward_error`: mean and P90 forward error for
  every disk under the three training strategies.
- `forward_surrogate_comparison`: Transformer/MLP accuracy, runtime, and
  diskwise error against physical-model truth.
- `physical_state_estimation_comparison` and
  `physical_state_estimation_comparison_with_diskwise`: three-method physical
  error, runtime, and diskwise comparison (identical full versions).
- `physical_state_estimation_comparison_without_diskwise`: compact physical
  error/runtime version without the lower diskwise plot.
- `simulation_state_estimation_comparison`: three-method MuJoCo error, runtime,
  and diskwise comparison.
- `training_strategy_diskwise_state_estimation`: physical and MuJoCo diskwise
  comparison across the three Transformer training strategies.
- `state_estimation_error_cdf`: physical and MuJoCo disk-error distributions.
- `state_estimation_orientation_comparison`: terminal-direction mean and P90.
- `paired_model_effects_95ci`: paired bootstrap differences with 95% intervals.
- `physical_shape_examples`: four distinct physical configurations in one row,
  comparing Ground Truth, Transformer, and Transformer without terminal sensing.
- `simulation_shape_examples`: four representative MuJoCo 3-D previews.

`1003_main_figures.pdf` combines the main figures above and includes both
physical-result layouts (the full version and the compact version without the
diskwise subplot). The `_with_diskwise` file is an explicit alias of the full
`physical_state_estimation_comparison` figure and is not duplicated in the
combined PDF.

## Complete 3-D previews

- `physical_all_previews/`: 35 physical captures, four cases per page, 12 pages.
- `simulation_all_previews/`: 128 MuJoCo cases, four cases per page, 32 pages.

Each individual page is available as PDF and 400-dpi PNG. Each directory
also contains a multipage PDF and a JSON manifest that maps every subplot to its
source case and method-specific mean/P90/maximum disk error.
