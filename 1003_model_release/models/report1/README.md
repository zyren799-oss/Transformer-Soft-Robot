# Report 1

`Report 1` is the public experiment name for the compact 2.305 M-parameter
Transformer trained from scratch on the unfiltered 100,000-sample legacy PCS
simulation dataset.

- Training data: simulation only
- Parameters: 2,305,734
- Architecture: `d_model=192`, 8 heads, 6 encoder layers, `ff_dim=576`
- Outputs: ten downstream disk centers and the terminal unit direction
- Split: the filtered model's validation and test SampleIDs are preserved;
  the 608 samples removed by 1 mm voxel filtering are added only to training
- Distillation: none

`report1_transformer.pt` is a stable symbolic link to the trained checkpoint.
Internal dataset names and date codes are not used in publication figures.
