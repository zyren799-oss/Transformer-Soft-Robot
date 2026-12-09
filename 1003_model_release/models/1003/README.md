# 1003 model

`1003` is the publication-independent project name for the 2,305,734-parameter
Transformer initialized from the best 1 mm voxel-filtered checkpoint and then
fine-tuned on the complete 100,000-row simulation dataset.

- Initialization: exact trained weights and standardizers from the best
  filtered seed-42 model
- Training data: simulation only
- Fine-tuning rows: 70,182
- Validation/test rows: 14,909 / 14,909 fixed SampleIDs
- Best fine-tuning epoch: 90 of 100
- Initial/best validation loss: 0.0144842 / 0.0112099
- Training time: 607.9 s
- Parameters: 2,305,734

`1003_transformer.pt` is a self-contained copy of the trained checkpoint.
