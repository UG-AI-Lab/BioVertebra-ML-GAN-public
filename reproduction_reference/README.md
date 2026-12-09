# Study reference assets

- [Patient-group assignments](folds/verse_all_predefined_folds.json): registered targets and group numbers, with no fracture ratings.
- [Model manifest](jbhi/models.json) and [input checksums](jbhi/study_inputs.json): verify the frozen GAN bank and the prepared study inputs, and check locally fitted statistical-shape controls.
- [Aggregate results](jbhi/results/) and [training history](jbhi/training/): results from the primary comparison and a numerical fitting trace for the demo checkpoint.

See the [primary study reproduction guide](../docs/jbhi-reproduction.md) for data preparation, checkpoint installation, and evaluation.
