# Study reference assets

- [Native series manifest](jbhi/native_series.tsv): the public scan files corresponding to the retained study series.
- [Patient-group assignments](folds/verse_all_predefined_folds.json) and [feature row order](jbhi/feature_order.json): the 3,598 vertebral targets and their assigned groups and analysis order, with no fracture ratings.
- [Model manifest](jbhi/models.json) and [input checksums](jbhi/study_inputs.json): verify the frozen GAN bank and the prepared study inputs, and check locally fitted statistical-shape controls.
- [Aggregate results](jbhi/results/) and [training history](jbhi/training/): results from the primary comparison and a numerical fitting trace for the demo checkpoint.

See the [primary study reproduction guide](../docs/jbhi-reproduction.md) for data preparation, checkpoint installation, and evaluation.
