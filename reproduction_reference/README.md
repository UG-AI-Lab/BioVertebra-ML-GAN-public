# Reproduction reference assets

This directory contains only non-image assets required to reuse or verify the published workflow:

```text
reproduction_reference/
├── folds/
│   └── verse_all_predefined_folds.json  # case ID -> test-fold number; no grades
├── model_weights/
│   └── generator_fold_{0..4}.pth
└── training_graphs/
    └── training_loss_fold_{0..4}.png
```

No CT, segmentation, Genant rating, or derived patient image is included. The fold file contains only case identifiers and fold assignments. Grades are generated locally from the separately obtained reference CSV.

To stage the supplied generators for the fold-local workflow:

```bash
for FOLD in 0 1 2 3 4; do
  mkdir -p experiments/outputs/fold_models/paper1_generator_fold_${FOLD}
  cp reproduction_reference/model_weights/generator_fold_${FOLD}.pth \
    experiments/outputs/fold_models/paper1_generator_fold_${FOLD}/latest_net_G.pth
done
```

Then follow [the full reproduction guide](../notes/reproduction_guide.md). Model hashes and limitations are documented in [MODEL_CARD.md](../MODEL_CARD.md).
