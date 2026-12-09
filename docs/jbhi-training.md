# GAN training

The generator reconstructs a target vertebral body from a sagittal CT slice prepared with a 40-mm gap at the target location. Grade 0 labels identify the fitting targets; grades are not supplied to the generator as inputs. Each epoch samples one accepted, center-weighted sagittal slice per fitting target.

| Setting | Study protocol |
| --- | --- |
| Fitting and evaluation groups | Ten unordered pairs of the five patient groups were excluded in turn; each fit used only Grade 0 targets in the other three groups |
| Seeds | 42, 43, and 44 for each pair |
| Optimizer | Adam, initial learning rate `0.0002`, beta1 `0.5` |
| Batch size | 64, retaining the final partial batch |
| Schedule | 1,200 epochs at the initial rate, then 1,000 epochs of linear decay; use the checkpoint after epoch 2,200 |
| Selection | No early stopping or monitoring on the excluded groups |

## Training history of the demo checkpoint

The record below is for seed 42, with patient groups 1 and 2 excluded. This is the checkpoint supplied with the [VerSe demo](../examples/verse/README.md). It used 2,040 fitting targets (32 batches per epoch).

![CT reconstruction loss, coarse and refined mask Dice losses, and the learning-rate schedule over 2,200 epochs](../reproduction_reference/jbhi/training/seed_42_exclude_1_2.png)

Thin lines show the logged mean across batches in each epoch; bold lines show a trailing 25-epoch mean. The CT curve is the weighted sum of the two gap-restricted L1 terms. The mask curves display the soft-Dice loss terms before weighting (logged coarse and refined terms divided by 10 and 15, respectively). The dashed divider marks the start of learning-rate decay after epoch 1,200. These are fitting losses, not held-out reconstruction or grading performance.

The [epoch CSV](../reproduction_reference/jbhi/training/seed_42_exclude_1_2.csv) provides the logged learning rate, sample and batch counts, and the weighted loss terms plotted above. It contains no patient-level information. To regenerate the figure from the repository root after installing the package:

```bash
python reproduction_reference/jbhi/training/plot_history.py \
  --history reproduction_reference/jbhi/training/seed_42_exclude_1_2.csv \
  --output experiments/seed_42_exclude_1_2.png
```

The [reproduction guide](jbhi-reproduction.md) describes the held-out grading comparison using the released generators.
