# BioVertebra-ML-GAN

BioVertebra estimates a pseudo-healthy vertebral reference from surrounding anatomy in a straightened CT crop. The estimated mask is compared with the observed vertebral body to measure anterior, middle, and posterior height discrepancies.

![A real VerSe example showing the observed CT, the CT input with its 40-mm gap, and the estimated reference outline, with regional heights below](examples/verse/preview.png)

*Bundled VerSe example. The percentages are signed height losses relative to the estimated reference. The measurements use the 3-D masks, not just the displayed sagittal slice.*

## Run the demo

From the repository root, create an environment and run the bundled crop and checkpoint on CPU. No separate dataset or model download is required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -c reproduction_reference/jbhi/constraints.txt
python -m biovertebra.jbhi demo --output experiments/demo
```

The output includes the binary reference mask, a multilabel volume preserving the adjacent labels, generated CT slices, a preview, and regional measurements. See the [example notes](examples/verse/README.md) for file descriptions and data attribution. To use your own prepared CT and segmentation pair, run `python -m biovertebra.jbhi reconstruct --help`. The generator does not segment native scans, predict fracture grades, or recover verified pre-fracture anatomy.

## Training

Each generator was fitted to Grade 0 targets from three of the five patient groups. All ten excluded pairs were used across three random seeds, yielding 30 generators. Each fit used the final checkpoint of a fixed 2,200-epoch schedule. [Training details and curves](docs/jbhi-training.md) show the fitting losses and learning rate for the same checkpoint used in the demo.

<details>
<summary>Training curves for the demo checkpoint</summary>

![CT and mask reconstruction losses and the learning-rate schedule for the demo generator](reproduction_reference/jbhi/training/seed_42_exclude_1_2.png)

These curves show fitting losses, not held-out performance. The [epoch data](reproduction_reference/jbhi/training/seed_42_exclude_1_2.csv) are available as CSV.

</details>

## Reproduce the study

This repository accompanies *Morphometric Measurement and Pseudo-Healthy References for CT Vertebral Fracture Grading: A Controlled Comparison*.

- [Study reproduction](docs/jbhi-reproduction.md): prepare the VerSe cohort, generate held-out references, and reproduce the original and measurement-matched grading comparisons.
- [Model release](https://github.com/UG-AI-Lab/BioVertebra-ML-GAN-public/releases/tag/paper1-jbhi-v2): 29 checkpoint files plus the demo checkpoint already in the repository. See the [checksums](reproduction_reference/jbhi/models.json) and [model card](MODEL_CARD.md).
- [Cohort and folds](reproduction_reference/README.md): the scan manifest, vertebral target assignments, and study input checksums.
- [Aggregate results](reproduction_reference/jbhi/results/): paired estimates, confusion counts, and the region-measurement and classifier sensitivity analyses.

Use `biovertebra jbhi` for these analyses. The `reproduce-paper` command runs a separate, historical five-generator workflow and does not reproduce the results reported here.

For research use. See the [software license](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md), and [VerSe example attribution](examples/verse/README.md#attribution-and-license). The full CT cohort, fracture ratings, and individual study predictions are not distributed here.
