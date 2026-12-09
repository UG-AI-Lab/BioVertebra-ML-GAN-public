# Grading comparisons from frozen models

This procedure reconstructs and measures references, fits the outer-fold grading models, and recomputes the paired confidence intervals. It covers both the original observed baseline and the measurement-matched observed control, along with the fixed-template, direct adjacent-height, and classifier comparisons. It uses frozen GAN checkpoints and recreates the statistical-shape controls locally. It does not retrain the GANs, reproduce the separate five-generator analyses, or redistribute the full image bank. Run all commands from the repository root.

## Inputs

1. Obtain the subject-based [VerSe 2019 and 2020 CT and supplied segmentations](https://github.com/anjany/verse#download) and the revised [thoracolumbar Genant annotations](https://doi.org/10.1007/s00330-026-12393-y) from the [annotation data release](https://osf.io/4skx2/). Use the restructured `dataset-verse19*.zip` and `dataset-verse20*.zip` archives, not the older challenge layout or grades. Extract the archives into separate `verse19` and `verse20` roots. Keep the official `rawdata/`, `derivatives/`, and `sub-*` folder names.
2. Run the preparation commands below, or provide the existing study crops and their local split-keyed grade JSON. The final crops are matched `SERIES_LEVEL.nii[.gz]` files under `CT/` and `label/`. Arrays are 256 × 256 × 64 (superior–inferior, anteroposterior, left–right) on an identity-affine, 1-mm grid. CT intensities are clipped to −300 to 1200 HU and mapped to [0, 255]. Do not pass native-space scans to `prepare` or window prepared CT a second time.
3. Download `paper1-gan-checkpoints-v2.tar.gz` from the [paper1-jbhi-v2 release](https://github.com/UG-AI-Lab/BioVertebra-ML-GAN-public/releases/tag/paper1-jbhi-v2). It contains 29 GAN weights. The installer verifies these and the one GAN already bundled with the demo to assemble all 30. Use a checkout of the corresponding release.

Cohort, grade, fold, classifier row order and decoded crop checksums are fixed. The included native series manifest maps public scan files to the study series identifiers without including grades. Cohort coverage and grades were verified for all 3,598 targets. Native-to-crop array agreement was verified on 32 targets across four series using the Linux numerical-library builds specified below. The full crop checksum still needs to pass on your system. A failed gate means the inputs differ from the study; differently prepared inputs can still be used with the single-case command when they meet its geometry contract.

## Install and run

For native-data preprocessing on Linux x86-64, start with the [tested Conda numerical builds](../reproduction_reference/jbhi/preprocessing-linux.yml). The standard pip wheels can produce different masks and CT voxels during body extraction and straightening, even at the same NumPy and SciPy versions. Starting from verified, prepared crops does not require rerunning those steps.

```bash
conda env create --file reproduction_reference/jbhi/preprocessing-linux.yml
conda activate biovertebra-study
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Before the reference jobs, install PyTorch 2.4.0 (platform-appropriate build) and torchvision 0.19.0 following the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Then install this repository using the study package constraints:

```bash
python -m pip install -e . -c reproduction_reference/jbhi/constraints.txt
```

### Prepare the data

Set the paths for the two unpacked releases and the revised annotation CSV. The native preparation chooses one copy of each recorded scan and verifies every target and grade. The first input root takes precedence for identical filenames across releases; the command does not merge or modify the downloads. Append `--check-only` to the `prepare-native` command to verify coverage without writing volumes.

```bash
verse19=experiments/downloads/verse19
verse20=experiments/downloads/verse20
annotations=experiments/downloads/Genant_Fractures_thoracolumbar_reference.csv
run=experiments/jbhi-cross-fitting
mkdir -p "$run"

python -m biovertebra.jbhi prepare-native --native-root "$verse19" --native-root "$verse20" \
  --annotations "$annotations" --workers 4 --output "$run/native"

biovertebra extract-body --input-root "$run/native/filtered" --output-root "$run/body" \
  --method heuristic --num-workers 4

biovertebra straighten --data-dir "$run/body" --output-dir "$run/crops" \
  --json-path "$run/native/grades.json" --straight_shape 128,128 --crop_size 256,256,64 \
  --window -300 1200 --out_ext .nii --clean_boundary_labels --boundary_label_ratio 0.45 \
  --clean_fragments --safe_mode --smart_crop --problematic_action warn --num_workers 4
```

This reads the supplied VerSe segmentation; it does not perform automatic segmentation. Allow disk space for the intermediate volumes. If the study crops already exist, skip these three preprocessing commands and set `crops` and `grades` below to their current locations.

```bash
run=experiments/jbhi-cross-fitting
archive=experiments/downloads/paper1-gan-checkpoints-v2.tar.gz
crops="$run/crops"
grades="$run/native/grades.json"
mkdir -p "$run"

python -m biovertebra.jbhi install-weights --archive "$archive" --output "$run/models"
python -m biovertebra.jbhi prepare --crops "$crops" --grades "$grades" --workers 4 --output "$run/prepared"
```

The partitions in the local grade JSON are from the dataset layout; the model evaluation uses the recorded patient-group assignment instead. Both series from a multiply scanned subject remain within one patient group. The included fold and row-order files contain no ratings.

### Run inference and measurement

For a single CUDA GPU:

```bash
set -euo pipefail
python -m biovertebra.jbhi list-jobs > "$run/models_to_run.txt"
while IFS= read -r job; do
  case "$job" in
    *.pth) device=cuda:0 ;;
    *.npz)
      device=cpu
      python -m biovertebra.jbhi fit-shape --crops "$crops" --prepared "$run/prepared" \
        --weights "$run/models" --model "$job"
      ;;
  esac
  python -m biovertebra.jbhi run-job --crops "$crops" --prepared "$run/prepared" \
    --weights "$run/models" --jobs "$run/jobs" --model "$job" --device "$device"
done < "$run/models_to_run.txt"
```

Each job measures only the targets from that reference model's two excluded groups. The CPU shape fitter uses only the Grade 0 targets from the other three groups, with deterministic slice selection and no outcome-based tuning. It verifies the regenerated weights against the study checksums before saving them. Use the numerical-library builds specified above; if the checksum differs, the command stops rather than treating a different fit as the study control.

GAN jobs can run independently on separate GPUs by dividing the GAN list and choosing `--device cuda:N`; run each job only once at a time. CPU GAN inference is possible but is not recommended for the full bank. Shape jobs can run independently on CPU. Completed jobs are checked on rerun; an interrupted job can be rerun without invalidating the others. Different hardware/library builds can produce small inference differences near a mask threshold.

### Reproduce the 16-feature observed-baseline comparison

```bash
python -m biovertebra.jbhi evaluate --prepared "$run/prepared" --jobs "$run/jobs" --output "$run/primary"
```

For outer test group `k`, a development target in group `j` uses the fit excluding `{k,j}`. A test target uses the fit excluding `{k,(k+1) mod 5}`. Reconstruction masks are measured before overlap with supplied neighboring labels is removed. A regional loss enters the classifier only if both masks have qualifying columns; a missing value is not zero loss. Median imputation, standardization, and the two linear SVMs are fitted only on the development groups. The binary task models G2+ directly rather than collapsing the ordinal prediction. The default evaluation uses 10,000 paired patient-clustered resamples, with 36 multiplicity-adjusted primary comparisons. Compare results with the [published-analysis aggregate reference tables](../reproduction_reference/jbhi/results/).

### Reproduce the measurement-matched comparisons

```bash
python -m biovertebra.jbhi prepare-controls --crops "$crops" --prepared "$run/prepared" \
  --workers 4 --output "$run/controls"
python -m biovertebra.jbhi evaluate-comparisons --prepared "$run/prepared" --controls "$run/controls" \
  --jobs "$run/jobs" --workers 4 --output "$run/comparisons"
```

`prepare-controls` measures the observed-only regional occupancy heights and the direct adjacent span ratios. It builds level-specific majority masks in each eligible fitting partition, translates them to each target without resizing, and measures them with and without height scaling. The level-normalized arm uses medians of the same observed measurements from Grade 0 targets of the corresponding pair-excluded fitting partition. The support-only arms use observed heights measured with the same support and regional availability as their GAN or statistical-shape relative losses.

The evaluation retains the published feature order and fits linear, fixed quadratic, and tuned RBF classifiers separately for four-grade agreement and direct G2+ detection. RBF tuning holds out one outer development group at a time. Reference features remain fixed during this search, so some reference fits can include Grade 0 targets from the inner validation group. The outer test group does not contribute to fitting or tuning. The output contains aggregate metrics, paired contrasts by comparison family, and confusion counts. See the [revision tables](../reproduction_reference/jbhi/results/revision/) for reference values.

The extended comparisons require the reference jobs to save both regional loss and observed height on identical support. If an earlier saved job contains only relative losses, run the reference jobs in a new output directory using this version. The 30 GAN checkpoints are unchanged.

Individual predictions are not written unless you pass `--include-predictions`. Keep data and outputs in a local, non-versioned directory. The metrics replay is for the primary occupancy-based height-loss operator; do not substitute the separate span-based supplementary measurements.
