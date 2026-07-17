# Paper reproduction guide

This guide reproduces the preprocessing, fold-contained conditional-GAN inference, feature extraction, and grading evaluation for *GAN-Derived Pseudo-Healthy References for CT Vertebral Fracture Grading: A Controlled Comparison With Observed-Height Morphometry*.

Commands assume the repository root as the working directory. Data and results are written under the Git-ignored `experiments/` directory.

## 1. Install and verify

Install PyTorch for the local platform, followed by `requirements.txt` and the editable package as described in the root README. Confirm the commands are registered:

```bash
biovertebra --help
biovertebra build-cohort --help
biovertebra extract-body --help
biovertebra straighten --help
biovertebra train-gan --help
biovertebra reproduce-paper --help
biovertebra paper1 --help
```

Worker counts in the examples are conservative. Adjust them to local CPU, RAM, and GPU resources.

## 2. Arrange the downloaded data

Download VerSe 2019 and VerSe 2020 from their official OSF releases and place their restructured split folders under:

```text
experiments/data/raw/verse_all/
├── 01_training/{rawdata,derivatives}/
├── 02_validation/{rawdata,derivatives}/
├── 03_test/{rawdata,derivatives}/
└── Genant_Fractures_thoracolumbar_reference.csv
```

The final CSV comes from the associated fracture-rating data release and is not redistributed here. Before processing, inspect the plan without writing outputs:

```bash
biovertebra build-cohort \
  --config biovertebra/preprocessing/verse/research_config.json \
  --dry-run
```

The official image releases contain scans that have no row in the separate fracture-rating CSV. The cohort builder records them in `QC_discovered_scans_without_label_row.csv` and excludes them from the labeled cohort; their presence is expected and does not stop the configured reproduction workflow.

## Automated resumable workflow

The numbered commands below can be run together through one isolated orchestrator. Review
`configs/paper1/end_to_end.yaml` and first inspect the resolved commands:

```bash
biovertebra reproduce-paper \
  --config configs/paper1/end_to_end.yaml \
  --dry-run
```

Then launch or resume the complete raw-data-to-evaluation workflow:

```bash
biovertebra reproduce-paper \
  --config configs/paper1/end_to_end.yaml \
  --resume
```

It records stage state in `experiments/outputs/end_to_end/state/` and appends separate
stdout/stderr logs in `experiments/outputs/end_to_end/logs/`. If a stage fails, fix the
reported cause and rerun with `--resume`; completed outputs are verified and skipped.
Deleting a failed stage's JSON state is safe, or use, for example,
`--reset-step 03_straighten`; neither action deletes outputs or logs. Fold training has
independent state and logs, so completed fold checkpoints are retained when another fold
fails. To train five folds concurrently on five GPUs, set these fields in the YAML:

```yaml
training:
  gpu_ids: [0, 1, 2, 3, 4]
  max_parallel_folds: 5
```

Each training process sees only its assigned physical GPU as logical `cuda:0`. The
following sections remain the authoritative expanded commands for manual execution.

## 3. Build and preprocess the cohort

### Build the labeled BIDS-style cohort

```bash
biovertebra build-cohort \
  --config biovertebra/preprocessing/verse/research_config.json \
  --num-workers 8
```

This produces the filtered subject tree at `experiments/data/processed/verse_subject_ready/` and the locally derived grade JSON at `experiments/data/processed/verse_subject_research_ready_report_v4/vertebra_data_local_clean_revised_v4.json`.

### Isolate vertebral bodies

```bash
biovertebra extract-body \
  --input-root experiments/data/processed/verse_subject_ready \
  --output-root experiments/data/processed/extract_body_only_from_seg \
  --method heuristic \
  --num-workers 8
```

Use `--dry-run` or `--report-only` first when adapting the command to a different cohort. The CLI also supports single-file input with `--input-seg` and optional `--input-ct`.

### Straighten and crop vertebrae

```bash
biovertebra straighten \
  --data-dir experiments/data/processed/extract_body_only_from_seg \
  --output-dir experiments/data/straightened/verse_all_straightened_256x256x64 \
  --json-path experiments/data/processed/verse_subject_research_ready_report_v4/vertebra_data_local_clean_revised_v4.json \
  --crop_size 256,256,64 \
  --clean_boundary_labels \
  --boundary_label_ratio 0.45 \
  --clean_fragments \
  --window -300 1200 \
  --out_ext .nii \
  --safe_mode \
  --smart_crop \
  --problematic_action warn \
  --num_workers 8
```

Run the same command with `--dry-run` to verify that the curated grade JSON resolves
309 scans and 3,598 vertebrae without performing interpolation. Do not add
`--auto_from_seg` for the paper reproduction: that mode intentionally processes every
label present in the segmentations instead of restricting output to the curated grade JSON.
Keep `--problematic_action warn`: the recorded run retained flagged crops and reported
their QC warnings instead of excluding them.
The resulting dataset root contains `CT/`, `label/`, and `mask_2d/` directly;
there is no additional `train/` directory because membership is defined by the fold JSONs.

## 4. Prepare patient-level folds

Build the recorded rotating folds: outer fold `k` is test, `(k+1) mod 5` is validation, and the other folds are training.

```bash
biovertebra prepare-folds \
  --grades experiments/data/processed/verse_subject_research_ready_report_v4/vertebra_data_local_clean_revised_v4.json \
  --folds reproduction_reference/folds/verse_all_predefined_folds.json \
  --output-root experiments/data/processed/paper1_folds
```

## 5. Train all five fold-specific generators

The following command trains folds 0 through 4 sequentially on the selected GPU. Each generator uses only Grade-0 vertebrae from that fold's training split and uses the rotating validation split for monitoring.

```bash
biovertebra train-gan \
  --config configs/paper1/gan_training.yaml
```

The complete expanded command represented by that config is:

```bash
biovertebra train-gan \
  --mode train \
  --dataroot experiments/data/straightened/verse_all_straightened_256x256x64 \
  --fold_root experiments/data/processed/paper1_folds \
  --folds all \
  --checkpoint_dir experiments/outputs/fold_models \
  --model_name paper1_generator \
  --direction BtoA \
  --vert_class normal --normal_min_grade 0 --normal_max_grade 0 \
  --batch_size 64 --eval_batch_size 5 --num_workers 20 \
  --n_epochs 1200 --n_epochs_decay 1000 \
  --save_every 20 --eval_every 15 \
  --lr 0.0002 --beta1 0.5 \
  --lambda_L1 50 --lambda_h 1 \
  --ct_l1_region fixed_band --height_source head \
  --edge_loss_source legacy_binary --mask_gan_source legacy_binary \
  --ignore_cam --ct_intensity_mode uint8 --no_validate_shapes \
  --gpu_ids 0
```

Do not add `--no_flip`: the recorded training used the dataset's random horizontal-flip augmentation. The fold JSON files produced in Section 4 have the same case-level train, validation, and test memberships as the recorded runs. Training remains stochastic, so retraining reproduces the recorded method and folds but is not expected to produce bitwise-identical weights; use the supplied checkpoints when exact paper inference weights are required.

The command writes these inference-compatible weights:

```text
experiments/outputs/fold_models/
├── paper1_generator_fold_0/latest_net_G.pth
├── paper1_generator_fold_1/latest_net_G.pth
├── paper1_generator_fold_2/latest_net_G.pth
├── paper1_generator_fold_3/latest_net_G.pth
└── paper1_generator_fold_4/latest_net_G.pth
```

Training all five models is expensive. To skip retraining and reproduce the downstream paper analysis, stage the supplied raw generator state dictionaries instead:

```bash
for FOLD in 0 1 2 3 4; do
  mkdir -p experiments/outputs/fold_models/paper1_generator_fold_${FOLD}/checkpoints
  cp reproduction_reference/model_weights/generator_fold_${FOLD}.pth \
    experiments/outputs/fold_models/paper1_generator_fold_${FOLD}/latest_net_G.pth
done
```

Checkpoint SHA-256 values are listed in `MODEL_CARD.md`.

To train only selected folds, use the expanded command with, for example, `--folds 3,4`, or make a local copy of the YAML and change its `folds` field.

## 6. Generate reconstructions

First inspect all planned fold/split/method jobs without running the GPU evaluator:

```bash
biovertebra generate-folds \
  --config configs/paper1/fold_generation/paper_reproduction.yaml \
  --dry-run
```

Then generate DTR, NIR, and CRR outputs for the train, validation, and test portions of every outer fold:

```bash
biovertebra generate-folds \
  --config configs/paper1/fold_generation/paper_reproduction.yaml \
  --resume
```

## 7. Run the primary fold-local and secondary OOF evaluations

```bash
biovertebra evaluate-generated \
  --generated_root experiments/outputs/fold_models/generated_paper1 \
  --resume --num_workers 8
```

Generation covers train, validation, and test cases with each fold-specific generator. The generated configs then run:

1. five fully fold-local evaluations, with generator and classifier fitting both contained by the same outer fold;
2. pooling of the held-out predictions followed by 1,000 patient-level bootstrap resamples;
3. the secondary sample-wise generator-blind out-of-fold reconstruction sensitivity analysis.

Individual downstream stages remain available through `biovertebra paper1 --stage ...`. Use `--force` only when intentionally replacing completed outputs.

## 8. Software-only smoke test

For a fast test that needs neither data nor a GPU:

```bash
biovertebra paper1 --config configs/paper1/smoke.yaml --stage all
```

This synthetic profile tests the downstream audit, feature, evaluation, and report paths. It intentionally disables raw-image preprocessing and GAN training/inference; those are verified on real inputs with the dry-run/report options above and by the full workflow.
