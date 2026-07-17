# Local data and outputs

This directory is the workspace for downloaded data, derived cohorts, checkpoints, and evaluation outputs. Its contents are ignored by Git; only this README is tracked.

Expected paper-reproduction layout:

```text
experiments/
├── data/
│   ├── raw/verse_all/
│   │   ├── 01_training/{rawdata,derivatives}/
│   │   ├── 02_validation/{rawdata,derivatives}/
│   │   ├── 03_test/{rawdata,derivatives}/
│   │   └── Genant_Fractures_thoracolumbar_reference.csv
│   ├── processed/
│   │   ├── verse_subject_ready/
│   │   ├── verse_subject_research_ready_report_v4/
│   │   └── extract_body_only_from_seg/
│   └── straightened/verse_all_straightened_256x256x64/{CT,label,mask_2d}/
└── outputs/
    ├── models/
    └── evaluations/runs/
```

See [the reproduction guide](../notes/reproduction_guide.md) for exact commands. Do not use `git add -f` on data or output files.
