# Original feature comparison: aggregate results

These tables contain no individual predictions or fracture ratings. They describe the patient-level cross-fitted analysis on 3,598 vertebrae from 307 patients.

The [revision tables](revision/) cover the measurement-matched observed control, deterministic reference controls, and classifier and measurement sensitivities. They use the same held-out cohort and existing GAN checkpoints.

- `observed16` uses observed morphometry alone; `gan` and `sdf` add the same three regional height-loss features, using GAN and statistical-shape references, respectively.
- `primary_seed_specific_metrics.csv` reports each GAN seed and its fixed comparators; `primary_seed_mean_metrics.csv` averages the seed-specific estimators. Pooled non-interpolated average precision and within-fold positive-count-weighted average precision are distinct.
- `primary_paired_contrasts.csv` contains paired patient-bootstrap intervals. The 36-comparison adjustment covers three declared contrasts, QWK, direct G2+ sensitivity and pooled AP, across three seeds and their mean. Bounds for other metrics are pointwise.
- Grade-specific outcomes distinguish the four-class classifier from the separate G2+ classifier. In the latter, Grades 0–1 are negative and Grades 2–3 are positive.

![Paired effects on quadratic weighted kappa, G2+ sensitivity, and average precision](primary_paired_contrasts.png)
