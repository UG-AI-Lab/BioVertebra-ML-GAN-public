# Recorded result source tables

These small, de-identified tables are copied from the final analysis artifacts used for the manuscript. They are supplied so reported values can be audited without redistributing images, masks, grades, or case-level predictions.

- `controlled_classifier_grid_foldlocal.csv` and `controlled_classifier_grid_oof.csv`: controlled five-classifier audit. The manuscript rows select `linear_svm_balanced`, implemented with scikit-learn `LinearSVC`; HGB rows remain visible as provenance for the earlier exploratory classifier assignment.
- `scaling_sensitivity.csv`: source-style regional peak-scaling versus matched no-scaling analysis.
- `label_version_sensitivity.csv`: revised-versus-historical label sensitivity summary.
- `healthy_reconstruction_summary.csv`: Grade-0 reconstruction fidelity summary.

The exact plotted main-figure inputs are in `figures/`. Confidence intervals in the manuscript source tables use 1,000 patient-level bootstrap resamples.
