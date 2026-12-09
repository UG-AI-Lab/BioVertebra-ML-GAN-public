# BioVertebra Counterfactual Evaluation Package (`biovertebra.paper1`)

This subpackage documents the separate five-fold workflow. Use the [primary comparison guide](../../docs/jbhi-reproduction.md) to reproduce the study based on the 30 pair-excluded GANs.

This sub-package implements the generative pseudo-healthy reference reconstruction and downstream morphometric evaluation workflows. It enables benchmarking observed vertebral height (Real-Height Morphometry Baseline) against five distinct GAN-derived relative height loss readouts under identical folds, classifier, and patient-paired bootstrap evaluation.

---

## 1. Feature Families & Readout Mappings

The following six canonical feature families evaluated in the manuscript are registered and configured:

### A. Real-Height Morphometry Baseline (`real_height`)
*   **Paper Name:** **Real-Height Morphometry Baseline** (Short: **No pseudo-healthy reference**)
*   **Features (16):** 13 height/volume/bounding-box observed measurements, vertebral level, and thoracic/lumbar region covariates.
*   **Role:** The baseline representing observed anatomy alone, without any reference to a generated pseudo-healthy vertebra.

### B. HealthiVert-style Three-Region RHLV (`original_healthivert_rhlv_svm`)
*   **Paper Name:** **HealthiVert-style Three-Region RHLV**
*   **Features (6):** 3 signed regional height-loss features (anterior, middle, posterior) computed using the Union Bounding Box from the original formulation, plus 3 spinal covariates.

### C. Real-Height + Three-Region RHLV (`real_height_plus_original_healthivert`)
*   **Paper Name:** **Real-Height + Three-Region RHLV**
*   **Features (19):** All 16 features from the **Real-Height Morphometry Baseline** combined with the 3 signed regional RHLV features from the HealthiVert-style baseline.
*   **Role:** Main nested incremental-value contrast.

### D. Core-Plateau RHLV (`optimized_rhlv_svm`)
*   **Paper Name:** **Core-Plateau RHLV**
*   **Features (5):** 3 regional RHLV features extracted from the 65%-of-peak core plateau of the vertebral body, plus focal RHLV max and global height loss (no spinal covariates).

### E. AP-LR RHLV (`robust_lr_rhlv_svm`)
*   **Paper Name:** **AP-LR RHLV**
*   **Features (19):** 16 localized left-right and sagittal window height-loss features (capturing lateral asymmetry, wedge, and biconcavity profiles) plus 3 spinal covariates.

### F. Aligned Three-Region RHLV + QC (`legacy_aux_rhlv_svm`)
*   **Paper Name:** **Aligned Three-Region RHLV + QC**
*   **Features (13):** 3 aligned regional RHLV features, left-right asymmetry, 6 reconstruction/validity descriptors, and 3 spinal covariates.

---

## 2. Model Training & Validation

The controlled readouts use class-balanced scikit-learn `LinearSVC` with patient-level five-fold evaluation. Normalization and median imputation are fitted within each training partition. Bootstrapped 95% confidence intervals use 1,000 patient-level resamples.

---

## 3. Running the Pipeline

Run the synthetic downstream smoke test with:

```bash
# Synthetic smoke verification
biovertebra paper1 --config configs/paper1/smoke.yaml --stage all
```

The raw-data, five-fold GAN training, reconstruction, and evaluation sequence is documented in the [original workflow](../../notes/reproduction_guide.md).
