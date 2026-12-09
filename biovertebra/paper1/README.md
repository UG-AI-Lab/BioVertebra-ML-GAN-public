# Historical five-generator evaluation workflow

This subpackage documents a separate five-generator workflow. It is not the reproduction entry point for the JBHI manuscript. Use the [JBHI reproduction guide](../../docs/jbhi-reproduction.md) for the 30 pair-excluded GANs and the comparisons reported in the manuscript.

The historical workflow compares observed morphometry against several GAN-derived height-loss representations.

---

## 1. Feature Families & Readout Mappings

The historical configuration registers six feature families:

### A. Real-Height Morphometry Baseline (`real_height`)
*   **Features (16):** 13 height/volume/bounding-box observed measurements, vertebral level, and thoracic/lumbar region covariates.
*   **Role:** The baseline representing observed anatomy alone, without any reference to a generated pseudo-healthy vertebra.

### B. HealthiVert-style Three-Region RHLV (`original_healthivert_rhlv_svm`)
*   **Features (6):** 3 signed regional height-loss features (anterior, middle, posterior) computed using the Union Bounding Box from the original formulation, plus 3 spinal covariates.

### C. Real-Height + Three-Region RHLV (`real_height_plus_original_healthivert`)
*   **Features (19):** All 16 features from the **Real-Height Morphometry Baseline** combined with the 3 signed regional RHLV features from the HealthiVert-style baseline.

### D. Core-Plateau RHLV (`optimized_rhlv_svm`)
*   **Features (5):** 3 regional RHLV features extracted from the 65%-of-peak core plateau of the vertebral body, plus focal RHLV max and global height loss (no spinal covariates).

### E. AP-LR RHLV (`robust_lr_rhlv_svm`)
*   **Features (19):** 16 localized left-right and sagittal window height-loss features (capturing lateral asymmetry, wedge, and biconcavity profiles) plus 3 spinal covariates.

### F. Aligned Three-Region RHLV + QC (`legacy_aux_rhlv_svm`)
*   **Features (13):** 3 aligned regional RHLV features, left-right asymmetry, 6 reconstruction/validity descriptors, and 3 spinal covariates.

---

## 2. Model Training & Validation

In this historical workflow, the readouts use class-balanced scikit-learn `LinearSVC` with patient-level five-fold evaluation. Normalization and median imputation are fitted within each training partition. This workflow uses 1,000 patient-level bootstrap resamples; the JBHI workflow is configured separately.

---

## 3. Running the Pipeline

Run the synthetic downstream smoke test with:

```bash
# Synthetic smoke verification
biovertebra paper1 --config configs/paper1/smoke.yaml --stage all
```

The raw-data, five-fold GAN training, reconstruction, and evaluation sequence is documented in the [original workflow](../../notes/reproduction_guide.md).
