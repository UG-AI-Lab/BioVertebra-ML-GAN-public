# Model Card: BioVertebra Sagittal GAN Reconstruction

This model card describes the details, performance, and validation of the sagittal generative adversarial network (GAN) used for pseudo-healthy vertebral reconstruction in the paper:  
*"GAN-Derived Pseudo-Healthy References for CT Vertebral Fracture Grading: A Controlled Comparison With Observed-Height Morphometry"*

---

## Model details

- **Model Family:** Conditional Generative Adversarial Network (cGAN / Pix2Pix).
- **Architecture:** Customized coarse-to-fine contextual-attention generator with coarse and refined CT outputs, coarse and refined segmentation heads, and two height heads (32 base filters). Training uses three PatchGAN discriminators for full CT, reconstructed mask, and a local CT band.
- **Input/Output:** Sagittal slices of straightened vertebral CT crops ($256 \times 256$). Preprocessing clips HU to $[-300,1200]$, maps the saved crops to uint8 $[0,255]$, and the model normalizes those values to $[-1,1]$.
- **Inference Pipeline Modes:**
  - **Direct Target Restoration (DTR):** Target vertebra is reconstructed independently from surrounding context.
  - **Neighbor-First Iterative Restoration (NIR):** Neighborhood vertebrae are reconstructed first, and the resulting context is used to refine the target.
  - **Context-Refined Restoration (CRR):** Iterative refinement of both neighbor and target vertebrae.

---

## Intended use

- **Intended Research Use:** Estimating an observed patient-conditioned "healthy" template for segmented vertebrae on CT to compute relative-height-loss (RHLV) morphometric measurements.
- **⚠️ Non-Clinical Device Disclaimer:** This software and its pretrained models are intended **for research use only**. They have not been cleared or approved by the FDA or any other regulatory body for clinical diagnostic use, and must not be used as a clinical medical device.

---

## Training data and scope

- **Dataset:** 307 patients (309 scans, 3,598 vertebrae) constructed from the public VerSe 2019 and 2020 datasets.
- **Supervision:** The generator was trained **strictly on observed Grade 0 (healthy) vertebrae**. During training, the target vertebra is masked out, and the model is supervised to reconstruct its healthy mask using the local context. The model does not receive fracture grades and cannot classify fractures directly.

---

## Limitations and cautions

1.  **Segmentation Dependency:** The model requires high-quality reference segmentations of the vertebral bodies. Errors in segmentation will propagate directly to the reconstruction.
2.  **2D Slice Processing:** Slices are processed independently along the sagittal axis. The model does not enforce full 3D spatial consistency across slices.
3.  **Anatomical Counterfactual:** Because true pre-fracture anatomy is unavailable for fractured cases, the reconstructed mask is a *pseudo-healthy reference template*, not a true counterfactual ground-truth.

---

## Pretrained checkpoints and SHA-256 checksums

The pretrained generators for each of the 5 cross-validation folds are located under `reproduction_reference/model_weights/`. Their SHA-256 checksums are:

| Fold | Checkpoint Filename | SHA-256 Checksum |
| :--- | :--- | :--- |
| **Fold 0** | `generator_fold_0.pth` | `eb52b319f35c07f8597f4fbd52e8193726f6a09792b0d41aec82f4c73a5121b7` |
| **Fold 1** | `generator_fold_1.pth` | `2aa4af04b2ac10d3395e8df3870baba3b1d6f3ca45114e651b470cb92dd730f8` |
| **Fold 2** | `generator_fold_2.pth` | `ba03879d3d6a1baf7b0760003ae52085378fba3b99421a2a92a24e154739cd03` |
| **Fold 3** | `generator_fold_3.pth` | `fca0c5e80ade3d3669f68e924a47464ca68da1f55fc37aff097bb339d38d9ef6` |
| **Fold 4** | `generator_fold_4.pth` | `d871779442d84768a762ff45d8cbfc774da09bd83dd02355f7fbe57dc5f2cbe6` |

---

## Dataset provenance and redistribution notice

The training data and reference annotations were derived from the public **Large Scale Vertebral Body Segmentation Challenge (VerSe 2019 & 2020)**.
- **Reference Standard Labels:** Based on the revised reference ratings published by Riedel et al.
- **Redistribution:** Image datasets and segmentations are subject to their respective OSF creative commons licenses. This repository does not redistribute raw image datasets; instructions for downloading raw volumes are provided in the root README.
