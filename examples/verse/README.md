# VerSe demonstration

Run from the repository root:

```bash
python -m biovertebra.jbhi demo --output experiments/demo
```

`crop.npz` contains only two numeric arrays: windowed CT voxels and the corresponding multilabel vertebral-body mask on the 1-mm straightened grid. The target is VerSe vertebral label 19 of scan `sub-verse007`. The underlying scan comes from the official VerSe 2019 release. For the grading study, this target is in patient fold 1; the bundled generator excluded both folds 1 and 2 from fitting. The demonstration contains no fracture rating.

`preview.png` and `measurements.json` were produced with the bundled model on CPU. The left panel shows observed CT and the supplied target and adjacent masks. The middle panel displays the prepared CT image before the GAN, with the gap indicated; the gap mask and sagittal-position value also condition the network. The right panel shows generated appearance and estimated target boundary, with the observed boundary dotted for comparison. Regional heights use the three-dimensional masks and the study's peak scaling and support rules. This case illustrates operation, not grading accuracy or pre-fracture anatomy.

The demo command also writes `reference_mask.nii.gz` (the reference used for measurement), `reconstructed_labels.nii.gz` (the separate multilabel volume with non-target labels preserved), and `generated_slices_ct.nii.gz` (generated windowed intensities, not HU). The [training trace](../../docs/jbhi-training.md) documents the bundled checkpoint.

### Attribution and license

The image and supplied segmentation are adapted from the [Large Scale Vertebrae Segmentation Challenge (VerSe)](https://github.com/anjany/verse), [VerSe 2019 data release](https://doi.org/10.17605/OSF.IO/NQJYW): Sekuboyina et al., *VerSe: A Vertebrae Labelling and Segmentation Benchmark for Multi-detector CT Images*, Medical Image Analysis 73 (2021), 102166, [doi:10.1016/j.media.2021.102166](https://doi.org/10.1016/j.media.2021.102166). Original files: `dataset-verse19training/rawdata/sub-verse007/sub-verse007_ct.nii.gz` and `dataset-verse19training/derivatives/sub-verse007/sub-verse007_seg-vert_msk.nii.gz`.

Changes: body-only mask extraction; straightening, 1-mm resampling and target-centered cropping; CT windowing and 8-bit conversion; PNG display, annotations, and the generated reference overlay. No original image headers or acquisition metadata are bundled. The example arrays and preview image are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), separately from the software and checkpoint. The bundled `demo_generator.pth.gz` contains the checkpoint registered as `seed_42_exclude_1_2.pth` in the [model manifest](../../reproduction_reference/jbhi/models.json). The checksum refers to the uncompressed weights.
