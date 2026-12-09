# Model card: BioVertebra-ML-GAN

## Models and intended use

The release provides 30 conditional GAN checkpoints for estimating vertebral reference masks from CT context. Each of the ten unordered pairs of five VerSe patient groups was excluded from fitting at each of three seeds (42, 43, 44). The corresponding generators were fitted on Grade 0 targets from the other three groups. Each used the final checkpoint of the fixed 2,200-epoch schedule.

The [model manifest](reproduction_reference/jbhi/models.json) gives fitting and excluded groups, checksums, and the checkpoint used by the bundled example. The [training record](docs/jbhi-training.md) documents the schedule and illustrates the fitting history of that checkpoint. Statistical-shape controls in the primary study are rebuilt from their corresponding fitting groups; no shape weights are shipped.

## Inputs and outputs

- **Input:** a straightened 1-mm CT crop with a supplied vertebral-body segmentation identifying the target. CT values were clipped to −300 to 1,200 HU, mapped to 8-bit values, and normalized when passed to the generator. The model operates on sagittal slices conditioned on the prepared CT, inpainting mask, and sagittal position.
- **Output:** generated CT appearance and an estimated target mask. The supplied non-target labels are preserved in the exported multilabel volume. Research morphometry compares the estimated and observed target masks; separate classifiers evaluate the grading task.
- **Evaluation:** the revised primary study included 3,598 targets from 307 patients. [Study reproduction](docs/jbhi-reproduction.md) describes which checkpoints to use for held-out predictions. The [aggregate results](reproduction_reference/jbhi/results/) describe cohort performance, not the expected performance of any individual model on an arbitrary external scan.

## Limitations

The model depends on supplied segmentations and localization. It does not impose consistency across the full 3-D volume. The estimated anatomy is a reference, not an observation of the same vertebra before fracture. The generator does not predict a Genant grade and is not for clinical use.

## Data provenance

The study used the public [VerSe 2019 and 2020 releases](https://github.com/anjany/verse) and the [revised Genant ratings](https://osf.io/4skx2/). The [cropped example and preview](examples/verse/README.md#attribution-and-license) are attributed and distributed under the source dataset license. The full CT datasets and fracture ratings are not redistributed.
