# Measurement and classifier comparisons

These aggregate tables accompany the integrated revision of the manuscript. All analyses use the same 3,598 vertebrae from 307 VerSe patients. The GAN checkpoint bank is unchanged.

| Files | Comparison |
| --- | --- |
| `matched_*` | Observed and reference-augmented feature sets under the linear and fixed quadratic classifiers, including paired results and confusion counts. |
| `measurement_paired_contrasts.csv` | Paired comparisons using matched observed measurements, level normalization, and observed measurements on reference-defined support. |
| `reference_controls_*`, `combined_reference_*` | Fixed-template, direct adjacent-height, and combined GAN–template feature comparisons. |
| `operator_audit_*` | Successive changes to the observed height operator and the fixed template's scaling sensitivity. |
| `rbf_audit_*` | Grading and diagnostic performance with an RBF classifier tuned within the outer development sets. |

The paired uncertainty estimates reuse 10,000 patient-clustered resamples, with multiplicity adjustment within each specified comparison family. These files contain no individual predictions or annotations. To regenerate the grading comparisons, follow the [reproduction guide](../../../../docs/jbhi-reproduction.md).

The tables preserve the values used in the manuscript. In a verification replay, the main feature-addition and RBF analyses matched the archived results. The operator sensitivity matched a fresh run of the original analysis code, with a maximum absolute difference of 0.00015 from the archived paired AP estimates and bounds; no adjusted interval changed its conclusion.
