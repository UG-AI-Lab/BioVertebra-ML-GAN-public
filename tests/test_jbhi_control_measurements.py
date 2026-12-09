import numpy as np
import pandas as pd

from biovertebra.jbhi.comparison import CONTEXT, INCREMENTS, MEASUREMENT, arm_spec
from biovertebra.jbhi.control_measurements import HEIGHTS, fit_level_medians, fit_templates, operator_features, place, tight


def test_span_and_occupancy_distinguish_interior_gaps_without_changing_padding():
    mask = np.zeros((12, 15, 11), bool)
    mask[2:9, 2:11, 2:10] = True
    mask[4, 2:11, 2:10] = False
    assert operator_features(mask, False, False, False) == [7., 7., 7.]
    assert operator_features(mask, True, True, True) == [6., 6., 6.]
    assert operator_features(tight(mask).bits, True, True, True) == [6., 6., 6.]


def test_fitting_controls_exclude_test_and_recipient_groups_and_grades():
    rows, patches, heights = [], {}, []
    for fold in range(5):
        for grade in (0, 2):
            cid = f"group{fold}_{grade}_19"
            rows.append(dict(case_id=cid, true_grade=grade, patient_fold=fold, vertebra_level=19))
            remeasure = (10 + fold) if grade == 0 else 64
            if fold in (0, 1):
                remeasure = 100
            heights.append([remeasure] * 3)
            size = 2 if grade == 0 and fold not in (0, 1) else 6
            mask = np.ones((size, size, size), bool)
            patches[cid] = tight(place(mask, (1, 1, 1), shape=(9, 9, 9)))
    cohort = pd.DataFrame(rows)
    table = pd.DataFrame(heights, index=cohort.case_id, columns=HEIGHTS)
    assert fit_level_medians(cohort, table)[0, 1, 19].tolist() == [13., 13., 13.]
    template, offset = fit_templates(cohort, patches, (9, 9, 9))[0, 1, 19]
    assert int(template.sum()) == 8
    assert offset.tolist() == [0, 0, 0]


def test_main_contrast_families_and_combined_feature_order():
    core, extra = arm_spec()
    assert len(core) == 11 and len(INCREMENTS) * 2 * 3 == 42
    assert len(MEASUREMENT) * 3 == 39 and len(CONTEXT) * 4 * 3 == 108
    assert core["matched_joint25"][1][-6:] == [
        "template_loss_anterior", "template_loss_middle", "template_loss_posterior",
        "original_pre_rhlv", "original_mid_rhlv", "original_post_rhlv",
    ]
    assert extra["gan_support19"][2] and not extra["shape_support19"][2]
