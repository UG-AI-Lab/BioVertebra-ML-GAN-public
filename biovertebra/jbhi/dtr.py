"""Sagittal direct target restoration used in the Paper 1 comparison.

The assembled binary target used for morphometry is separate from the
multilabel export, which retains every supplied non-target label.
"""
from __future__ import annotations

import numpy as np


def load_generator(checkpoint, device):
    import torch
    from biovertebra.gan.networks.inpaint_networks import Generator

    model = Generator(dict(input_dim=1, ngf=32, input_pad_multiple=4, level_aware=False),
                      device.startswith("cuda"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("netG", state), strict=True)
    return model.to(device).eval()


def infer_target(model, ct, labels, target_id, device, *, batch_size=100):
    """Apply the study's 40-mm gap and same-target slice continuity rules."""
    import torch
    from biovertebra.evaluation import sagittal_eval as evaluator
    if ct.shape != labels.shape or ct.ndim != 3:
        raise ValueError("CT and labels must have the same three-dimensional grid")
    if not np.isfinite(ct).all() or not np.isfinite(labels).all():
        raise ValueError("Nonfinite input volume")
    raw_positions = np.flatnonzero(np.any(labels == target_id, axis=(0, 1)))
    if not len(raw_positions):
        raise ValueError("Filename target is absent; no other vertebra can replace it")
    z0, z1 = int(raw_positions[0]), int(raw_positions[-1])
    start, stop = evaluator._focused_z_window(z0, z1, .8, 5)
    center, length = (start + stop) // 2, z1 - z0 + 1
    reference = np.zeros(labels.shape, dtype=bool)
    generated_ct = np.zeros(ct.shape, dtype=np.float32)
    rows, prepared = [], []
    counters = dict(total_slices=stop-start+1, localization_failure=0, empty_prediction=0,
                    raw_network_empty=0, previous_fake=0, strict_zero=0, exception=0,
                    exception_events=0, not_attempted=0,
                    collision=0, collision_voxels=0, no_context=0)
    for z in range(start, stop+1):
        upper, lower = int((labels[:, :, z] == target_id-1).sum()), int((labels[:, :, z] == target_id+1).sum())
        row = dict(z=z, observed_target_pixels=int((labels[:, :, z] == target_id).sum()),
                   upper_neighbor_pixels=upper, lower_neighbor_pixels=lower, localized=None,
                   no_context=int(upper+lower == 0), raw_network_foreground_pixels=None,
                   finalized_target_pixels=None, action="pending", failure_reason="",
                   exception_type="", exception_message="")
        counters["no_context"] += row["no_context"]
        rows.append(row)
    for row in rows:
        z = row["z"]
        try:
            model_ct, model_labels, original_ct = evaluator._prepare_stage_inputs(
                ct[:, :, z], labels[:, :, z], device, ct_intensity_mode="uint8")
            ratio = torch.tensor([abs(z-center)/max(1,length)*2.0], device=device, dtype=torch.float32)
            item = evaluator._prepare_model_call(None, model_labels, model_ct, original_ct,
                        target_id, ratio, device, maxheight=40, ignore_cam=True, ct_intensity_mode="uint8")
            row["localized"] = item is not None
        except Exception as cause:
            counters["exception"] = 1
            counters["exception_events"] = 1
            counters["not_attempted"] = len(rows)-1
            for unexecuted in rows:
                unexecuted.update(action="not_attempted", failure_reason="case_stopped_before_model_execution")
            row.update(action="exception", failure_reason="slice_preparation_exception",
                       exception_type=type(cause).__name__, exception_message=str(cause))
            error = RuntimeError(f"Slice preparation failed at z={z}; no target output was committed")
            error.slice_rows, error.counters = rows, counters
            raise error from cause
        if item is not None:
            prepared.append((z, item))
    outputs = {}
    chunk = []
    try:
        for offset in range(0, len(prepared), max(1, batch_size)):
            chunk = prepared[offset:offset+max(1,batch_size)]
            items = [item for _, item in chunk]
            arguments = [torch.cat([item[key] for item in items], dim=0)
                         for key in ("ct_batch", "mask_batch", "cam_cond", "index_ratio", "vertebra_id")]
            with torch.inference_mode():
                _, masks, _, images, _, _, predicted_height = model(*arguments)
            if not all(bool(torch.isfinite(value).all()) for value in (masks, images, predicted_height)):
                raise FloatingPointError("Nonfinite model prediction")
            raw_sizes = (masks > .5).sum(dim=(1, 2, 3)).detach().cpu().tolist()
            for index, (z, item) in enumerate(chunk):
                segmentation, image, _ = evaluator._finalize_model_call(item, masks[index:index+1],
                                        images[index:index+1], predicted_height[index])
                outputs[z] = (np.asarray(segmentation) == target_id, image, int(raw_sizes[index]))
    except Exception as cause:
        # A single batched failure affects the attempted chunk. Later slices
        # were not executed; do not manufacture one exception per unrun slice.
        attempted = {z for z, _ in chunk if z not in outputs}
        counters["exception"] += len(attempted)
        counters["exception_events"] += 1
        for row in rows:
            if row["z"] in attempted:
                row.update(action="exception", failure_reason="unexpected_python_or_nonfinite_prediction",
                           exception_type=type(cause).__name__, exception_message=str(cause))
            elif row["localized"] and row["z"] not in outputs:
                row.update(action="not_attempted", failure_reason="case_stopped_before_model_execution")
                counters["not_attempted"] += 1
            elif row["z"] in outputs:
                target, _, raw_size = outputs[row["z"]]
                row.update(action="prediction_uncommitted", raw_network_foreground_pixels=raw_size,
                           finalized_target_pixels=int(target.sum()))
        # Attach structured details for the caller; do not manufacture output.
        error = RuntimeError("DTR inference failed; partial slices are not a completed target")
        error.slice_rows, error.counters = rows, counters
        raise error from cause
    previous_reference, previous_ct = None, None
    for row in rows:
        z = row["z"]
        if z not in outputs:
            counters["localization_failure"] += 1
            row["failure_reason"] = "no_target_component_at_least_50_pixels"
            if previous_reference is not None:
                reference[:, :, z], generated_ct[:, :, z] = previous_reference, previous_ct
                counters["previous_fake"] += 1
                row["action"] = "previous_fake"
            else:
                counters["strict_zero"] += 1
                row["action"] = "strict_zero"
        else:
            target, image, raw_size = outputs[z]
            reference[:, :, z], generated_ct[:, :, z] = target, image
            previous_reference, previous_ct = target.copy(), np.array(image, copy=True)
            row["raw_network_foreground_pixels"] = raw_size
            counters["raw_network_empty"] += int(raw_size == 0)
            counters["empty_prediction"] += int(not target.any())
            row["action"] = "predicted"
        row["finalized_target_pixels"] = int(reference[:, :, z].sum())
    other = (labels > 0) & (labels != target_id)
    collisions = reference & other
    counters["collision"] = int(np.count_nonzero(collisions.any(axis=(0, 1))))
    counters["collision_voxels"] = int(collisions.sum())
    safe_export = np.asarray(labels, dtype=np.int32).copy()
    safe_export[safe_export == target_id] = 0
    safe_export[reference & ~other] = target_id
    if not np.array_equal(safe_export[other], labels[other]):
        raise AssertionError("Non-target labels changed")
    for row in rows:
        row["collision_voxels"] = int(collisions[:, :, row["z"]].sum())
    return reference, safe_export, generated_ct, rows, counters
