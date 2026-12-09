"""Conditional signed-distance/PCA/ridge shape reference for Paper 1."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from sklearn.utils.extmath import randomized_svd

FIXED = dict(k_in=32, k_out=32, ridge_alpha=1., grid=64, truncation_pixels=48.,
             slices_per_target=5, seed=42, crop_shape=[256, 256, 64],
             sample_target="filename_target_only", neighbor_labels="target_id_minus1_and_plus1_only",
             neighbor_presence="any_target_label_pixel", input_centering="each_neighbor_independent_SI_bbox_center",
             placement="observed_target_slice_SI_bbox_center", lateral_support="GAN_matched_central80percent_target_LR_range_including_internal_gaps",
             non_target_export="preserve_original_labels_clip_predicted_collisions",
             z_window_keep_ratio=.8, z_window_min_range_for_trim=5,
             missing_pattern="same_target_previous_completed_prediction_else_zero_no_other_pattern_or_vertebra",
             raw_empty_policy="valid_prediction_stays_zero_not_repaired_updates_previous_completed_prediction")
PATTERNS = {"both": (True, True), "minus1_only": (True, False), "plus1_only": (False, True)}
REGIONS = ("anterior", "middle", "posterior")
HEIGHTS = tuple("height_" + region + "_mm" for region in REGIONS)

def require_mask(labels, tid, shape=None):
    labels = np.asarray(labels)
    if (labels.ndim != 3 or not np.isfinite(labels).all()
        or not np.equal(labels, np.rint(labels)).all() or (labels < 0).any()):
        raise ValueError("Expected finite nonnegative integer three-dimensional labels")
    if shape is not None and tuple(labels.shape) != tuple(shape):
        raise ValueError("Unexpected label shape")
    if not (labels == tid).any():
        raise ValueError("Filename target absent; another vertebra must never replace it")
    return labels


def center_y(mask):
    rows = np.flatnonzero(np.asarray(mask, bool).any(axis=1))
    return None if not len(rows) else int((rows[0] + rows[-1] + 1) // 2)


def shift_rows(mask, shift):
    """Integer SI translation with zero padding; never wrap at crop boundaries."""
    mask = np.asarray(mask)
    out = np.zeros_like(mask)
    shift = int(shift)
    if abs(shift) >= mask.shape[0]:
        return out
    if shift > 0:
        out[shift:] = mask[:-shift]
    elif shift < 0:
        out[:shift] = mask[-shift:]
    else:
        out[:] = mask
    return out


def focused_target_window(labels, tid, keep_ratio=.8, min_range_for_trim=5):
    require_mask(labels, tid)
    if not np.isfinite(keep_ratio) or not 0 < keep_ratio <= 1 or not isinstance(min_range_for_trim, int) or min_range_for_trim <= 0:
        raise ValueError("Invalid center-focused LR window")
    available = np.flatnonzero(np.any(labels == tid, axis=(0, 1)))
    start, stop = int(available[0]), int(available[-1])
    length = stop - start + 1
    if length >= min_range_for_trim:
        kept = max(1, int(length * keep_ratio))
        start = int(start + (length - kept) // 2)
        stop = start + kept - 1
    return np.arange(start, stop + 1, dtype=int)


def stratified_target_slices(labels, tid, count=5, *, keep_ratio=.8, min_range_for_trim=5):
    require_mask(labels, tid)
    if not isinstance(count, int) or count <= 0:
        raise ValueError("Positive integer slice count required")
    window = focused_target_window(labels, tid, keep_ratio, min_range_for_trim)
    available = window[np.any(labels[:, :, window] == tid, axis=(0, 1))]
    if len(available) > count:
        available = available[np.linspace(0, len(available) - 1, count, dtype=int)]
    return available


class SdfCodec:
    """Ported truncated SDF/mean-cell downsampling/bilinear zero-level codec."""
    def __init__(self, height=256, width=256, grid=64, trunc=48.):
        if (height <= 0 or width <= 0 or grid <= 0 or height % grid or width % grid
            or not np.isfinite(trunc) or trunc <= 0):
            raise ValueError("Positive grid-divisible geometry and truncation required")
        self.height, self.width, self.grid, self.trunc = int(height), int(width), int(grid), float(trunc)

    def encode(self, mask):
        mask = np.asarray(mask, bool)
        if mask.shape != (self.height, self.width):
            raise ValueError("SDF input shape mismatch")
        if not mask.any():
            field = np.full(mask.shape, self.trunc, dtype=np.float32)
        elif mask.all():
            field = np.full(mask.shape, -self.trunc, dtype=np.float32)
        else:
            field = (distance_transform_edt(~mask) - distance_transform_edt(mask)).astype(np.float32)
            np.clip(field, -self.trunc, self.trunc, out=field)
        fh, fw = self.height // self.grid, self.width // self.grid
        return field.reshape(self.grid, fh, self.grid, fw).mean(axis=(1, 3)).astype(np.float32).ravel()

    def decode(self, vector):
        vector = np.asarray(vector, np.float32)
        if vector.size != self.grid ** 2 or not np.isfinite(vector).all():
            raise ValueError("Invalid SDF reconstruction vector")
        return cv2.resize(vector.reshape(self.grid, self.grid), (self.width, self.height),
                          interpolation=cv2.INTER_LINEAR) <= 0.


def scalar_features(levels, slices, n_sag):
    levels = np.asarray(levels, int).reshape(-1)
    slices, n_sag = np.asarray(slices, float).reshape(-1), np.asarray(n_sag, float).reshape(-1)
    if not (len(levels) == len(slices) == len(n_sag)) or ((levels < 8) | (levels > 25)).any():
        raise ValueError("Invalid level/slice feature arrays")
    if not np.isfinite(slices).all() or not np.isfinite(n_sag).all() or (n_sag <= 0).any() or (slices < 0).any() or (slices >= n_sag).any():
        raise ValueError("Invalid sagittal positions")
    u = slices / np.maximum(n_sag - 1., 1.)
    c = 2 * u - 1
    onehot = np.zeros((len(levels), 26), np.float32)
    onehot[np.arange(len(levels)), levels] = 1
    return np.column_stack([onehot, u, c * c, np.abs(c)]).astype(np.float32)


def pca_fixed(x, components, seed=42):
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Finite nonempty PCA matrix required")
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    k = min(int(components), min(x.shape) - 1)
    if k <= 0:
        return mean, np.zeros((x.shape[1], 0), np.float32)
    _, _, vt = randomized_svd(x - mean, n_components=k, n_iter=4, random_state=seed)
    return mean, np.ascontiguousarray(vt.T.astype(np.float32))


def fit_sdf_model(upper, lower, target, metadata, *, k_in=32, k_out=32, alpha=1., seed=42):
    """Array-based fixed fitter; no validation or outcome selection.

    Metadata columns: level, sagittal index, sagittal count, upper present,
    lower present. Inputs/targets are independently centered SDF vectors.
    """
    upper, lower, target = [np.asarray(x, np.float32) for x in (upper, lower, target)]
    metadata = np.asarray(metadata)
    if (not len(target) or target.ndim != 2 or upper.shape != target.shape or lower.shape != target.shape
        or metadata.shape != (len(target), 5) or not all(np.isfinite(x).all() for x in (upper, lower, target, metadata))):
        raise ValueError("Invalid aligned SDF training arrays")
    if not np.isin(metadata[:, 3:5], [0, 1]).all():
        raise ValueError("Neighbor availability indicators must be binary")
    if min(k_in, k_out) <= 0 or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid fixed capacity or regularization")
    models, counts = {}, {}
    for pattern, (up, lo) in PATTERNS.items():
        indices = np.flatnonzero((metadata[:, 3] == up) & (metadata[:, 4] == lo))
        counts[pattern] = len(indices)
        if not len(indices):
            continue
        inputs = np.concatenate(([upper[indices]] if up else []) + ([lower[indices]] if lo else []), axis=1)
        x_mean, x_comp = pca_fixed(inputs, k_in, seed)
        y_mean, y_comp = pca_fixed(target[indices], k_out, seed)
        scores = (inputs - x_mean) @ x_comp
        scalars = scalar_features(metadata[indices, 0], metadata[indices, 1], metadata[indices, 2])
        design = np.concatenate([scores, scalars], axis=1).astype(np.float32)
        targets = (target[indices] - y_mean) @ y_comp
        d_mean = design.mean(axis=0, dtype=np.float64).astype(np.float32)
        t_mean = targets.mean(axis=0, dtype=np.float64).astype(np.float32)
        dc, tc = (design - d_mean).astype(np.float64), (targets - t_mean).astype(np.float64)
        u, s, vt = np.linalg.svd(dc, full_matrices=False)
        coefficient = (vt.T @ ((s / (s * s + alpha))[:, None] * (u.T @ tc))).astype(np.float32)
        models[pattern] = dict(x_mean=x_mean, x_comp=x_comp, y_mean=y_mean, y_comp=y_comp,
                               coefficient=coefficient, d_mean=d_mean, t_mean=t_mean)
    if not models:
        raise ValueError("No healthy training slices with either adjacent label")
    return models, counts


def predict_sdf_vector(model, upper, lower, level, z, n_sag, pattern):
    if pattern not in PATTERNS:
        raise ValueError("Unknown availability pattern")
    up, lo = PATTERNS[pattern]
    inputs = np.concatenate(([upper] if up else []) + ([lower] if lo else []))
    score = (inputs - model["x_mean"]) @ model["x_comp"]
    design = np.concatenate([score, scalar_features([level], [z], [n_sag])[0]])
    target_scores = (design - model["d_mean"]) @ model["coefficient"] + model["t_mean"]
    result = model["y_mean"] + target_scores @ model["y_comp"].T
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite predicted shape")
    return result


def context_vectors(slice_labels, tid, codec):
    upper, lower = slice_labels == tid - 1, slice_labels == tid + 1
    has_up, has_lo = bool(upper.any()), bool(lower.any())
    pattern = "both" if has_up and has_lo else "minus1_only" if has_up else "plus1_only" if has_lo else None
    if pattern is None:
        return None, None, None
    center = slice_labels.shape[0] // 2
    upper = shift_rows(upper, center - center_y(upper)) if has_up else upper
    lower = shift_rows(lower, center - center_y(lower)) if has_lo else lower
    return codec.encode(upper), codec.encode(lower), pattern


def restore_target(labels, tid, models, codec):
    labels = require_mask(labels, tid)
    if labels.shape[:2] != (codec.height, codec.width):
        raise ValueError("Codec/crop geometry mismatch")
    unrestricted = np.zeros_like(labels, bool)
    stats = dict(target_positions=0, missing_neighbors=0, unfitted_pattern=0,
                 raw_empty_predictions=0, shifted_empty_predictions=0, collision_voxels=0,
                 collided_slices=0, target_voxels_clipped_by_placement=0,
                 localization_unavailable=0, previous_fake_fills=0, strict_zero_slices=0,
                 successful_prediction_slices=0, empty_previous_prediction_fills=0,
                 exported_empty_target=False, target_replaced_by_other_vertebra=False,
                 slice_actions=[])
    # Reset inside each target restoration; never carry a different target's mask.
    previous_prediction = None
    for z in focused_target_window(labels, tid):
        stats["target_positions"] += 1
        lb2d = labels[:, :, z]
        upper, lower, pattern = context_vectors(lb2d, tid, codec)
        anchor = center_y(lb2d == tid)
        reason = None
        if anchor is None:
            reason = "localization_unavailable"
        elif pattern is None:
            reason = "missing_neighbors"
        elif pattern not in models:
            reason = "unfitted_pattern"
        if reason is not None:
            stats[reason] += 1
            if previous_prediction is not None:
                unrestricted[:, :, z] = previous_prediction
                stats["previous_fake_fills"] += 1
                if not previous_prediction.any():
                    stats["empty_previous_prediction_fills"] += 1
                action = "previous_fake"
            else:
                stats["strict_zero_slices"] += 1
                action = "strict_zero"
            stats["slice_actions"].append(dict(z=int(z), action=action, reason=reason))
            continue
        predicted = codec.decode(predict_sdf_vector(models[pattern], upper, lower, tid, z, labels.shape[2], pattern))
        if not predicted.any():
            stats["raw_empty_predictions"] += 1
        shifted = shift_rows(predicted, anchor - codec.height // 2)
        stats["target_voxels_clipped_by_placement"] += int(predicted.sum() - shifted.sum())
        if not shifted.any():
            stats["shifted_empty_predictions"] += 1
        unrestricted[:, :, z] = shifted
        previous_prediction = shifted.copy()
        stats["successful_prediction_slices"] += 1
        stats["slice_actions"].append(dict(z=int(z), action="predicted_empty" if not predicted.any() else "predicted",
                                           reason="raw_decoded_empty" if not predicted.any() else ""))
    other = (labels > 0) & (labels != tid)
    collided = unrestricted & other
    stats["collision_voxels"] = int(collided.sum())
    stats["collided_slices"] = int(np.count_nonzero(collided.any(axis=(0, 1))))
    final = labels.astype(np.int32, copy=True)
    final[final == tid] = 0
    final[unrestricted & ~other] = tid
    if not np.array_equal(final[other], labels[other]):
        raise AssertionError("Non-target labels changed")
    stats["exported_empty_target"] = not bool((final == tid).any())
    return unrestricted, final, stats

def save_models(models, path):
    arrays = {pattern + "__" + name: array for pattern, model in models.items() for name, array in model.items()}
    np.savez_compressed(path, **arrays)


def load_models(path):
    with np.load(path, allow_pickle=False) as arrays:
        models = {}
        for key in arrays.files:
            pattern, name = key.split("__", 1)
            if pattern not in PATTERNS:
                raise ValueError("Invalid saved pattern")
            models.setdefault(pattern, {})[name] = arrays[key]
    return models
