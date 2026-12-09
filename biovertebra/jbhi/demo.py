"""Single-target model inference, numeric measurements, and a visual preview."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import nibabel as nib
import numpy as np

from .data import REGIONS, SHAPE, crop_digest, load_crop, read_json, regional_losses, write_json
from .dtr import infer_target, load_generator
from .weights import read_demo_model


def _conditioning(ct, labels, target, z):
    import torch
    from biovertebra.evaluation import sagittal_eval as evaluator

    original, processed_labels, display = evaluator._prepare_stage_inputs(
        ct[:, :, z], labels[:, :, z], "cpu", ct_intensity_mode="uint8")
    # Relative sagittal position conditions the network but does not change the image or gap.
    prepared = evaluator._prepare_model_call(None, processed_labels, original, display, target,
                                              torch.zeros(1), "cpu", maxheight=40, ignore_cam=True,
                                              ct_intensity_mode="uint8")
    if prepared is None:
        return None, None
    conditioned = (prepared["ct_batch"].squeeze().numpy() + 1) * (255. / 2)
    return conditioned, prepared["mask_batch"].squeeze().numpy() > .5


def _preview(ct, labels, target, reference, generated, rows, z, heights, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    obs, ref = labels[:, :, z] == target, reference[:, :, z]
    context = np.isin(labels[:, :, z], [target - 1, target + 1])
    network_ct, gap = _conditioning(ct, labels, target, z)
    support = obs | ref | context
    yy, xx = np.nonzero(support)
    xs = (max(0, xx.min() - 9), min(SHAPE[1], xx.max() + 10))
    ys = (max(0, yy.min() - 8), min(SHAPE[0], yy.max() + 9))
    if gap is not None:
        gap_rows = np.flatnonzero(gap.any(axis=1))
        if len(gap_rows):
            ys = (max(0, min(ys[0], gap_rows[0] - 26)), min(SHAPE[0], max(ys[1], gap_rows[-1] + 27)))

    white, cyan, ochre = "#f7f7f7", "#36d0fa", "#f5c454"
    fig = plt.figure(figsize=(9.0, 5.0), layout="constrained", facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[4.2, 1.28])
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for ax, title in zip(axes, ("Observed CT", "GAN input · 40-mm gap", "GAN-estimated reference")):
        ax.set_title(title, fontsize=12, fontweight="semibold")
        ax.set(xlim=xs, ylim=ys, xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(False)

    def outline(ax, mask, color, style="-", width=1.4):
        if mask.any() and not mask.all():
            ax.contour(mask, levels=[0.5], colors=[color], linestyles=[style], linewidths=width)

    axes[0].imshow(ct[:, :, z], origin="lower", cmap="gray", vmin=25, vmax=220)
    outline(axes[0], context, ochre, "--", 1.0)
    outline(axes[0], obs, white)
    if network_ct is not None:
        axes[1].imshow(network_ct, origin="lower", cmap="gray", vmin=25, vmax=220)
        outline(axes[1], gap, ochre, "--", 1.1)
    else:
        axes[1].text(.5, .5, "No network call\non this slice", transform=axes[1].transAxes,
                     ha="center", va="center")
    if any(row["z"] == z and row["action"] in ("predicted", "previous_fake") for row in rows):
        axes[2].imshow(generated[:, :, z], origin="lower", cmap="gray", vmin=25, vmax=220)
        outline(axes[2], obs, white, ":", 1.05)
        outline(axes[2], ref, cyan, "-", 1.6)
    else:
        axes[2].text(.5, .5, "No reconstructed slice", transform=axes[2].transAxes,
                     ha="center", va="center")
    axes[0].plot([xs[0] + 3, xs[0] + 13], [ys[0] + 5] * 2, color=white, lw=2.2)
    axes[0].text(xs[0] + 8, ys[0] + 7, "10 mm", color=white, ha="center", fontsize=8)

    summary = fig.add_subplot(grid[1, :])
    summary.set_axis_off()
    summary.legend(handles=[
        Line2D([], [], color="#464749", lw=1.7, label="Observed target"),
        Line2D([], [], color="#a36b0a", lw=1.2, ls="--", label="Adjacent outlines / inpainting gap"),
        Line2D([], [], color="#137f9c", lw=1.7, label="Estimated target"),
    ], loc="upper center", ncol=3, frameon=False, fontsize=9)
    summary.text(.5, .57, "Regional measurements from the 3-D masks", ha="center",
                 fontweight="semibold", fontsize=10, transform=summary.transAxes)
    for i, (region, position) in enumerate(zip(REGIONS, (.17, .5, .83))):
        result = heights[region]
        loss = result["relative_loss"]
        line = "Unavailable" if loss is None else (
            f'{result["observed_mm"]:.1f} → {result["reference_mm"]:.1f} mm  ·  {loss:+.1%}')
        summary.text(position, .31, region.title(), fontsize=10, ha="center", fontweight="semibold",
                     color="#242a33", transform=summary.transAxes)
        summary.text(position, .06, line, fontsize=10, ha="center", transform=summary.transAxes)
    fig.savefig(path, dpi=150, metadata={"Title": "Vertebral reference reconstruction demonstration"})
    plt.close(fig)


def generate(ct, labels, level, checkpoint, output, *, device, threads, display_slice=None):
    import torch
    from threadpoolctl import threadpool_limits

    if threads < 1:
        raise ValueError("threads must be positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    with threadpool_limits(limits=threads):
        model = load_generator(checkpoint, device)
        reference, export, generated, rows, counts = infer_target(
            model, ct, labels, level, device, batch_size=4 if device == "cpu" else 100)
    observed = labels == level
    _, heights = regional_losses(observed, reference)
    eligible = [row["z"] for row in rows if row["action"] == "predicted"]
    z = display_slice if display_slice is not None else (
        max(eligible, key=lambda s: observed[:, :, s].sum()) if eligible
        else int(np.flatnonzero(observed.any(axis=(0, 1)))[0]))
    if not 0 <= z < ct.shape[2] or not observed[:, :, z].any():
        raise ValueError("Display slice must contain the target")
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("reference_mask", reference.astype(np.uint8)),
                       ("reconstructed_labels", export.astype(np.int16)),
                       ("generated_slices_ct", np.clip(generated, 0, 255).astype(np.uint8))):
        nib.save(nib.Nifti1Image(data, np.eye(4)), output / (name + ".nii.gz"))
    write_json(output / "measurements.json", dict(
        target_label=level, preview_sagittal_index=z, spacing_mm=1,
        observed_volume_mm3=int(observed.sum()), reference_volume_mm3=int(reference.sum()),
        observed_reference_dice=float(2 * (observed & reference).sum() / (observed.sum() + reference.sum())),
        regional_heights=heights, slice_processing=counts))
    _preview(ct, labels, level, reference, generated, rows, z, heights, output / "preview.png")
    print(f"Wrote {output / 'preview.png'} and {output / 'measurements.json'}")


def run_demo(example, output, device, threads):
    example = Path(example)
    meta = read_json(example / "sample.json")
    checkpoint = BytesIO(read_demo_model(example / "demo_generator.pth.gz", meta["checkpoint"]))
    with np.load(example / "crop.npz", allow_pickle=False) as arrays:
        ct, labels = arrays["ct"], arrays["labels"]
    if ct.shape != SHAPE or labels.shape != SHAPE or crop_digest(ct, labels) != meta["decoded_crop_sha256"]:
        raise ValueError("Demonstration crop differs from its release checksum")
    generate(ct, labels, int(meta["target_label"]), checkpoint, output, device=device, threads=threads,
             display_slice=int(meta["preview_sagittal_index"]))


def reconstruct(ct_path, label_path, checkpoint, output, device, threads, display_slice=None):
    ct, labels, level = load_crop(ct_path, label_path)
    generate(ct, labels, level, checkpoint, output, device=device, threads=threads, display_slice=display_slice)
