from __future__ import annotations

import os
import tempfile
import torch
import pytest
import numpy as np

# Prevent OpenMP double initialization abort crash on Windows conda environment
if os.name == "nt":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
from biovertebra.gan.model import VertebraGANModel


def test_gan_model_initialization():
    """Verify that VertebraGANModel instantiates correctly in train and eval modes."""
    # Test Eval Mode
    model_eval = VertebraGANModel(is_train=False, gpu_ids=[], device="cpu")
    assert model_eval.netG is not None
    assert model_eval.netD_1 is None
    assert model_eval.netD_2 is None
    assert model_eval.netD_3 is None

    # Test Train Mode
    model_train = VertebraGANModel(is_train=True, gpu_ids=[], device="cpu")
    assert model_train.netG is not None
    assert model_train.netD_1 is not None
    assert model_train.netD_2 is not None
    assert model_train.netD_3 is not None
    assert model_train.optimizer_G is not None
    assert model_train.optimizer_D_1 is not None


def test_gan_model_forward():
    """Verify generator forward pass and shape outputs with dummy inputs."""
    model = VertebraGANModel(
        is_train=False,
        level_aware=True,
        level_embed_dim=8,
        max_vertebra_id=25,
        gpu_ids=[],
        device="cpu",
    )

    B, H, W = 2, 256, 256
    real_A = torch.randn(B, 1, H, W)
    mask = torch.zeros(B, 1, H, W)
    mask[:, :, 80:160, 60:180] = 1.0
    CAM = torch.randn(B, 1, H, W)
    slice_ratio = torch.full((B, 1), 0.5)
    vertebra_id = torch.tensor([12, 14], dtype=torch.long)
    height = torch.tensor([40.0, 42.0])
    x1 = torch.tensor([80, 82])
    x2 = torch.tensor([120, 124])
    maxheight = torch.tensor([40.0])

    outputs = model(
        real_A=real_A,
        mask=mask,
        CAM=CAM,
        slice_ratio=slice_ratio,
        vertebra_id=vertebra_id,
        height=height,
        x1=x1,
        x2=x2,
        maxheight=maxheight,
    )

    assert "fake_B" in outputs
    assert "fake_B_mask_raw" in outputs
    assert "coarse_seg_sigmoid" in outputs
    assert outputs["fake_B"].shape == (B, 1, H, W)
    assert outputs["fake_B_mask_raw"].shape == (B, 1, H, W)


def test_gan_model_optimize_step():
    """Verify that a single train optimize step runs without errors."""
    model = VertebraGANModel(
        is_train=True,
        level_aware=True,
        level_embed_dim=8,
        max_vertebra_id=25,
        gpu_ids=[],
        device="cpu",
    )

    B, H, W = 2, 64, 64  # smaller sizes for faster unit test execution
    batch = {
        "A": torch.randn(B, 1, H, W),
        "A_mask": torch.randn(B, 1, H, W),
        "normal_vert": torch.randn(B, 1, H, W),
        "B": torch.randn(B, 1, H, W),
        "CAM": torch.randn(B, 1, H, W),
        "mask": torch.zeros(B, 1, H, W),
        "height": torch.tensor([20.0, 22.0]),
        "slice_ratio": torch.full((B, 1), 0.5),
        "x1": torch.tensor([10, 12]),
        "x2": torch.tensor([30, 34]),
        "h2": torch.tensor([40.0]),
        "vertebra_id": torch.tensor([12, 14], dtype=torch.long),
    }

    generator_forward_calls = 0
    original_forward = model.netG.forward

    def counted_forward(*args, **kwargs):
        nonlocal generator_forward_calls
        generator_forward_calls += 1
        return original_forward(*args, **kwargs)

    model.netG.forward = counted_forward

    # Run optimizer step
    losses = model.optimize_parameters(batch)

    assert "G" in losses
    assert "D_1" in losses
    assert "D_2" in losses
    assert "D_3" in losses
    assert losses["G"] > 0
    assert generator_forward_calls == 1


def test_gan_model_checkpointing():
    """Verify saving and loading model checkpoints."""
    model = VertebraGANModel(is_train=True, gpu_ids=[], device="cpu")

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "test_gan.pth")
        model.save_checkpoint(ckpt_path, epoch=5)

        assert os.path.exists(ckpt_path)

        # Load back
        model2 = VertebraGANModel(is_train=True, gpu_ids=[], device="cpu")
        loaded_epoch = model2.load_checkpoint(ckpt_path, load_optimizers=True)

        assert loaded_epoch == 5


def test_gan_cli_fold_discovery(monkeypatch):
    """Verify fold discovery logic in the GAN CLI."""
    from biovertebra.gan.cli import main as cli_main

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        fold_root = tmp_path / "folds"
        fold_root.mkdir()

        # Create mock folds
        for i in range(3):
            fold_dir = fold_root / f"fold_{i}"
            fold_dir.mkdir()
            labels_file = fold_dir / "labels.json"
            labels_file.write_text("{}", encoding="utf-8")

        # Mock train_gan_model to prevent actual training and check arguments passed
        run_configs = []
        def mock_train_gan_model(model, train_dataloader, val_dataloader, **kwargs):
            run_configs.append(kwargs)
            return []

        # Mock create_gan_dataloader to return empty datasets
        class MockDataset:
            def __len__(self):
                return 0
        class MockDataLoader:
            dataset = MockDataset()

        monkeypatch.setattr("biovertebra.gan.cli.train_gan_model", mock_train_gan_model)
        monkeypatch.setattr("biovertebra.gan.cli.create_gan_dataloader", lambda **kwargs: MockDataLoader())

        # Test running fold 1 and 2
        argv = [
            "--mode", "train",
            "--dataroot", str(tmp_path),
            "--fold_root", str(fold_root),
            "--folds", "1,2",
            "--checkpoint_dir", str(tmp_path / "checkpoints"),
            "--model_name", "test_gan",
            "--gpu_ids", "",
            "--eval_every", "0",
            "--n_epochs", "1",
            "--n_epochs_decay", "0",
        ]
        cli_main(argv)

        # Check that fold_1 and fold_2 were processed
        assert len(run_configs) == 2
        assert run_configs[0]["model_name"] == "test_gan_fold_1"
        assert run_configs[1]["model_name"] == "test_gan_fold_2"
        assert "test_gan_fold_1" in run_configs[0]["checkpoint_dir"]
        assert "test_gan_fold_2" in run_configs[1]["checkpoint_dir"]
