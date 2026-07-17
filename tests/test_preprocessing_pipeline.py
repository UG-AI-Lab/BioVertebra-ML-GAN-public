#!/usr/bin/env python3
import os
import sys
import unittest
import subprocess
from pathlib import Path

class TestPreprocessingPipeline(unittest.TestCase):
    def setUp(self):
        self.repo_root = Path(__file__).resolve().parents[1]
        self.raw_dir = self.repo_root / "experiments/data/raw/verse_all"
        self.processed_dir = self.repo_root / "experiments/data/processed"
        self.builder_config = self.repo_root / "biovertebra/preprocessing/verse/research_config.json"
        self.env = {**os.environ, "PYTHONPATH": str(self.repo_root)}

    def test_01_verse_builder(self):
        """Test dataset organization and label parsing using biovertebra.preprocessing.verse."""
        if not self.raw_dir.exists():
            self.skipTest(f"Raw data directory {self.raw_dir} does not exist (clean clone).")
        self.assertTrue(self.builder_config.exists(), "Builder config does not exist")

        cmd = [
            sys.executable,
            "-m",
            "biovertebra.preprocessing.verse.research_builder",
            "--config",
            str(self.builder_config)
        ]
        
        print(f"Running command: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(self.repo_root), env=self.env)
        print("STDOUT:")
        print(res.stdout)
        print("STDERR:")
        print(res.stderr)
        
        self.assertEqual(res.returncode, 0, f"Builder failed with return code {res.returncode}")
        
        expected_json = self.processed_dir / "verse_subject_research_ready_report_v4/vertebra_data_local_clean_revised_v4.json"
        self.assertTrue(expected_json.exists(), "vertebra_data_local_clean_revised_v4.json was not created")

    def test_02_body_extraction(self):
        """Test vertebral body segmentation isolation using biovertebra.preprocessing.extract_body."""
        if not self.raw_dir.exists():
            self.skipTest(f"Raw data directory {self.raw_dir} does not exist (clean clone).")
        input_root = self.processed_dir / "verse_subject_ready"
        output_root = self.processed_dir / "extract_body_only_from_seg"
        
        cmd = [
            sys.executable,
            "-m",
            "biovertebra.preprocessing.extract_body.cli",
            "--input-root",
            str(input_root),
            "--output-root",
            str(output_root),
            "--overwrite"
        ]
        
        print(f"Running command: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(self.repo_root), env=self.env)
        print("STDOUT:")
        print(res.stdout)
        print("STDERR:")
        print(res.stderr)
        
        self.assertEqual(res.returncode, 0, f"Body extraction failed with return code {res.returncode}")
        self.assertTrue(output_root.exists(), "Body extraction output root was not created")

    def test_03_straightening(self):
        """Test 3D spine straightening and cropping using biovertebra.preprocessing.straighten."""
        if not self.raw_dir.exists():
            self.skipTest(f"Raw data directory {self.raw_dir} does not exist (clean clone).")
        data_dir = self.processed_dir / "extract_body_only_from_seg"
        output_dir = self.repo_root / "experiments/data/straightened/verse_all_straightened_256x256x64"
        json_path = self.processed_dir / "verse_subject_research_ready_report_v4/vertebra_data_local_clean_revised_v4.json"
        
        cmd = [
            sys.executable,
            "-m",
            "biovertebra.preprocessing.straighten.cli",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--json-path",
            str(json_path),
            "--crop_size",
            "256,256,64",
            "--clean_boundary_labels",
            "--boundary_label_ratio",
            "0.45",
            "--clean_fragments",
            "--safe_mode",
            "--smart_crop",
            "--problematic_action",
            "warn",
            "--window",
            "-300",
            "1200",
            "--out_ext",
            ".nii"
        ]
        
        print(f"Running command: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(self.repo_root), env=self.env)
        print("STDOUT:")
        print(res.stdout)
        print("STDERR:")
        print(res.stderr)
        
        self.assertEqual(res.returncode, 0, f"Straightening failed with return code {res.returncode}")
        self.assertTrue(output_dir.exists(), "Straightening output directory was not created")

if __name__ == "__main__":
    unittest.main()
