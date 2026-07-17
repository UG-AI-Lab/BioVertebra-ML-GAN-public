#!/usr/bin/env python3
import os
import sys
import shutil
import unittest
import subprocess
from pathlib import Path

class TestEndToEndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).resolve().parents[1]
        cls.output_dir = cls.repo_root / "outputs/paper1/default"
        cls.env = {**os.environ, "PYTHONPATH": str(cls.repo_root)}

    @classmethod
    def tearDownClass(cls):
        # Cleanup synthetic outputs generated during test
        if cls.output_dir.exists():
            shutil.rmtree(cls.output_dir.parent)

    def test_end_to_end_smoke(self):
        """Test the end-to-end pipeline using the pre-packaged self-contained synthetic smoke config."""
        config_path = self.repo_root / "configs/paper1/smoke.yaml"
        self.assertTrue(config_path.exists(), f"Smoke config not found at {config_path}")

        cmd = [
            sys.executable,
            "-m",
            "biovertebra",
            "paper1",
            "--config",
            str(config_path),
            "--stage",
            "all"
        ]
        
        print(f"Running end-to-end smoke test command: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(self.repo_root), env=self.env)
        
        print("Smoke test CLI STDOUT:")
        print(res.stdout)
        print("Smoke test CLI STDERR:")
        print(res.stderr)
        
        self.assertEqual(res.returncode, 0, f"Smoke test pipeline failed with return code {res.returncode}")
        
        # Verify crucial output files exist
        expected_files = [
            self.output_dir / "00_audit/case_manifest.csv",
            self.output_dir / "03_features/measurements.csv",
            self.output_dir / "04_evaluation/predictions_predefined_cv5.csv",
            self.output_dir / "06_tables/table1_dataset_summary.csv",
            self.output_dir / "06_tables/table3_pseudohealthy_value.csv"
        ]
        
        for path in expected_files:
            self.assertTrue(path.exists(), f"Expected output file not found: {path}")

if __name__ == "__main__":
    unittest.main()
