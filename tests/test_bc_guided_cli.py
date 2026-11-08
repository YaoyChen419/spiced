"""Real CLI integration; opt in using existing diagnostic assets, never training.

BC_GUIDANCE_TEST_MAP_DIR: directory of diagnostic map_*.bin fixtures.
BC_GUIDANCE_TEST_CHECKPOINT: compatible local continuous BC checkpoint.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(os.getenv("BC_GUIDANCE_TEST_MAP_DIR") and os.getenv("BC_GUIDANCE_TEST_CHECKPOINT"),
                     "Set diagnostic map/checkpoint paths for real CLI integration")
class GuidedCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.temp = tempfile.TemporaryDirectory(prefix="guided_cli_test_")
        cls.directory = Path(cls.temp.name)
        cls.training = cls.directory / "training"
        cls.training.mkdir()
        fixtures = sorted(Path(os.environ["BC_GUIDANCE_TEST_MAP_DIR"]).glob("map_*.bin"))[:5]
        if len(fixtures) != 5:
            raise RuntimeError("Five diagnostic fixtures required")
        for i, path in enumerate(fixtures):
            shutil.copy2(path, cls.training / f"map_{i:03d}.bin")
        cls.output = cls.directory / "audit"
        cls.command = [sys.executable, "-m", "examples.collect_bc_guided",
                       "--checkpoint", os.environ["BC_GUIDANCE_TEST_CHECKPOINT"],
                       "--map-dir", str(cls.training), "--training-pool", "5", "--maps", "5",
                       "--candidates", "64", "--seed", "42", "--output", str(cls.output)]
        cls.result = subprocess.run(cls.command, cwd=cls.root, capture_output=True, text=True, timeout=90)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_complete_cli_and_label_alignment(self):
        self.assertEqual(self.result.returncode, 0, self.result.stdout + self.result.stderr)
        self.assertIn("SUMMARY baseline", self.result.stdout)
        self.assertIn("SUMMARY guided", self.result.stdout)
        metadata = json.loads((self.output / "metadata.json").read_text())
        self.assertFalse(metadata["eligible_for_training"])
        rows = json.loads((self.output / "report.json").read_text(),
                          parse_constant=lambda text: self.fail(f"Nonfinite report value: {text}"))
        self.assertEqual(len(rows), 10)
        for i in range(0, len(rows), 2):
            baseline, guided = rows[i:i + 2]
            self.assertEqual((baseline["mode"], guided["mode"]), ("baseline", "guided"))
            self.assertEqual(baseline["map"], guided["map"])
            np.testing.assert_array_equal(baseline["trace"][0]["pose"], guided["trace"][0]["pose"])
            np.testing.assert_array_equal(baseline["trace"][0]["command"], guided["trace"][0]["command"])
        data_path = self.output / "review_only.npz"
        self.assertTrue(data_path.is_file(), "Fixtures must exercise the data-save path")
        with np.load(data_path) as data:
            self.assertTrue(np.isfinite(data["observations"]).all())
            self.assertTrue(np.isfinite(data["actions"]).all())
            self.assertTrue((np.abs(data["actions"]) <= 1).all())
            for action, frame, map_name in zip(data["actions"], data["frame"], data["maps"]):
                row = next(r for r in rows if r["mode"] == "guided" and r["map"] == map_name)
                self.assertTrue(row["clean_full_episode"])
                step = next(t for t in row["trace"] if t["frame"] == frame)
                self.assertTrue(step["reference_available"])
                self.assertFalse(step["warmup"] or step["done"])
                self.assertIn("prediction_error_m", step)
                np.testing.assert_array_equal(action, np.array(step["command"], dtype=np.float32))

    def test_validation_directory_is_rejected(self):
        command = self.command.copy()
        command[command.index("--map-dir") + 1] = str(Path(os.environ["BC_GUIDANCE_TEST_MAP_DIR"]).resolve())
        result = subprocess.run(command, cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("training-only", result.stderr)

    def test_output_never_overwritten(self):
        result = subprocess.run(self.command, cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FileExistsError", result.stderr)

    def test_prediction_mismatch_stops_collection(self):
        command = self.command.copy()
        output = self.directory / "bad_prediction"
        command[command.index("--output") + 1] = str(output)
        command += ["--position-tolerance", "1e-12", "--heading-tolerance", "1e-12"]
        result = subprocess.run(command, cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        failure = json.loads((output / "failure.json").read_text())
        self.assertIn("C prediction mismatch", failure["error"])
        self.assertFalse((output / "review_only.npz").exists())


if __name__ == "__main__":
    unittest.main()
