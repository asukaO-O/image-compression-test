import json
import subprocess
import sys
import unittest
from pathlib import Path
import tempfile

import numpy as np
from directions.b_rdvq.report import index_statistics

RUN = Path(__file__).with_name("run.py")


class RDVQTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_slice_commands(self):
        raw = subprocess.check_output([sys.executable, str(RUN), "--repo", "RDVQ",
                                       "--dataset", "clic2020_test", "--checkpoint", "model.pt",
                                       "--slices", "1", "2", "4", "--dry-run"])
        jobs = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual([job["environment"]["TEST_TRANSFER_SLICES"] for job in jobs], ["1", "2", "4"])
        for job in jobs:
            self.assertEqual(job["environment"]["TEST_DATASET"], "clic")
            self.assertEqual(job["command"], ["bash", "test_real.sh"])

    def test_pooled_entropy(self):
        np.save(self.root / "a.npy", [0, 0, 1])
        np.save(self.root / "b.npy", [1])
        hist, stats = index_statistics(self.root, ["a", "b"], 4)
        self.assertEqual(hist["count"].tolist(), [2, 2, 0, 0])
        self.assertEqual(stats["bits_per_symbol"], 1)
        self.assertEqual(stats["usage"], .5)
        for bad in ([-1], [4], [0.5], []):
            np.save(self.root / "a.npy", bad)
            with self.assertRaises(ValueError):
                index_statistics(self.root, ["a"], 4)
