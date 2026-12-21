import json
import subprocess
import sys
import unittest
from pathlib import Path

RUN = Path(__file__).with_name("run.py")


class CoDTests(unittest.TestCase):
    def test_single_point(self):
        raw = subprocess.check_output([sys.executable, str(RUN), "--repo", "GenCodec",
                                       "--points", "2", "--dry-run"])
        job = json.loads(raw)
        self.assertEqual(Path(job["cwd"]).name, "CoD")
        self.assertEqual(job["command"][2:4], ["downstream.finetuned_one_step_cod", "evaluate"])
        self.assertTrue(job["command"][5].endswith("bpp_0_0312.pt"))
        self.assertEqual(job["point"], "2")
