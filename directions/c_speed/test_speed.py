import json
import subprocess
import sys
import unittest
from pathlib import Path
import tempfile

import pandas as pd
from directions.c_speed.report import timings

RUN = Path(__file__).with_name("run.py")


class SpeedTests(unittest.TestCase):
    def test_lite_roundtrip_commands(self):
        raw = subprocess.check_output([sys.executable, str(RUN), "cod_lite", "--repo", "GenCodec", "--dry-run"])
        commands = [json.loads(line)["command"] for line in raw.splitlines()]
        self.assertEqual([cmd[3] for cmd in commands], ["compress", "decompress"] * 3)
        for encoder, decoder in zip(commands[::2], commands[1::2]):
            self.assertEqual(encoder[-1], decoder[decoder.index("--input") + 1])

    def test_checkpoint_commands(self):
        for name in ("aeic_me", "aeic_se", "dit_ic"):
            args = [sys.executable, str(RUN), name, "--repo", "upstream", "--checkpoint", "model.pt", "--dry-run"]
            if name.startswith("aeic"):
                args.extend(["--sd", "sd", "--decoder", "decoder"])
            command = json.loads(subprocess.check_output(args))["command"]
            self.assertIn("--use_merge" if name == "dit_ic" else "--use_practical_entropy_coding", command)

    def test_speed_cohort_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "benchmark.json"
            path.write_text('{"quality":1,"records":[{"image":"a"}]}')
            with self.assertRaises(ValueError):
                timings(path, pd.DataFrame(index=["b"]), "test", 1)
