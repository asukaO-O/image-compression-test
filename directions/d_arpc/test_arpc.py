import json
import subprocess
import sys
import unittest
from pathlib import Path
import tempfile

from PIL import Image
from directions.d_arpc.report import render_stages
from scripts.study_report import Point


class ARPCTests(unittest.TestCase):
    def test_demo_entry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "demo.py").write_text("print('demo executed')", encoding="utf-8")
            run = Path(__file__).with_name("run.py")
            log = root / "logs"
            subprocess.check_output([sys.executable, str(run), "--repo", folder, "--output", str(log)])
            lines = (log / "demo/run.log").read_text(encoding="utf-8").splitlines()
            self.assertEqual(json.loads(lines[0])["command"][-1], "demo.py")
            self.assertEqual(lines[-1], "demo executed")

    def test_stages_sorted_by_scale(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            points = {}
            for stage in (10, 2):
                path = root / f"{stage}.png"
                Image.new("RGB", (120, 40), (stage, 0, 0)).save(path)
                points["arpc", stage] = Point(root, None, {"img": path})
            render_stages({"img": path}, points, root, 1, quality_only=True)
            with Image.open(root / "stages_img.png") as image:
                self.assertEqual(image.getpixel((125, 50))[0], 2)
                self.assertEqual(image.getpixel((245, 50))[0], 10)
