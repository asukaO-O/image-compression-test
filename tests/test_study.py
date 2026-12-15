import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from PIL import Image

from scripts import evaluate, evaluate_external
from scripts.study_report import Point, compare


class StudyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    @patch.object(evaluate_external, "get_environment_info", return_value={})
    @patch.object(evaluate_external, "calculate_fid")
    def test_evaluation_entry_points(self, fid, environment):
        project = Path(__file__).resolve().parents[1]
        folder = tempfile.TemporaryDirectory(dir=project)
        self.addCleanup(folder.cleanup)
        dataset = Path(folder.name)
        recon = self.root / "reconstructions"
        streams = self.root / "bitstreams"
        metadata = self.root / "metadata"
        output = self.root / "out"
        for path in (recon, streams, metadata):
            path.mkdir()
        Image.new("RGB", (4, 4)).save(dataset / "a.png")
        for name in ("a.png", "extra.png"):
            Image.new("RGB", (4, 4), "red").save(recon / name)
        (metadata / "a.json").write_text('{"run_name":"internal","quality":"01"}')
        (streams / "a.bin").write_bytes(b"ab")
        options = ["--dataset", str(dataset), "--output-dir", str(output),
                   "--metrics", "psnr,fid", "--no-progress"]
        with patch.object(sys, "argv", ["evaluate", "--experiment", str(self.root), *options]):
            evaluate.main()
            (streams / "a.bin").rename(streams / "a.dat")
            with self.assertRaises(FileNotFoundError):
                evaluate.main()
        args = ["external", "--name", "outside", "--reconstructions", str(recon),
                "--bitstreams", str(streams), *options]
        with patch.object(sys, "argv", args):
            with self.assertRaisesRegex(ValueError, "not in the dataset"):
                evaluate_external.main()
        with patch.object(sys, "argv", [*args, "--limit", "1"]):
            evaluate_external.main()
        fid.assert_not_called()
        results = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        internal, outside = results["internal"], results["outside"]
        self.assertEqual(internal["quality"], "01")
        self.assertEqual(internal["dataset_root"], str(dataset))
        self.assertEqual(outside["dataset_root"], dataset.name)
        self.assertEqual(internal["experiment_path"], str(self.root))
        self.assertEqual(outside["experiment_path"], str(output / "outside"))
        self.assertNotIn("bitstreams_provided", internal)
        self.assertTrue(outside["bitstreams_provided"])
        self.assertEqual(internal["metrics"]["bpp_mean"], 1)
        self.assertEqual(internal["metrics"], outside["metrics"])
        self.assertEqual(len(pd.read_csv(output / "metrics.csv")), 2)

    def test_nearest_point_per_image(self):
        image = self.root / "a.png"
        Image.new("RGB", (150, 40)).save(image)
        originals = {"a": image}
        points = {key: Point(self.root, pd.DataFrame({"bpp": [rate]}, index=["a"]), originals)
                  for key, rate in [(("target", 1), .1), (("base", 2), .108), (("base", 3), .099)]}
        compare(originals, points, self.root, ("target", 1), .1, 1)
        self.assertEqual(pd.read_csv(self.root / "matches.csv").quality.tolist(), [3])
        with self.assertRaises(ValueError):
            compare(originals, points, self.root, ("target", 1), .001, 1)


def load_tests(loader, tests, pattern):
    """Include only the optional directions present in this checkout."""
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "directions").glob("*/test_*.py")):
        module = ".".join(path.relative_to(root).with_suffix("").parts)
        tests.addTests(loader.loadTestsFromName(module))
    return tests
