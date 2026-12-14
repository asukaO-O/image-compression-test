import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

from scripts.study_report import Point, compare


class StudyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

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
