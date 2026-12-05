"""Fast unit tests for the fixed protocol and bitstream container."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.bpp import calculate_bpp  # noqa: E402
from evaluation.image_utils import load_image_rgb, save_image_png  # noqa: E402
from evaluation.psnr import calculate_psnr  # noqa: E402
from models.bitstream import (  # noqa: E402
    deserialize_learned_bitstream,
    serialize_learned_bitstream,
)


class PSNRTests(unittest.TestCase):
    def test_identical_images_return_infinity(self):
        image = np.zeros((4, 5, 3), dtype=np.uint8)
        self.assertTrue(math.isinf(calculate_psnr(image, image)))

    def test_known_mean_squared_error(self):
        reference = np.zeros((2, 2, 3), dtype=np.uint8)
        reconstruction = np.ones((2, 2, 3), dtype=np.uint8)
        expected = 20.0 * math.log10(255.0)
        self.assertAlmostEqual(
            calculate_psnr(reference, reconstruction),
            expected,
            places=10,
        )

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_psnr(
                np.zeros((2, 2, 3), dtype=np.uint8),
                np.zeros((3, 2, 3), dtype=np.uint8),
            )


class BPPTests(unittest.TestCase):
    def test_bpp_uses_actual_file_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            bitstream = Path(tmp) / "image.bin"
            bitstream.write_bytes(b"x" * 1000)
            self.assertAlmostEqual(calculate_bpp(bitstream, 100, 50), 1.6)

    def test_missing_bitstream_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                calculate_bpp(Path(tmp) / "missing.bin", 10, 10)


class BitstreamTests(unittest.TestCase):
    def test_nested_streams_and_shape_dict_roundtrip(self):
        strings = [[b"abc", b"de"], [b"f"]]
        shape = {"y": (2, 3), "hyper": (1, 2)}
        data = serialize_learned_bitstream(
            strings=strings,
            shape=shape,
            original_size=(8, 9),
            padded_size=(16, 16),
            model_id=2,
            quality=3,
        )
        parsed = deserialize_learned_bitstream(data)
        self.assertEqual(parsed["strings"], strings)
        self.assertEqual(parsed["shape"], shape)
        self.assertEqual(parsed["original_height"], 8)
        self.assertEqual(parsed["original_width"], 9)
        self.assertEqual(parsed["padded_height"], 16)
        self.assertGreater(parsed["container_header_bytes"], 0)

    def test_truncated_payload_is_rejected(self):
        data = serialize_learned_bitstream(
            strings=[[b"abc"]],
            shape=(1, 1),
            original_size=(4, 4),
            padded_size=(4, 4),
            model_id=1,
            quality=1,
        )
        with self.assertRaises(ValueError):
            deserialize_learned_bitstream(data[:-1])

    def test_bad_magic_is_rejected(self):
        with self.assertRaises(ValueError):
            deserialize_learned_bitstream(b"NOT_GIC_DATA")


class ImageIOTests(unittest.TestCase):
    def test_png_roundtrip_preserves_pixels(self):
        image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            save_image_png(path, image)
            loaded = load_image_rgb(path)
        self.assertEqual(loaded.shape, image.shape)
        self.assertTrue(np.array_equal(loaded, image))


if __name__ == "__main__":
    unittest.main()
