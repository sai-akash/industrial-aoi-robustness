import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from augmentations import apply_augmentation, apply_augmentation_logged


class TestAugmentations(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.rgb = rng.integers(20, 235, size=(64, 64, 3), dtype=np.uint8)
        self.gray = rng.integers(20, 235, size=(64, 64), dtype=np.uint8)

    def test_seeded_determinism(self):
        for deg in ("brightness", "noise", "blur"):
            out1, p1 = apply_augmentation_logged(self.rgb, deg, 3, rng=np.random.default_rng(123))
            out2, p2 = apply_augmentation_logged(self.rgb, deg, 3, rng=np.random.default_rng(123))
            np.testing.assert_array_equal(out1, out2)
            self.assertEqual(p1, p2)

    def test_dtype_and_shape_preserved(self):
        for img in (self.rgb, self.gray):
            for deg in ("brightness", "noise", "blur"):
                for sev in range(1, 6):
                    out = apply_augmentation(img, deg, sev, rng=np.random.default_rng(sev))
                    self.assertEqual(out.dtype, np.uint8)
                    self.assertEqual(out.shape, img.shape)

    def test_blur_monotonically_reduces_high_frequency_variance(self):
        checker = np.indices((64, 64)).sum(axis=0) % 2 * 255
        checker = checker.astype(np.uint8)
        stds = [float(apply_augmentation(checker, "blur", s).std()) for s in range(1, 6)]
        for earlier, later in zip(stds, stds[1:]):
            self.assertGreaterEqual(earlier, later)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            apply_augmentation(self.rgb, "brightness", 0)
        with self.assertRaises(ValueError):
            apply_augmentation(self.rgb, "brightness", 6)
        with self.assertRaises(ValueError):
            apply_augmentation(self.rgb, "unknown_deg", 2)


if __name__ == "__main__":
    unittest.main()
