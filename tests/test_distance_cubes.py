import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distance_cubes import cos_cube, l2_cube, score_dino, score_pc


class TestDistanceCubes(unittest.TestCase):
    def test_l2_cube_matches_cdist(self):
        torch.manual_seed(0)
        test = torch.randn(4, 16, 32)
        refs = torch.randn(5, 16, 32)
        cube = l2_cube(test, refs, chunk=17)

        expected = torch.empty(4, 16, 5)
        for n in range(4):
            for r in range(5):
                expected[n, :, r] = torch.cdist(test[n], refs[r], p=2).amin(dim=1)
        torch.testing.assert_close(cube, expected, atol=1e-4, rtol=1e-4)

    def test_cos_cube_with_and_without_masks(self):
        torch.manual_seed(1)
        test = F.normalize(torch.randn(3, 9, 24), dim=-1)
        refs = F.normalize(torch.randn(4, 9, 24), dim=-1)
        masks = torch.ones(4, 9, dtype=torch.bool)
        masks[:, 0] = False  # mask out patch 0

        cube = cos_cube(test, refs, ref_masks=masks, chunk=10)
        for n in range(3):
            for r in range(4):
                valid_ref = refs[r][masks[r]]
                expected = (1.0 - (test[n] @ valid_ref.T).amax(dim=1)).clamp(0.0, 2.0)
                torch.testing.assert_close(cube[n, :, r], expected, atol=1e-5, rtol=1e-5)

    def test_scorers_shapes_and_monotonic_subset_addition(self):
        torch.manual_seed(2)
        cube = torch.rand(5, 16, 6) + 0.1
        s1, m1 = score_pc(cube, [0])
        s3, m3 = score_pc(cube, [0, 1, 2])
        self.assertEqual(s1.shape, (5,))
        self.assertEqual(m1.shape, (5, 128, 128))
        self.assertTrue(torch.all(s3 <= s1 + 1e-6))

        tmask = torch.ones(5, 16, dtype=torch.bool)
        ds, dm = score_dino(cube, [0, 1], tmask)
        self.assertEqual(ds.shape, (5,))
        self.assertEqual(dm.shape, (5, 128, 128))


if __name__ == "__main__":
    unittest.main()
