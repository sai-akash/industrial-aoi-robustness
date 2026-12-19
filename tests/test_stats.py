import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stats import (
    BOOT_IDX_160,
    boot_indices,
    boot_seed_mean_auc,
    ci,
    f1_threshold,
    fast_auc,
    image_metrics,
    paired_auc_ci,
    stratified_cal_eval_split,
)


class TestStats(unittest.TestCase):
    def test_fast_auc_matches_sklearn_including_ties(self):
        rng = np.random.default_rng(7)
        y = np.tile(np.array([0] * 15 + [1] * 25), (12, 1))
        s = rng.normal(size=(12, 40))
        s[0] = np.round(s[0], 1)  # introduce ties
        ours = fast_auc(y, s)
        ref = np.array([roc_auc_score(y[i], s[i]) for i in range(12)])
        np.testing.assert_allclose(ours, ref, atol=1e-12)

    def test_boot_indices_160_parity_and_dynamic_sizes(self):
        y160 = np.array([0] * 41 + [1] * 119)
        np.testing.assert_array_equal(boot_indices(y160), BOOT_IDX_160)

        y24 = np.array([0] * 6 + [1] * 18)
        idx24 = boot_indices(y24, n_boot=200, seed=9)
        self.assertEqual(idx24.shape, (200, 24))
        pos_counts = y24[idx24].sum(axis=1)
        self.assertTrue(np.all((pos_counts > 0) & (pos_counts < 24)))

    def test_paired_bootstrap_detects_clear_improvement(self):
        rng = np.random.default_rng(42)
        y = np.array([0] * 40 + [1] * 40)
        s_weak = rng.normal(0.0, 1.0, size=80) + 0.3 * y
        s_strong = rng.normal(0.0, 1.0, size=80) + 2.5 * y
        lo, hi = paired_auc_ci(y, s_strong, s_weak, seed=42, n_boot=500)
        self.assertGreater(lo, 0.0)
        self.assertGreater(hi, lo)

        dist = boot_seed_mean_auc(y, [s_strong], n_boot=300, seed=42)
        clo, chi = ci(dist)
        self.assertLessEqual(clo, roc_auc_score(y, s_strong))
        self.assertGreaterEqual(chi, roc_auc_score(y, s_strong))

    def test_f1_threshold_and_image_metrics(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        thr = f1_threshold(y, s)
        self.assertAlmostEqual(thr, 0.6)
        m = image_metrics(y, s)
        self.assertAlmostEqual(m["img_auroc"], 1.0)
        self.assertAlmostEqual(m["fpr_at_95tpr"], 0.0)

    def test_stratified_cal_eval_split_disjoint_and_balanced(self):
        rows = [
            {"image_path": f"test/{dt}/{i:03d}.png", "defect_type": dt}
            for dt in ("good", "scratch_head", "thread_side")
            for i in range(10)
        ]
        df = pd.DataFrame(rows)
        cal, ev = stratified_cal_eval_split(df)
        self.assertEqual(len(cal & ev), 0)
        self.assertEqual(len(cal), 15)
        self.assertEqual(len(ev), 15)


if __name__ == "__main__":
    unittest.main()
