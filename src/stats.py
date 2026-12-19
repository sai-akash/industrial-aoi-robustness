"""Statistical evaluation, paired bootstrap confidence intervals, and calibration split utilities."""

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve

BOOT_IDX_160 = np.random.default_rng(42).integers(0, 160, size=(1000, 160))


def fast_auc(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Row-wise AUROC via the Mann-Whitney U statistic; y and s have shape (B, n)."""
    ranks = rankdata(s, axis=1)
    n1 = y.sum(axis=1)
    n0 = y.shape[1] - n1
    return ((ranks * y).sum(axis=1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def boot_indices(y: np.ndarray, n_boot: int = 1000, seed: int = 42) -> np.ndarray:
    """Deterministic paired bootstrap index matrix (n_boot, n) with guaranteed two-class resamples."""
    n = len(y)
    if n == BOOT_IDX_160.shape[1] and n_boot == BOOT_IDX_160.shape[0] and seed == 42:
        pos = y[BOOT_IDX_160].sum(axis=1)
        if np.all((pos > 0) & (pos < n)):
            return BOOT_IDX_160
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n_boot:
        idx = rng.integers(0, n, size=n)
        if y[idx].min() != y[idx].max():
            rows.append(idx)
    return np.asarray(rows)


def boot_seed_mean_auc(y: np.ndarray, score_list: list[np.ndarray], n_boot: int = 1000, seed: int = 42) -> np.ndarray:
    """Bootstrap distribution (over test images) of the seed-averaged AUROC."""
    bidx = boot_indices(y, n_boot=n_boot, seed=seed)
    yb = y[bidx]
    return np.mean([fast_auc(yb, s[bidx]) for s in score_list], axis=0)


def ci(dist: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided percentile confidence interval (default 95%)."""
    lo_p = 100.0 * (alpha / 2.0)
    hi_p = 100.0 * (1.0 - alpha / 2.0)
    return float(np.percentile(dist, lo_p)), float(np.percentile(dist, hi_p))


def paired_auc_ci(y: np.ndarray, a: np.ndarray, b: np.ndarray, seed: int = 42, n_boot: int = 2000) -> tuple[float, float]:
    """Paired bootstrap 95% percentile CI for AUROC(a) - AUROC(b) on identical resampled test sets."""
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(y)
    while len(diffs) < n_boot:
        idx = rng.integers(0, n, n)
        if y[idx].min() != y[idx].max():
            diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    return tuple(float(v) for v in np.percentile(diffs, [2.5, 97.5]))


def fpr_at_tpr(y: np.ndarray, s: np.ndarray, target: float = 0.95) -> float:
    """False positive rate at the first operating point reaching `target` true positive rate."""
    fpr, tpr, _ = roc_curve(y, s)
    return float(fpr[np.searchsorted(tpr, target)])


def image_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    """Image-level AUROC and false-alarm rates at 95% and 99% defect recall."""
    fpr, tpr, _ = roc_curve(y, s)
    return {
        "img_auroc": float(roc_auc_score(y, s)),
        "fpr_at_95tpr": float(fpr[np.searchsorted(tpr, 0.95)]),
        "fpr_at_99tpr": float(fpr[np.searchsorted(tpr, 0.99)]),
    }


def pixel_auroc(gt: torch.Tensor | np.ndarray, maps: torch.Tensor | np.ndarray) -> float:
    """Pixel/grid-level localization AUROC."""
    gt_np = gt.flatten().cpu().numpy() if isinstance(gt, torch.Tensor) else np.ravel(gt)
    map_np = maps.flatten().cpu().numpy() if isinstance(maps, torch.Tensor) else np.ravel(maps)
    return float(roc_auc_score(gt_np, map_np))


def f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold over observed scores maximizing binary F1."""
    best_t, best_f1 = float(s[0]), -1.0
    for t in np.unique(s):
        pred = s >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        fn = np.sum(~pred & (y == 1))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def stratified_cal_eval_split(preds: pd.DataFrame) -> tuple[set[str], set[str]]:
    """Deterministic 50/50 stratified split of unique image_path entries by defect_type."""
    meta = preds[["image_path", "defect_type"]].drop_duplicates().sort_values("image_path")
    cal_paths, eval_paths = set(), set()
    for _, grp in meta.groupby("defect_type", sort=True):
        paths = grp["image_path"].tolist()
        for idx, p in enumerate(paths):
            if idx % 2 == 0:
                cal_paths.add(p)
            else:
                eval_paths.add(p)
    assert not (cal_paths & eval_paths), "cal/eval overlap"
    return cal_paths, eval_paths
