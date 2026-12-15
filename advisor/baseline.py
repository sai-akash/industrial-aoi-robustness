"""Small registered-part anomaly baseline, independent of historical benchmarks."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.augmentations import apply_augmentation


def evaluate(root: Path) -> dict:
    # Each folder belongs to a single acquisition setup and fixed pose.
    seen = set()
    shape = None

    def load(folder):
        nonlocal shape
        paths = sorted((root / folder).glob("*.png"))
        if len(paths) < 2:
            raise ValueError(f"{folder} needs at least two distinct registered PNGs")
        for path in paths:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Cannot read {path}")
            shape = shape or img.shape
            if img.shape != shape:
                raise ValueError("Inconsistent dimensions")
            key = hashlib.sha256(img.tobytes()).digest()
            if key in seen:
                raise ValueError("Duplicate image across samples")
            seen.add(key)
            yield img

    train = np.stack(list(load("train/good")))
    center = np.median(train, axis=0)
    scale = np.maximum(1, 1.4826 * np.median(np.abs(train - center), axis=0))
    good = list(load("test/good"))
    bad = list(load("test/defect"))
    result = dict(train=len(train), good=len(good), defect=len(bad), conditions={})
    for change in ("clean", "blur", "noise", "brightness"):
        rng = np.random.default_rng(42)
        scores = []
        times = []
        for img in good + bad:
            if change != "clean":
                img = apply_augmentation(img, change, 1, rng)
            start = time.perf_counter()
            scores.append(np.percentile(np.abs(img - center) / scale, 99.9))
            times.append(1000 * (time.perf_counter() - start))
        ranks = pd.Series(scores).rank().iloc[len(good) :]
        auc = (ranks.sum() - len(bad) * (len(bad) + 1) / 2) / (len(bad) * len(good))
        result["conditions"][change] = dict(
            auroc=float(auc), median_score_ms=float(np.median(times))
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(evaluate(parser.parse_args().folder), indent=2))
