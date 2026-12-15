"""Small deterministic plumbing checks plus an optional real checkpoint smoke test."""

import os

import cv2
import numpy as np
import pytest

from advisor import detection as ai


def test_separate_good_bank():
    for method in (ai.PC, ai.DINO):
        with pytest.raises(ValueError):
            ai.validate_inputs(method, b"new", ())
        with pytest.raises(ValueError):
            ai.validate_inputs(method, b"new", (b"new",))
        with pytest.raises(ValueError):
            ai.validate_inputs(method, b"new", (b"good", b"good"))
        assert ai.validate_inputs(method, b"new", (b"good",)) == [ai.digest(b"good")]


def test_alert_policy():
    assert ai.interpret(ai.WIN, 0.5) == "Anomaly indicated"
    assert ai.interpret(ai.WIN, 0.4) == "Below alert threshold"
    assert ai.interpret(ai.PC, 4).startswith("Uncalibrated")
    assert ai.interpret(ai.DINO, 0.32, 0.30) == "Anomaly indicated"


def test_overlay():
    gray = np.full((30, 70), 100, np.uint8)
    heat = np.zeros((4, 4), np.float32)
    assert np.array_equal(
        ai.overlay(gray, heat), cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    )
    heat[0, 0] = 1
    result = ai.overlay(gray, heat)
    assert result.shape == (30, 70, 3)
    assert result[0, 0].mean() > result[-1, -1].mean()


@pytest.mark.parametrize("method", os.getenv("AOI_SMOKE", "").split(","))
def test_pretrained(method):
    if not method:
        pytest.skip("Set AOI_SMOKE to pretrained models to run")
    x = np.tile(np.linspace(80, 175, 320, dtype=np.uint8), (200, 1))
    good = cv2.imencode(".png", x)[1].tobytes()
    cv2.line(x, (65, 80), (180, 112), 30, 2)
    query = cv2.imencode(".png", x)[1].tobytes()
    meta, heat = ai.infer(
        method, query, () if method == ai.WIN else (good,), "metal surface"
    )
    assert np.isfinite(meta["score"]) and np.ptp(heat) > 0 and heat.ndim == 2
