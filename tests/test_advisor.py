import json

import numpy as np
import pytest
from pydantic import ValidationError

from advisor.agent import advise
from advisor.evaluate import cases, trial
from advisor.images import ROI, measure
from advisor.optics import Task, lens, motion, search, view
from advisor.options import lighting, rank
from advisor.report import report


def task(**kw):
    return Task.model_validate({**dict(cases())["metal"], **kw})


def test_reference():
    t = task()
    v = view(t, t.cameras[0], "top", 1, 1, 200)
    assert v["min_px"] == [2400, 1440]
    assert v["fov_mm"] == pytest.approx([120, 75])
    assert v["max_fov_mm"] == pytest.approx([96, 60])
    assert v["defect_px"] == pytest.approx(3.2)
    assert lens(10, 100, 220) == pytest.approx((0.1, 20))
    assert motion(1000, 100, 0.05, 1) == pytest.approx(
        dict(shift_mm=0.1, blur_px=2, max_us=50)
    )
    assert motion(0, 200, 0.1, 1)["max_us"] is None


@pytest.mark.parametrize(
    "kw",
    [
        dict(part_mm=None),
        dict(speed_mm_s=0),
        dict(motion="stationary"),
        dict(overlap=1),
        dict(wd_mm=[300, 100]),
        dict(defect_mm=[0, 2]),
        dict(cameras=[]),
    ],
)
def test_invalid(kw):
    with pytest.raises(ValidationError):
        task(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        dict(cycle_ms=20),
        dict(budget=100),
        dict(mount_limit_mm=100),
        dict(geometry="complex"),
        dict(geometry="cylindrical"),
        dict(faces=["bottom"]),
        dict(overhead_ms=None),
    ],
)
def test_no_pass(kw):
    assert not rank(search(task(**kw)))


def test_boundary():
    t = task(target_px=3.2, blur_limit_px=0.16, cycle_ms=25.05, budget=340)
    assert search(t)[0]["status"] == "pass"
    assert search(task(target_px=3.201))[0]["status"] == "reject"
    assert len(rank(search(task()))) == 3
    r = search(task(faces=["top", "bottom"], coverage_pct=50, target_px=3))[0]
    assert r["hidden"] == ["bottom"] and r["coverage_pct"] == 50
    assert r["status"] == "pass"


@pytest.mark.parametrize(
    "name,expect",
    [
        ("metal", True),
        ("plastic", True),
        ("hole", True),
        ("fast", False),
        ("multi", True),
        ("undersampled", False),
        ("missing", False),
    ],
)
def test_scenario(name, expect):
    r = trial(dict(cases())[name], "rules")
    assert r["feasible"] == expect and r["missing_correct"] and not r["violation"]


def test_agent():
    def model(prompt):
        return json.dumps(
            dict(
                layout="B/1x1/200", light="Dark field", missing=[], rationale="sampling"
            )
        ), {}

    assert advise(task(), model=model)["ai"]
    r = advise(task(budget=100), model=model)
    assert not r["ai"] and not r["picks"]
    r = advise(
        task(),
        model=lambda prompt: (
            json.dumps(
                dict(
                    layout="A/1x1/200",
                    light="Dark field",
                    missing=[],
                    rationale="sampling",
                )
            ),
            {},
        ),
    )
    assert not r["ai"] and r["trace"][-1]["failure"]
    assert lighting(task(defect="hole"))[0]["name"] == "Backlight"


def test_capture():
    a = np.array([[0, 40, 20, 20, 9, 11], [40, 40, 20, 20, 9, 255]], np.uint8)
    d, b, n = [ROI(x=x, y=0, width=2, height=1) for x in (0, 2, 4)]
    a[0, 0] = 40
    m = measure(a, d, b, n, (10, 100))
    assert m["weber"] == 1 and m["contrast_dn"] == 20 and m["mm_px"] == 0.1
    assert m["noise_dn"] == pytest.approx(2**0.5)
    assert sum(m["histogram"]) == 12
    with pytest.raises(ValueError):
        measure(a, d, d, n)
    run = advise(task(), captures=[m])
    assert run["lights"][0]["name"] == "Diffuse dome"
    assert json.loads(report(task(), run, [m], "Balanced"))["captures"][0]["cnr"] > 10


def test_interface():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("../advisor_app.py", default_timeout=30).run()
    assert not app.exception and len(app.tabs) == 5
    app.number_input[0].set_value(0.001).run()
    assert app.warning and not app.exception


def test_registered_baseline(tmp_path):
    import cv2

    from advisor.baseline import evaluate

    for name, levels in [
        ("train/good", [99, 101]),
        ("test/good", [100, 102]),
        ("test/defect", [160, 170]),
    ]:
        folder = tmp_path / name
        folder.mkdir(parents=True)
        for i, value in enumerate(levels):
            assert cv2.imwrite(
                str(folder / f"{i}.png"), np.full((12, 12), value, np.uint8)
            )
    assert evaluate(tmp_path)["conditions"]["clean"]["auroc"] == 1
    assert cv2.imwrite(str(folder / "0.png"), np.full((12, 12), 100, np.uint8))
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(tmp_path)


def test_price_and_tile_choice():
    t = task()
    picks = rank(search(t))
    assert picks == {
        "Economy": "B/1x1/200",
        "Balanced": "C/1x1/200",
        "Detail": "C/2x1/200",
    }
    assert advise(t, model=lambda _: ("invalid", {}))["ai"] is None


def test_clean_reference():
    roi = ROI(x=0, y=0, width=2, height=2)
    clean = measure(np.full((4, 4), 120, np.uint8), None, roi, roi)
    assert clean["background_dn"] == 120
    assert not {"defect_dn", "contrast_dn", "weber", "cnr"}.intersection(clean)
    run = advise(task(), captures=[clean, dict(clean, contrast_dn=10, file="scratch")])
    assert not any("Largest absolute" in note for note in run["notes"])


@pytest.mark.parametrize("brightness", [30, 225])
def test_scratch_screen(brightness):
    import cv2

    from advisor.screen import background_box, screen

    img = np.tile(np.linspace(80, 180, 320, dtype=np.uint8), (200, 1))
    assert screen(img)["status"] == "No scratch detected"
    assert not screen(img)["boxes"]
    cv2.line(img, (65, 80), (180, 112), brightness, 2)
    result = screen(img)
    assert result["status"] == "Possible scratch"
    x, y, w, h = result["boxes"][0]
    assert x <= 120 < x + w and y <= 96 < y + h
    u, v, a, b = background_box(result["boxes"][0], 320, 200)
    assert v >= y + h or v + b <= y or u >= x + w or u + a <= x
    assert screen(img, "hole")["status"] == "Needs review"
    assert screen(np.zeros_like(img))["status"] == "Needs review"


@pytest.mark.parametrize("transpose", [True, False])
def test_brushed_grain_and_crossing_marks(transpose):
    import cv2

    from advisor.screen import screen

    rng = np.random.default_rng(42)
    texture = cv2.GaussianBlur(rng.normal(size=(260, 520)), (0, 0), 12, sigmaY=0.35)
    panel = np.clip(
        120 + 9 * texture / texture.std() + np.linspace(-30, 30, 260)[:, None], 0, 255
    ).astype(np.uint8)
    for x in (14, 505):
        for y in (14, 245):
            cv2.circle(panel, (x, y), 11, 45, 2)
    if transpose:
        panel = panel.T.copy()
    assert screen(panel)["status"] == "No scratch detected"
    cv2.line(panel, (30, 55), (180, 160), 45, 2)
    assert screen(panel)["status"] == "Possible scratch"
    h, w = panel.shape
    for i in range(70):
        p, q = rng.integers([10, 10], [w - 10, h - 10], size=(2, 2))
        cv2.line(panel, tuple(p), tuple(q), 70 if i % 2 else 175, 1, cv2.LINE_AA)
    result = screen(panel)
    assert result["status"] == "Widespread scratch-like marks"
    assert len(result["segments"]) > 5
    assert all(
        0 <= x < w and 0 <= u < w and 0 <= y < h and 0 <= v < h
        for x, y, u, v in result["segments"]
    )
