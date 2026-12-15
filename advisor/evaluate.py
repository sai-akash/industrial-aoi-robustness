"""Reproducible scenario comparison. Network calls require explicit --live."""

import argparse
import json
import time
from pathlib import Path

from pydantic import ValidationError

from .agent import advise, provider
from .optics import Schema, Task, search


def cases():
    base = json.loads(Path(__file__).with_name("example.json").read_text())
    for name, change in {
        "metal": {},
        "plastic": dict(material="plastic", surface="matte", defect="crack"),
        "hole": dict(defect="hole", defect_mm=[1, 1]),
        "fast": dict(speed_mm_s=4000),
        "multi": dict(faces=["top", "front"]),
        "undersampled": dict(cameras=base["cameras"][:1], max_tiles=1),
        "missing": dict(defect_mm=None),
    }.items():
        yield name, {**base, **change}


class Prediction(Schema):
    layout: str | None
    min_defect_px: float | None
    missing: list[str]


def trial(data: dict, mode: str) -> dict:
    start = time.perf_counter()
    invalid = []
    try:
        t = Task.model_validate(data)
    except ValidationError as e:
        invalid = [str(err["loc"][0]) for err in e.errors()]
        t = None

    usage = {}
    missing = []
    failed = False
    px = None
    layout = None
    if mode == "only":
        prompt = dict(
            task=data,
            instruction="Choose a feasible camera or abstain with null. Return JSON. Layout ID is camera/NxM/WD (e.g. A/1x1/200), normal views per accessible face, equal grid on each, either WD endpoint. Account for per-edge margins, fractional overlap, square pixels, parallel exposures and serial processing. Report minimum defect pixels. List missing mandatory fields.",
            schema=Prediction.model_json_schema(),
        )
        raw, usage = provider(prompt)
        p = Prediction.model_validate_json(raw)
        layout, px, missing = p.layout, p.min_defect_px, p.missing
    elif t:
        result = advise(t, model=provider if mode == "assisted" else None)
        failed = any("failure" in step for step in result["trace"])
        ai = result["ai"]
        layout = ai["layout"] if ai else next(iter(result["picks"].values()), None)
        usage = ai["usage"] if ai else {}
        if layout:
            px = next(r["min_defect_px"] for r in result["rows"] if r["id"] == layout)
    else:
        missing = invalid
    elapsed = time.perf_counter() - start
    reference = search(t) if t else []
    valid = {r["id"]: r for r in reference if r["status"] == "pass"}
    return dict(
        layout=layout,
        ms=round(1000 * elapsed, 3),
        usage=usage,
        violation=layout is not None and layout not in valid,
        feasible=layout in valid,
        decision_correct=(layout in valid if valid else layout is None),
        numeric_correct=(
            px is not None and abs(valid[layout]["min_defect_px"] - px) < 0.01
        )
        if layout in valid
        else None,
        missing_correct=set(missing) == {k for k, v in data.items() if v is None},
        tool_failure=failed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    for name, data in cases():
        for mode in ["rules", "only", "assisted"] if args.live else ["rules"]:
            runs = []
            for _ in range(3):
                try:
                    runs.append(trial(data, mode))
                except Exception as e:
                    if mode == "rules":
                        raise
                    runs.append(dict(error=type(e).__name__, tool_failure=True))
            print(
                json.dumps(
                    dict(
                        case=name,
                        mode=mode,
                        runs=runs,
                        consistent=all("layout" in r for r in runs)
                        and len({r.get("layout") for r in runs}) == 1,
                    )
                )
            )


if __name__ == "__main__":
    main()
