"""One orchestration path for CLI and UI. Never render free-form model text."""

import json
import os
import time
from typing import Literal
from urllib.request import Request, urlopen

from .optics import Schema, Task, search
from .options import lighting, rank


class Choice(Schema):
    layout: str | None
    light: str | None
    missing: list[str]
    rationale: Literal["sampling", "glare", "motion", "cost", "coverage", "missing"]


def provider(prompt: dict) -> tuple[str, dict]:
    endpoint = os.environ["ADVISOR_URL"]
    if not endpoint.startswith(("https://", "http://localhost:", "http://127.0.0.1:")):
        raise ValueError("Use HTTPS or local inference")
    headers = {"Content-Type": "application/json"}
    if os.getenv("ADVISOR_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["ADVISOR_KEY"]
    body = dict(
        model=os.environ["ADVISOR_MODEL"],
        messages=[dict(role="user", content=json.dumps(prompt))],
        response_format={"type": "json_object"},
        temperature=0,
    )
    with urlopen(
        Request(endpoint, json.dumps(body).encode(), headers), timeout=45
    ) as response:
        data = json.load(response)
    return data["choices"][0]["message"]["content"], data.get("usage", {})


def advise(t: Task, priority: str = "Balanced", captures=(), model=None) -> dict:
    trace = []

    def call(fn, *args):
        start = time.perf_counter()
        value = fn(*args)
        trace.append(
            dict(tool=fn.__name__, ms=round(1000 * (time.perf_counter() - start), 3))
        )
        return value

    rows = call(search, t)
    picks = call(rank, rows, priority)
    notes = []
    for capture in captures:
        detection = capture.get("detection")
        if detection:
            notes.append(
                f"{detection['model']} · {detection['verdict']}. {detection['acquisition']['advice']}"
            )
            if detection["model_ms"] > t.cycle_ms:
                notes.append(
                    "This inference took longer than the cycle budget. Profile warm inference separately from reference encoding and setup."
                )
    glare = any(c["saturated_pct"] > 1 for c in captures)
    lights = call(lighting, t, glare)
    if glare:
        notes.append(
            "Over 1% highlights clipped. Try diffuse light and reduce exposure before repeating."
        )
    if any(c["dark_pct"] > 5 for c in captures):
        notes.append(
            "Check shadows against a grey card and increase illumination before extending exposure."
        )
    if any(c.get("mm_px", 0) * t.target_px > min(t.defect_mm) for c in captures):
        notes.append(
            "Measured sampling misses target in at least one capture. Reduce FOV or add pixels and recalibrate."
        )
    if t.contrast in ("low", "unknown"):
        notes.append(
            "Include borderline defects and matched good areas in every lighting trial."
        )
    defects = [c for c in captures if "contrast_dn" in c]
    if len(defects) > 1:
        best = max(defects, key=lambda c: c["contrast_dn"])
        notes.append(
            "Largest absolute ROI mean difference: "
            + best["file"]
            + ". Repeat blind with matched settings and verify clipping and noise."
        )
    result = dict(
        rows=rows, picks=picks, lights=lights, trace=trace, notes=notes, ai=None
    )
    if model and picks:
        prompt = dict(
            task=t.model_dump(),
            observations=notes,
            available=list(picks.values()),
            lights=[l["name"] for l in lights],
            metrics=[
                {k: v for k, v in r.items() if k != "views"}
                for r in rows
                if r["id"] in picks.values()
            ],
            instruction="Select one available layout and trial or null if none. List missing task fields. Return JSON matching schema.",
            schema=Choice.model_json_schema(),
        )
        try:
            raw, usage = call(model, prompt)
            choice = Choice.model_validate_json(raw)
            if (
                choice.layout not in picks.values()
                or choice.light not in prompt["lights"]
            ):
                raise ValueError("Unavailable option")
            if set(choice.missing) - {
                k for k, v in t.model_dump().items() if v is None
            }:
                raise ValueError("Unverified missing inputs")
            result["ai"] = dict(
                layout=choice.layout,
                light=choice.light,
                focus=choice.rationale,
                usage={
                    k: v
                    for k, v in usage.items()
                    if k in ("prompt_tokens", "completion_tokens", "total_tokens")
                    and type(v) is int
                },
            )
        except Exception as e:
            trace.append(dict(tool="validate suggestion", failure=type(e).__name__))
            notes.append(
                "Model unavailable or invalid response. Using deterministic shortlist."
            )
    return result
