import hashlib
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from advisor import live
from advisor.agent import advise, provider
from advisor.diagram import diagram
from advisor.images import ROI, measure
from advisor.optics import Task, search
from advisor.options import lighting, rank
from advisor.report import report
from advisor.screen import background_box, screen
from src.augmentations import apply_augmentation

st.set_page_config(page_title="AOI · Setup advisor", layout="wide")
st.markdown(
    """<style>.block-container{padding-top:4rem;max-width:1380px}
[data-testid="stMetric"]{background:#edf5f5;color:#103940;padding:12px 18px;border-radius:10px}
h1{letter-spacing:-.04em}</style>""",
    unsafe_allow_html=True,
)
st.caption("INDUSTRIAL AOI    /    ACQUISITION ENGINEERING")
st.title("Camera setup advisor")
st.caption("Screen a concept, inspect the optical margins and verify it on the bench.")
define, generate, compare, experiment, export = st.tabs(
    [
        "01   Requirements",
        "02   Candidates",
        "03   Optical layout",
        "04   Captures",
        "05   Review & export",
    ]
)
with define:
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.subheader("Inspection brief")
        st.caption(
            "Reflective bracket example · all starter values are assumptions. Operating controls override JSON."
        )
        raw = st.text_area(
            "Task JSON", Path("advisor/example.json").read_text(), height=290
        )
        st.download_button(
            "Download schema",
            json.dumps(Task.model_json_schema(), indent=2),
            "task-schema.json",
        )
        st.file_uploader("Reference only", type=["jpg", "jpeg", "png"], key="ref")
        if st.session_state.ref:
            st.image(st.session_state.ref, width=300)
    try:
        base = Task.model_validate_json(raw)
    except ValidationError as e:
        st.error("Resolve missing or inconsistent inputs before continuing.")
        st.json(e.errors(include_input=False, include_context=False, include_url=False))
        st.stop()
    with right:
        st.subheader("Operating point")
        st.caption("Update the minimum feature and timing to see the shortlist change.")
        a, b = st.columns(2)
        d = a.number_input(
            "Defect width (mm)",
            min_value=0.000001,
            value=base.defect_mm[1],
            format="%.6f",
        )
        goal = b.number_input(
            "Target (px across defect)", min_value=0.001, value=base.target_px
        )
        us = a.number_input("Exposure (µs)", min_value=0.001, value=base.exposure_us)
        speed = b.number_input(
            "Travel (mm/s)",
            min_value=0.0,
            value=base.speed_mm_s or 0.0,
            disabled=base.motion == "stationary",
        )
        priority = st.radio(
            "First selection", ["Balanced", "Economy", "Detail"], horizontal=True
        )
        try:
            t = Task.model_validate(
                {
                    **base.model_dump(),
                    "defect_mm": [base.defect_mm[0], d],
                    "target_px": goal,
                    "exposure_us": us,
                    "speed_mm_s": speed,
                }
            )
        except ValidationError as e:
            st.error(str(e))
            st.stop()
        st.info(
            f"{t.defect.title()} · {t.material} / {t.surface} · {', '.join(t.faces)} · {t.cycle_ms:g} ms cycle"
        )
        st.caption(
            "In JSON, remove confirmed fields from assumed. Missing optional data stays unknown. See README for units."
        )
rows = search(t)
picks = rank(rows, priority)
lights = lighting(t)
with generate:
    st.subheader("Shortlist")
    if not picks:
        st.warning(
            "No confirmed numerical fit. Review rejected and pending layouts below."
        )
    for col, (label, key) in zip(st.columns(3), picks.items()):
        r = next(r for r in rows if r["id"] == key)
        col.metric(label, key)
        col.caption(
            f"Installed estimate {r['cost'] if r['cost'] is not None else 'unknown'} · {r['max_blur_px']:.2f} px blur"
        )
        col.write(
            f"{r['count']} camera(s) · {r['min_defect_px']:.2f} px/defect · {r['mp']:.1f} MP"
        )
    st.caption(
        "IDs show camera / grid per face / WD in mm. Reserve Economy first, Detail second, then Balanced from remaining layouts. First selection sets review order. Economy minimizes total price when all are priced, otherwise camera count. Balanced minimizes count then blur. Detail maximizes sampling."
    )
    st.dataframe(
        [{k: v for k, v in r.items() if k != "views"} for r in rows], hide_index=True
    )
    st.subheader("Illumination trials")
    for item in lights:
        with st.expander(item["name"] + " · " + item["reason"]):
            st.write(item["position"], item["test"])
            st.write("Risk — " + item["risk"] + " Alternative — " + item["alternative"])
with compare:
    options = {r["id"]: r for r in rows}
    a, b = st.columns(2)
    chosen = a.selectbox(
        "Configuration", list(dict.fromkeys([*picks.values(), *options]))
    )
    r = options[chosen]
    light = b.selectbox("Light trial", [i["name"] for i in lights])
    if r["errors"] or r["pending"]:
        st.warning(" · ".join(r["errors"] + r["pending"]))
    if r["hidden"]:
        st.error("Unseen faces — " + ", ".join(r["hidden"]))
    if r["views"]:
        face = st.radio(
            "Inspection plane", [v["face"] for v in r["views"]], horizontal=True
        )
        v = next(v for v in r["views"] if v["face"] == face)
        for col, (k, val) in zip(
            st.columns(4),
            [
                ("Sampling", f"{v['mm_px'] * 1000:.2f} µm/px"),
                ("Defect", f"{v['defect_px']:.2f} px"),
                ("Lens estimate", f"{v['focal_mm']:.1f} mm"),
                ("Blur", f"{v['blur_px']:.2f} px"),
            ],
        ):
            col.metric(k, val)
        st.plotly_chart(diagram(v, t.overlap, light), width="stretch")
        st.caption(
            "Green = selected plane · blue = normal camera and field · amber = approximate source. Side projection merges rows. No ray tracing or occlusion test."
        )
        st.caption(
            f"Plane {v['size_mm'][0]:g} × {v['size_mm'][1]:g} mm · field {v['fov_mm'][0]:.2f} × {v['fov_mm'][1]:.2f} mm · WD {v['wd_mm']:g} mm. Thin lens f ≈ WD × m / (1 + m), m = sensor width / field width."
        )
        st.json(v, expanded=True)
    st.info(
        "Sampling = max(required width / columns, required height / rows). Defect pixels = minimum defect / sampling. Blur = speed × exposure in seconds / sampling. Shorter exposures may require more light to avoid noisy gain. Verify lens focus, MTF, distortion, depth of field and illumination physically. Sampling alone cannot guarantee detection."
    )

captures = []
originals = {}
heatmaps = {}
with experiment:
    st.subheader("Controlled comparison")
    st.caption(
        "Upload 8-bit PNG or JPEG captures. Scratch screening runs automatically. Crop to the surface first. This experimental check cannot certify a part as defect-free."
    )
    alternate = st.toggle(
        "Use alternate upload", help="Try this if the normal upload returns HTTP 403."
    )
    detector = live.controls(alternate)
    st.write("Inspection photos")
    if alternate:
        from advisor.preview_upload import preview_files

        st.caption("Choose PNG or JPEG files together, up to 20 MiB total.")
        files = preview_files()
    else:
        files = st.file_uploader(
            "Compare captures", type=["jpg", "jpeg", "png"], accept_multiple_files=True
        )
    columns = st.columns(2)
    for index, file in enumerate(files):
        with columns[index % 2]:
            blob = file.getvalue()
            digest = hashlib.sha256(blob).hexdigest()
            key = str(index) + digest
            try:
                img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError("Unreadable image")
                h, w = img.shape
                st.write(file.name, f"· {w} × {h}")
                detection, visual = live.display(detector, blob, img, t)
                st.caption("Independent OpenCV scratch check")
                result = screen(img, t.defect)
                label = result["status"]
                boxes_found = result["boxes"]
                if boxes_found:
                    st.warning(label)
                elif label == "Needs review":
                    st.info(label)
                else:
                    st.write("**" + label + "**")
                st.caption(result["reason"])
                overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                if result["segments"]:
                    st.caption(
                        "Red traces show candidate segments. One scratch can produce several traces, and overlapping scratches may be missed. These are not scratch counts."
                    )
                    for x, y, u, v in result["segments"]:
                        cv2.line(
                            overlay,
                            (x, y),
                            (u, v),
                            (255, 55, 50),
                            max(1, max(w, h) // 500),
                            cv2.LINE_AA,
                        )
                st.image(overlay, width="stretch")
                if not st.toggle(
                    "Inspect measurements or add to report", key=key + "measure"
                ):
                    continue
                settings = st.text_input(
                    "Layout, light, WD, exposure, gain and observations", key=key
                )
                use_defect = st.checkbox(
                    "Measure a specific mark",
                    value=bool(boxes_found),
                    key=key + "mark" + label,
                )
                clean = not use_defect
                st.caption(
                    "Measurement boxes only. Adjust x, y, width, height in pixels. Verify the green background and blue uniform patch before confirming."
                )
                feature = (
                    boxes_found[0]
                    if boxes_found
                    else [w // 4, h // 2, max(1, w // 10), max(1, h // 10)]
                )
                background = background_box(feature, w, h)
                marked = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                preview = st.empty()
                regions = []
                boxes = [
                    ("Mark · red", feature, (255, 50, 50)),
                    ("Background · green", background, (30, 255, 90)),
                    (
                        "Uniform · blue",
                        [3 * w // 4, h // 2, max(1, w // 10), max(1, h // 10)],
                        (50, 150, 255),
                    ),
                ]
                for name, coords, color in boxes[1:] if clean else boxes:
                    values = st.text_input(
                        name,
                        ",".join(map(str, coords)),
                        key=key + name,
                    )
                    u, v0, rw, rh = map(int, values.split(","))
                    region = ROI(x=u, y=v0, width=rw, height=rh)
                    region.crop(img)
                    regions.append(region)
                    cv2.rectangle(marked, (u, v0), (u + rw - 1, v0 + rh - 1), color, 2)
                    preview.image(marked, width="stretch")
                ref = st.text_input(
                    "Reference mm, pixels (optional)", key=key + "scale"
                )
                scale = tuple(map(float, ref.split(","))) if ref else None
                if clean:
                    regions.insert(0, None)
                m = measure(img, *regions, scale)
                st.area_chart(m["histogram"], height=130)
                st.dataframe(
                    {k: [val] for k, val in m.items() if k != "histogram"},
                    hide_index=True,
                )
                if (
                    st.checkbox(
                        "Confirm ROIs and include in review",
                        key=key + "ok" + label + str(use_defect),
                    )
                    and settings.strip()
                ):
                    originals[digest] = blob
                    if visual is not None:
                        heatmaps[digest] = cv2.imencode(
                            ".png", cv2.cvtColor(visual, cv2.COLOR_RGB2BGR)
                        )[1].tobytes()
                    captures.append(
                        dict(
                            file=file.name,
                            sha256=digest,
                            settings=settings,
                            capture_type=label,
                            screening=result,
                            detection=detection,
                            regions=[r.model_dump() if r else None for r in regions],
                            reference=scale,
                            **m,
                        )
                    )
                elif not settings.strip():
                    st.caption("Record settings to include this capture.")
                with st.expander("Synthetic stress test · severity 1, seed 42"):
                    st.dataframe(
                        [
                            dict(
                                change=k,
                                **{
                                    a: b
                                    for a, b in measure(
                                        apply_augmentation(
                                            img, k, 1, np.random.default_rng(42)
                                        ),
                                        *regions,
                                    ).items()
                                    if a != "histogram"
                                },
                            )
                            for k in ("noise", "blur", "brightness")
                        ]
                    )
            except (ValueError, cv2.error) as error:
                st.warning(str(error))
    st.caption(
        "Dark ≤5 and clipped ≥250 in 8-bit grey. Histogram bins 0–255. Canny edge fraction and Laplacian variance are relative indicators only. Texture inflates patch noise. CNR = absolute mean difference / patch SD. No detection guarantee."
    )
    with st.expander("Historical MVTec screw results · separate experiment"):
        st.caption(
            "Do not extrapolate AUROC or laptop timing to new parts. Negative time left rules out this serial timing example."
        )
        hist = pd.read_csv("results/efficiency_results.csv")
        hist["remaining_ms"] = (
            t.cycle_ms
            - (t.overhead_ms or 0)
            - t.exposure_us / 1000
            - r["count"] * hist.latency_b1_mean_ms
        )
        st.dataframe(hist)
        st.dataframe(pd.read_csv("results/robustness_results.csv"))
with export:
    st.subheader("Bench review")
    st.caption(
        "Optional model sends task data, shortlisted metrics and derived notes including a capture filename to the configured endpoint. No image bytes or API keys enter the report."
    )
    use = st.button("Request optional model selection")
    run = advise(t, priority, captures, provider if use else None)
    fingerprint = json.dumps([t.model_dump(), priority, captures])
    if use:
        st.session_state["proposal"] = (fingerprint, run)
    if st.session_state.get("proposal", [None])[0] == fingerprint:
        run = st.session_state.proposal[1]
    if run["ai"]:
        st.write("Validated model selection", run["ai"])
    st.write("Deterministic shortlist", run["picks"] or "No numerical fit")
    for note in run["notes"]:
        st.info(note)
    if not captures:
        st.warning("Physical validation pending. No confirmed captures in this report.")
    st.write("Next lighting trial", run["lights"][0])
    if captures:
        st.dataframe(
            [
                {
                    k: v
                    for k, v in c.items()
                    if k
                    not in (
                        "histogram",
                        "regions",
                        "sha256",
                        "reference",
                        "screening",
                        "detection",
                    )
                }
                for c in captures
            ]
        )
    payload = report(t, run, captures, priority)
    for step in json.loads(payload)["protocol"]:
        st.markdown("- " + step)
    st.download_button(
        "Export engineering report",
        payload,
        "inspection.json",
        "application/json",
        type="primary",
    )
    if originals:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("inspection.json", payload)
            for digest, image_bytes in heatmaps.items():
                archive.writestr("heatmaps/" + digest + ".png", image_bytes)
            for digest, blob in originals.items():
                archive.writestr(
                    "captures/"
                    + digest
                    + (".png" if blob.startswith(b"\x89PNG") else ".jpg"),
                    blob,
                )
        st.download_button(
            "Download report with original captures and heatmaps",
            buf.getvalue(),
            "bench.zip",
            "application/zip",
        )
    st.json(run["trace"])
