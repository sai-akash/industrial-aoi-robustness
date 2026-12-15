"""Session-scoped inference and capture controls."""

import streamlit as st

from . import detection as ai


def controls(alternate):
    method = st.selectbox(
        "Anomaly detector", [ai.WIN, ai.PC, ai.DINO, "Scratch screen only"]
    )
    part = ""
    refs = ()
    threshold = None
    if method == ai.WIN:
        part = st.text_input(
            "Component name for WinCLIP", "metal surface", max_chars=60
        ).strip()
        st.caption(
            "No references required. The default 0.5 boundary compares abnormal and normal prompts. It is not a calibrated defect probability."
        )
    elif method in (ai.PC, ai.DINO):
        st.caption(
            "Supply 1–16 distinct good parts with matching pose and illumination. Keep inspection photos separate."
        )
        if alternate:
            from .preview_upload import preview_files

            st.write("Good reference photos")
            files = preview_files("normal_bank")
        else:
            files = st.file_uploader(
                "Good reference photos",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
            )
        refs = tuple(f.getvalue() for f in files)
    if method != "Scratch screen only":
        threshold = st.number_input(
            "Optional validated score threshold",
            min_value=0.0,
            value=None,
            key="threshold" + method,
            format="%.5f",
        )
        if method in (ai.PC, ai.DINO) and threshold is None:
            st.caption(
                "Distance scores need a threshold from independent validation data for a binary decision."
            )
    return method, part, refs, threshold


def display(config, blob, img, task):
    method, part, refs, threshold = config
    if method == "Scratch screen only":
        return None, None
    if method == ai.WIN and not part:
        st.info("Enter the component name for WinCLIP.")
        return None, None
    try:
        ids = ai.validate_inputs(method, blob, refs)
        key = (method, part, tuple(ids), ai.digest(blob))
        cache = st.session_state.setdefault("anomaly_maps", {})
        if key not in cache:
            with st.spinner(
                f"Running {method} on CPU… First use loads pretrained weights."
            ):
                if len(cache) >= 32:
                    cache.pop(next(iter(cache)))
                cache[key] = ai.infer(method, blob, refs, part)
        meta, heat = cache[key]
    except Exception as exc:
        st.warning(
            f"{method} could not run ({type(exc).__name__}). "
            + (
                str(exc)
                if isinstance(exc, ValueError)
                else "Check AI dependencies, checkpoint access and reference images."
            )
        )
        return None, None
    verdict = ai.interpret(method, meta["score"], threshold)
    meta = dict(
        meta,
        verdict=verdict,
        threshold=0.5 if method == ai.WIN and threshold is None else threshold,
    )
    st.metric(method + " · " + verdict, f"{meta['score']:.5f}")
    visual = ai.overlay(img, heat)
    st.image(visual, width="stretch")
    st.caption(
        "Relative anomaly heatmap · brighter areas have higher local scores within this image. A hotspot alone does not establish a defect."
    )
    quality = ai.guidance(img, task, verdict)
    st.caption(
        f"Dark {quality['dark_pct']:.1f}% · clipped {quality['saturated_pct']:.1f}% · sharpness {quality['laplacian_var']:.1f} · model {meta['model_ms']:.0f} ms"
    )
    st.info("Try " + quality["light"] + ". " + quality["advice"])
    meta["acquisition"] = quality
    return meta, visual
