"""Small captures can also travel over the active Streamlit session."""

import base64
import io

import streamlit as st

LIMIT = 20 * 1024 * 1024

_picker = st.components.v2.component(
    "capture_picker",
    html='<input type="file" multiple accept="image/png,image/jpeg" aria-label="Select captures"><p role="status"></p>',
    js="""
    export default function({parentElement, setStateValue, data}) {
        const input = parentElement.querySelector("input");
        const status = parentElement.querySelector("p");
        input.onchange = async () => {
            const files = Array.from(input.files);
            if (files.reduce((sum, f) => sum + f.size, 0) > data.limit) {
                status.textContent = "Choose smaller files (20 MiB total).";
                input.value = "";
                setStateValue("images", []);
                return;
            }
            status.textContent = "Reading images…";
            input.disabled = true;
            try {
                const images = await Promise.all(files.map(file => new Promise((ok, fail) => {
                    const reader = new FileReader();
                    reader.onload = () => ok([file.name, reader.result.split(",")[1]]);
                    reader.onerror = fail;
                    reader.readAsDataURL(file);
                })));
                setStateValue("images", images);
                status.textContent = images.length + " selected";
            } catch {
                status.textContent = "Could not read the selected files.";
                setStateValue("images", []);
            } finally {
                input.disabled = false;
            }
        };
    }
    """,
)


def preview_files(key: str = "preview_picker") -> list[io.BytesIO]:
    result = _picker(key=key, data={"limit": LIMIT}, on_images_change=lambda: None)
    files = []
    remaining = LIMIT
    try:
        for name, encoded in result.images or []:
            if len(encoded) > 4 * ((remaining + 2) // 3):
                raise ValueError
            blob = base64.b64decode(encoded, validate=True)
            remaining -= len(blob)
            if remaining < 0 or not blob.startswith(
                (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")
            ):
                raise ValueError
            image = io.BytesIO(blob)
            image.name = name
            files.append(image)
    except (ValueError, TypeError):
        st.error("Select PNG or JPEG files totaling at most 20 MiB.")
        return []
    return files
