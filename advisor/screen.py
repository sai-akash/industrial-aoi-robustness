"""Single-image scratch screening. Thresholds are engineering heuristics."""

import cv2
import numpy as np


def screen(image: np.ndarray, target: str = "scratch") -> dict:
    h, w = image.shape

    def answer(status, reason, boxes=None):
        return dict(
            method="line-profile-v2",
            status=status,
            reason=reason,
            boxes=boxes or [],
            segments=[],
        )

    if target != "scratch":
        return answer(
            "Needs review", "Automatic screening currently covers scratches only."
        )
    if min(h, w) < 64:
        return answer(
            "Needs review",
            "Use a larger surface crop (at least 64 pixels on each axis).",
        )
    scale = min(1.0, 1280 / max(h, w))
    gray = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if min(gray.shape) < 48 or np.mean((gray <= 5) | (gray >= 250)) > 0.25:
        return answer(
            "Needs review",
            "Too much clipping or too little usable area. Reframe the surface.",
        )
    gray = cv2.GaussianBlur(gray, (3, 3), 0.65)
    size = min(gray.shape)
    border = max(3, round(0.04 * size))
    grain = _grain_direction(gray, border)
    candidates = _segments(gray, border, grain)
    if not candidates:
        if np.std(gray) < 1:
            return answer(
                "Needs review", "Insufficient detail. Try another lighting angle."
            )
        return answer(
            "No scratch detected",
            ("Recurring grain was suppressed. " if grain is not None else "")
            + "Faint, short or grain-aligned scratches may be missed.",
        )
    directions = set()
    cells = set()
    lines = []
    boxes = []
    for x, y, u, v in candidates:
        angle = np.arctan2(v - y, u - x) % np.pi
        directions.add(round(6 * angle / np.pi) % 6)
        cells.add(
            (int(4 * (x + u) / 2 / gray.shape[1]), int(4 * (y + v) / 2 / gray.shape[0]))
        )
        x, y, u, v = [int(round(c / scale)) for c in (x, y, u, v)]
        lines.append([x, y, u, v])
        pad = max(2, round(2 / scale))
        left, top = max(0, min(x, u) - pad), max(0, min(y, v) - pad)
        boxes.append(
            [
                left,
                top,
                min(w, max(x, u) + pad + 1) - left,
                min(h, max(y, v) + pad + 1) - top,
            ]
        )
    dense = len(lines) >= 8 and len(cells) >= 4 and len(directions) >= 3
    result = answer(
        "Widespread scratch-like marks" if dense else "Possible scratch",
        "Crossing marks occur across the surface. Check for texture and wear."
        if dense
        else "A narrow mark differs from nearby material. Check for reflections and tooling marks.",
        boxes,
    )
    result["segments"] = lines
    return result


def _grain_direction(gray, border):
    """Estimate a repeated tangent from many gradient votes, excluding extreme edges."""
    crop = gray[border:-border, border:-border].astype(np.float32)
    detail = crop - cv2.GaussianBlur(crop, (0, 0), 3)
    dx = cv2.Sobel(detail, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(detail, cv2.CV_32F, 0, 1)
    mag = np.hypot(dx, dy)
    keep = (mag > 5) & (mag <= np.percentile(mag, 95))
    if keep.mean() < 0.15:
        return None
    # Double angles so opposite sides of a groove vote for the same axis.
    angle = 2 * np.arctan2(dy[keep], dx[keep])
    a, b = np.cos(angle).mean(), np.sin(angle).mean()
    if np.hypot(a, b) > 0.48:
        return float(np.arctan2(b, a) / 2 + np.pi / 2)
    return None


def _segments(gray, border, grain):
    """Trace straight sections, retaining ridges with contrast on both sides."""
    h, w = gray.shape
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return []
    lines = lines[:, 0]
    lengths = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    occupied = np.zeros_like(gray)
    accepted = []
    for i in np.argsort(-lengths):
        length = lengths[i]
        if length < max(13, min(h, w) * 0.045):
            break
        x, y, u, v = lines[i]
        if min(x, u, y, v, w - max(x, u), h - max(y, v)) < border:
            continue
        if abs(x - u) > 0.9 * w or abs(y - v) > 0.9 * h:
            continue
        nx, ny = (y - v) / length, (u - x) / length
        aligned = (
            grain is not None and abs(nx * np.cos(grain) + ny * np.sin(grain)) < 0.24
        )
        # The detector follows a boundary. Search both sides for the ridge centre.
        count = min(80, int(length))
        offsets = np.arange(-9, 10)[:, None]
        xx = np.clip(
            np.rint(np.linspace(x, u, count) + nx * offsets).astype(int), 0, w - 1
        )
        yy = np.clip(
            np.rint(np.linspace(y, v, count) + ny * offsets).astype(int), 0, h - 1
        )
        profile = gray[yy, xx].astype(np.float32)
        center = profile[5:14]
        left = center - profile[:9]
        right = center - profile[10:]
        contrast = (
            np.sign(left) * np.minimum(np.abs(left), np.abs(right)) * (left * right > 0)
        )
        strength = np.abs(np.median(contrast, axis=1))
        k = int(strength.argmax())
        if strength[k] < (32 if aligned else 9):
            continue
        if aligned and length < 0.16 * min(h, w):
            continue
        xs, ys = xx[k + 5], yy[k + 5]
        if np.mean(occupied[ys, xs] > 0) > 0.55:
            continue
        start, end = (int(xs[0]), int(ys[0])), (int(xs[-1]), int(ys[-1]))
        cv2.line(occupied, start, end, 1, 5)
        accepted.append((*start, *end))
    return accepted


def background_box(box: list[int], w: int, h: int) -> list[int]:
    x, y, a, b = box
    for u, v in [(x, y + b + 2), (x, y - b - 2), (x + a + 2, y), (x - a - 2, y)]:
        if 0 <= u <= w - a and 0 <= v <= h - b:
            return [u, v, a, b]
    # A long diagonal can occupy almost the full frame.
    return [0, 0, max(1, x), max(1, y)]
