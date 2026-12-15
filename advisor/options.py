from .optics import Task

# name -> mechanism and benefit, risk, controlled experiment
LIGHTS = {
    "Dark field": (
        "Grazing rays scatter from fine edges into the lens, isolating scratches.",
        "Texture also scatters.",
        "Sweep incidence from 5° to 25° above the plane at two azimuths.",
    ),
    "Diffuse dome": (
        "A broad solid angle smooths specular hotspots.",
        "Shallow relief can disappear.",
        "Compare with a bare source at matched background level.",
    ),
    "Bright field": (
        "Near-axis return gives an even bright base for dark marks.",
        "Glare may clip detail.",
        "Tilt the source in 5° steps and count clipped pixels.",
    ),
    "Coaxial": (
        "A beam splitter directs normal reflections from flat faces into the lens, highlighting disrupted reflection.",
        "Small tilts darken the entire field.",
        "Shim the part ±2° and repeat.",
    ),
    "Backlight": (
        "Transmission isolates silhouettes and open through-holes.",
        "Opaque surface marks vanish and fixtures can block the beam.",
        "Place a diffuser opposite the lens and compare known open and blocked holes.",
    ),
    "Ring": (
        "Surrounding the lens reduces directional shadows on assemblies.",
        "Circular reflections can obscure features.",
        "Compare full and half-ring illumination.",
    ),
    "Cross-polarized": (
        "Crossed source and lens polarizers suppress polarized reflections on dielectrics.",
        "Light loss and residual metal glare can dominate.",
        "Rotate the analyzer through 90° and check noise at fixed exposure.",
    ),
    "Directional bar": (
        "Oblique rays cast shadows that emphasize relief.",
        "Parallel grooves may vanish.",
        "Rotate the bar by 90° and compare defect contrast.",
    ),
}


def lighting(t: Task, glare: bool = False) -> list[dict]:
    names = []
    if glare:
        names += ["Diffuse dome", "Cross-polarized"]
    if t.defect == "hole" or t.surface == "transparent":
        names += ["Backlight"]
    if t.defect in ("scratch", "crack"):
        names += ["Dark field", "Directional bar"]
    if t.defect == "dent":
        names += ["Directional bar"]
    if t.surface == "reflective":
        names += [
            "Diffuse dome",
            "Coaxial" if t.material == "metal" else "Cross-polarized",
        ]
    if t.defect in ("assembly error", "missing component"):
        names += ["Ring"]
    if t.material in ("rubber", "fabric") or t.surface == "textured":
        names += ["Diffuse dome"]
    names = list(dict.fromkeys(names + ["Bright field", "Ring", "Directional bar"]))[:4]
    result = []
    for i, name in enumerate(names):
        reason, risk, test = LIGHTS[name]
        if name in ("Dark field", "Directional bar"):
            test += f" Start across the feature ({t.orientation}), then rotate."
        result.append(
            dict(
                name=name,
                reason=reason,
                risk=risk,
                test=test,
                alternative=names[(i + 1) % len(names)],
                position="Opposite each accessible camera"
                if name == "Backlight"
                else "Relative to each face normal. Check side fixture clearance."
                if set(t.faces) - {"top"}
                else "Relative to the overhead lens",
            )
        )
    return result


def rank(rows: list[dict], priority: str = "Balanced") -> dict:
    valid = [r for r in rows if r["status"] == "pass"]
    # Discard redundant tiles that buy no sampling on any face.
    seen = set()
    distinct = []
    for row in sorted(valid, key=lambda r: r["count"]):
        signature = (
            row["id"].split("/")[0],
            tuple(round(v["mm_px"], 12) for v in row["views"]),
        )
        if signature not in seen:
            distinct.append(row)
            seen.add(signature)
    valid = distinct
    if not valid:
        return {}
    priced = all(r["cost"] is not None for r in valid)
    keys = {
        "Economy": lambda r: (r["cost"] if priced else r["count"], r["mp"]),
        "Balanced": lambda r: (r["count"], r["max_blur_px"], r["mp"]),
        "Detail": lambda r: (-r["min_defect_px"], r["max_blur_px"], r["count"]),
    }
    result = {}
    if len({r["id"].rsplit("/", 1)[0] for r in valid}) < 3:
        return rank_small(valid, priority, keys)
    for label in ("Economy", "Detail", "Balanced"):
        # Prefer distinct hardware before repeating a layout at another WD.
        if not valid:
            break
        row = min(valid, key=lambda r: (keys[label](r), r["id"]))
        result[label] = row["id"]
        valid = [
            r for r in valid if r["id"].rsplit("/", 1)[0] != row["id"].rsplit("/", 1)[0]
        ]
    # Prioritize the requested criterion in the output, including small shortlists.
    return {k: result[k] for k in dict.fromkeys([priority, *result])}


def rank_small(rows, priority, keys):
    valid = [r for r in rows if r["status"] == "pass"]
    ordered = sorted(valid, key=keys[priority])
    distinct = {}
    for row in ordered:
        distinct.setdefault(row["id"].rsplit("/", 1)[0], row["id"])
    return dict(zip([priority, "Alternative"], distinct.values()))
