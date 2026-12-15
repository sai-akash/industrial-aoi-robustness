"""Orthographic projections of a face-local rig."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def diagram(view: dict, overlap: float, light: str) -> go.Figure:
    f = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Facing " + view["face"] + " · footprints",
            "Side section · optical axes",
        ),
    )
    a, b = view["size_mm"]
    w, h = view["fov_mm"]
    nx, ny = view["grid"]
    z = view["wd_mm"]

    def line(col, x, y, name, color, fill=False, mode="lines"):
        f.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=name,
                mode=mode,
                line=dict(color=color, width=2),
                marker=dict(size=11),
                fill="toself" if fill else None,
                fillcolor="rgba(41,135,156,0.12)",
                showlegend=False,
                hovertemplate=name + " · (%{x:.1f}, %{y:.1f}) mm<extra></extra>",
            ),
            1,
            col,
        )

    def rect(x, y, u, v, name, color):
        line(
            1,
            [x - u / 2, x + u / 2, x + u / 2, x - u / 2, x - u / 2],
            [y - v / 2, y - v / 2, y + v / 2, y + v / 2, y - v / 2],
            name,
            color,
            True,
        )

    rect(0, 0, a, b, f"{a:g} × {b:g} mm", "#167563")
    line(2, [-a / 2, a / 2], [0, 0], "Face", "#167563")
    for i in range(nx):
        x = (i - (nx - 1) / 2) * w * (1 - overlap)
        for j in range(ny):
            y = (j - (ny - 1) / 2) * h * (1 - overlap)
            rect(x, y, w, h, "FOV", "#4166cd")
            line(1, [x], [y], "Camera", "#163769", mode="markers")
        line(2, [x - w / 2, x, x + w / 2], [0, z, 0], "FOV", "#4166cd", True)
        line(2, [x], [z], f"Camera · WD {z:g} mm", "#163769", mode="markers")
        f.add_annotation(
            x=x,
            y=0,
            ax=x,
            ay=z,
            xref="x2",
            yref="y2",
            axref="x2",
            ayref="y2",
            arrowhead=2,
            arrowcolor="#163769",
        )
        offset, level = {
            "Backlight": (0, -0.12),
            "Coaxial": (0, 0.6),
            "Dark field": (0.6, 0.05),
            "Directional bar": (0.6, 0.18),
            "Diffuse dome": (0.36, 0.25),
        }.get(light, (0.16, 0.65))
        line(2, [x + offset * w], [level * z], light, "#ee951f", mode="markers")
    f.update_xaxes(title_text="mm")
    f.update_yaxes(scaleanchor="x", row=1, col=1)
    f.update_yaxes(title_text="Distance (mm)", row=1, col=2)
    return f.update_layout(
        height=365, margin=dict(t=45, l=10, r=10, b=10), template="plotly_white"
    )
