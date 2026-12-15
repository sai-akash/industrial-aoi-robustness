"""Planar, normal-incidence screening. All distances in mm unless labelled."""

from math import ceil, isclose
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic import PositiveFloat as P
from pydantic import PositiveInt as I

Face = Literal["top", "bottom", "front", "back", "left", "right"]
Pair = tuple[P, P]


class Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )


class Camera(Schema):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,32}$")
    px: tuple[I, I]
    sensor_mm: Pair
    fps: P | None = None
    unit_cost: P | None = None

    @model_validator(mode="after")
    def square_pixels(self):
        if not isclose(
            self.sensor_mm[0] / self.px[0],
            self.sensor_mm[1] / self.px[1],
            rel_tol=0.001,
        ):
            raise ValueError("Provide active sensor dimensions for square pixels")
        return self


class Task(Schema):
    part_mm: tuple[P, P, P]
    geometry: Literal["flat", "cylindrical", "box", "complex"]
    material: Literal["metal", "plastic", "rubber", "fabric", "other"]
    surface: Literal["reflective", "matte", "transparent", "textured"]
    faces: list[Face] = Field(min_length=1, max_length=6)
    accessible: list[Face]
    defect: Literal[
        "scratch",
        "crack",
        "dent",
        "hole",
        "contamination",
        "missing component",
        "assembly error",
    ]
    defect_mm: Pair
    orientation: str = Field(min_length=1)
    contrast: Literal["low", "medium", "high", "unknown"]
    coverage_pct: P = Field(le=100)
    motion: Literal["stationary", "conveyor"]
    speed_mm_s: float | None = Field(default=None, ge=0)
    cycle_ms: P
    mount_limit_mm: P
    wd_mm: Pair
    target_px: P
    margin: float = Field(ge=0, le=1)
    overlap: float = Field(ge=0, lt=1)
    max_tiles: I = Field(le=8)
    blur_limit_px: P
    exposure_us: P
    overhead_ms: float | None = Field(default=None, ge=0)
    processing_ms_per_view: P | None = None
    budget: P | None = None
    cameras: list[Camera] = Field(min_length=1, max_length=30)
    assumed: list[str]

    @model_validator(mode="after")
    def consistency(self):
        if (self.motion == "conveyor") != bool(self.speed_mm_s):
            raise ValueError(
                "Conveyor needs positive speed_mm_s, stationary needs zero or null"
            )
        if self.wd_mm[0] > self.wd_mm[1]:
            raise ValueError("Reversed working distance range")
        if len(set(self.faces)) != len(self.faces) or len(
            {c.name for c in self.cameras}
        ) != len(self.cameras):
            raise ValueError("Duplicate faces or camera names")
        if set(self.assumed) - set(type(self).model_fields):
            raise ValueError("Unknown assumed field")
        return self


def lens(sensor: float, fov: float, wd: float) -> tuple[float, float]:
    m = sensor / fov
    return m, wd * m / (1 + m)


def motion(speed: float, us: float, pitch: float, limit: float) -> dict:
    shift = speed * us / 1e6
    return dict(
        shift_mm=shift,
        blur_px=shift / pitch,
        max_us=limit * pitch * 1e6 / speed if speed else None,
    )


def plane(t: Task, face: str) -> Pair:
    x, y, z = t.part_mm
    if face in ("top", "bottom"):
        return x, y
    return (x if face in ("front", "back") else y), z


def view(t: Task, c: Camera, face: str, nx: int, ny: int, wd: float) -> dict:
    size = plane(t, face)
    span = [1 + (n - 1) * (1 - t.overlap) for n in (nx, ny)]
    need = [d * (1 + 2 * t.margin) / s for d, s in zip(size, span)]
    pitch = max(d / p for d, p in zip(need, c.px))
    fov = [p * pitch for p in c.px]
    required = min(t.defect_mm) / t.target_px
    m, f = lens(c.sensor_mm[0], fov[0], wd)
    return dict(
        face=face,
        grid=[nx, ny],
        size_mm=size,
        fov_mm=fov,
        required_mm_px=required,
        min_px=[ceil(d / required - 1e-10) for d in need],
        max_fov_mm=[p * required for p in c.px],
        mm_px=pitch,
        defect_px=min(t.defect_mm) / pitch,
        magnification=m,
        focal_mm=f,
        wd_mm=wd,
        **motion(t.speed_mm_s or 0, t.exposure_us, pitch, t.blur_limit_px),
    )


def evaluate(t: Task, c: Camera, nx: int, ny: int, wd: float) -> dict:
    errors = []
    pending = []
    if not t.wd_mm[0] <= wd <= min(t.wd_mm[1], t.mount_limit_mm):
        errors.append("Increase mounting clearance or lower minimum WD")
    hidden = sorted(set(t.faces) - set(t.accessible))
    views = [view(t, c, s, nx, ny, wd) for s in t.faces if s not in hidden]
    count = len(views) * nx * ny
    area = lambda s: plane(t, s)[0] * plane(t, s)[1]
    coverage = 100 * sum(area(v["face"]) for v in views) / sum(map(area, t.faces))
    if t.geometry in ("complex", "cylindrical"):
        pending.append("Curvature or occlusions require CAD and measured views")
        coverage = None
    if not count or (coverage is not None and coverage + 1e-9 < t.coverage_pct):
        errors.append("Expose more required faces")
    for v in views:
        if v["defect_px"] + 1e-9 < t.target_px:
            errors.append(v["face"] + ": increase resolution or tile more tightly")
        if v["blur_px"] > t.blur_limit_px + 1e-9:
            errors.append(v["face"] + ": shorten exposure or slow conveyor")
    frame = 1000 / c.fps if c.fps else None
    if frame is None:
        pending.append("Verify frame rate")
    if t.processing_ms_per_view is None or t.overhead_ms is None:
        pending.append("Measure end-to-end latency")
    latency = (
        t.exposure_us / 1000
        + (t.overhead_ms or 0)
        + count * (t.processing_ms_per_view or 0)
    )
    if latency > t.cycle_ms or (frame or 0) > t.cycle_ms:
        errors.append("Reduce latency or increase cycle time / camera FPS")
    cost = c.unit_cost * count if c.unit_cost else None
    if t.budget and cost is None:
        pending.append("Obtain installed prices")
    if t.budget and cost and cost > t.budget:
        errors.append("Reduce installed cost or raise budget")
    return dict(
        id=f"{c.name}/{nx}x{ny}/{wd:g}",
        views=views,
        count=count,
        hidden=hidden,
        coverage_pct=coverage,
        frame_ms=frame,
        latency_lower_ms=latency,
        cost=cost,
        mp=count * c.px[0] * c.px[1] / 1e6,
        min_defect_px=min((v["defect_px"] for v in views), default=0),
        max_blur_px=max((v["blur_px"] for v in views), default=0),
        errors=errors,
        pending=pending,
        status="reject" if errors else "pending" if pending else "pass",
    )


def search(t: Task) -> list[dict]:
    lo, hi = t.wd_mm
    return [
        evaluate(t, c, x, y, w)
        for c in t.cameras
        for x in range(1, t.max_tiles + 1)
        for y in range(1, t.max_tiles // x + 1)
        for w in sorted({lo, max(lo, min(hi, t.mount_limit_mm))})
    ]
