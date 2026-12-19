"""Camera-setup calculator for moving-part visual inspection (spatial sampling, motion blur, FPS).

Relates sensor geometry, field of view (FOV), minimum defect size, and part velocity on a
conveyor or sorting chute to:
  1. Spatial resolution (px/mm, mm/px) and pixels per defect — both on the native camera
     sensor and after resizing to the detector's input tensor (e.g., 1024 px -> 256 px).
  2. Thin-lens magnification and working distance (or required focal length).
  3. Longest allowable exposure time t_max that keeps motion blur within b_max pixels.
  4. Minimum continuous area-scan frame rate (with frame-to-frame overlap) and the resulting
     per-frame inference latency budget in milliseconds.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CameraSetupConfig:
    """Physical and optical parameters for an area-scan inspection station."""

    fov_width_mm: float
    sensor_width_px: int
    smallest_defect_mm: float
    part_speed_m_s: float
    max_motion_blur_px: float = 1.0
    fov_height_mm: float | None = None
    sensor_height_px: int | None = None
    model_input_px: int | None = 256
    min_pixels_per_defect: float = 3.0
    frame_overlap: float = 0.20
    pixel_pitch_um: float | None = None
    focal_length_mm: float | None = None
    working_distance_mm: float | None = None


@dataclass(frozen=True)
class CameraSetupReport:
    """Computed optical, timing, and real-time throughput constraints."""

    fov_width_mm: float
    fov_height_mm: float
    sensor_width_px: int
    sensor_height_px: int
    px_per_mm_sensor: float
    mm_per_px_sensor: float
    pixels_per_defect_sensor: float
    pixels_per_defect_model: float | None
    meets_sensor_sampling: bool
    meets_model_sampling: bool | None
    max_motion_blur_px: float
    max_motion_blur_mm: float
    max_motion_blur_model_px: float | None
    max_exposure_us: float
    max_exposure_ms: float
    min_fps_continuous: float
    frame_budget_ms: float
    magnification: float | None
    working_distance_mm: float | None
    focal_length_mm: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def motion_blur_px(exposure_us: float, part_speed_m_s: float, px_per_mm: float) -> float:
    """Motion blur in pixels given exposure time (microseconds), speed (m/s), and resolution (px/mm)."""
    if exposure_us < 0 or part_speed_m_s < 0 or px_per_mm <= 0:
        raise ValueError("exposure_us and part_speed_m_s must be >= 0, and px_per_mm must be > 0")
    travel_mm = (part_speed_m_s * 1e3) * (exposure_us * 1e-6)
    return travel_mm * px_per_mm


def max_exposure_us(max_blur_px: float, part_speed_m_s: float, px_per_mm: float) -> float:
    """Longest exposure (microseconds) keeping motion blur <= `max_blur_px`."""
    if max_blur_px <= 0 or part_speed_m_s <= 0 or px_per_mm <= 0:
        raise ValueError("max_blur_px, part_speed_m_s, and px_per_mm must all be > 0")
    max_blur_mm = max_blur_px / px_per_mm
    speed_mm_s = part_speed_m_s * 1e3
    return (max_blur_mm / speed_mm_s) * 1e6


def thin_lens_working_distance_mm(focal_length_mm: float, magnification: float) -> float:
    """Object-to-lens-principal-plane working distance u = f * (1 + 1/M) from thin-lens optics."""
    if focal_length_mm <= 0 or magnification <= 0:
        raise ValueError("focal_length_mm and magnification must be > 0")
    return focal_length_mm * (1.0 + 1.0 / magnification)


def thin_lens_focal_length_mm(working_distance_mm: float, magnification: float) -> float:
    """Required focal length f = WD / (1 + 1/M) for a target working distance and magnification."""
    if working_distance_mm <= 0 or magnification <= 0:
        raise ValueError("working_distance_mm and magnification must be > 0")
    return working_distance_mm / (1.0 + 1.0 / magnification)


def compute_camera_setup(cfg: CameraSetupConfig) -> CameraSetupReport:
    """Validate inputs and compute spatial sampling, max exposure, thin-lens geometry, and FPS budget."""
    if cfg.fov_width_mm <= 0:
        raise ValueError("fov_width_mm must be > 0")
    if cfg.sensor_width_px <= 0:
        raise ValueError("sensor_width_px must be > 0")
    if cfg.smallest_defect_mm <= 0:
        raise ValueError("smallest_defect_mm must be > 0")
    if cfg.part_speed_m_s <= 0:
        raise ValueError("part_speed_m_s must be > 0")
    if cfg.max_motion_blur_px <= 0:
        raise ValueError("max_motion_blur_px must be > 0")
    if cfg.min_pixels_per_defect <= 0:
        raise ValueError("min_pixels_per_defect must be > 0")
    if not (0.0 <= cfg.frame_overlap < 1.0):
        raise ValueError("frame_overlap must satisfy 0.0 <= frame_overlap < 1.0")
    if cfg.model_input_px is not None and cfg.model_input_px <= 0:
        raise ValueError("model_input_px must be > 0 when provided")

    sensor_h_px = cfg.sensor_height_px if cfg.sensor_height_px is not None else cfg.sensor_width_px
    if sensor_h_px <= 0:
        raise ValueError("sensor_height_px must be > 0")

    fov_h_mm = (
        cfg.fov_height_mm
        if cfg.fov_height_mm is not None
        else cfg.fov_width_mm * (sensor_h_px / cfg.sensor_width_px)
    )
    if fov_h_mm <= 0:
        raise ValueError("fov_height_mm must be > 0")

    px_per_mm = cfg.sensor_width_px / cfg.fov_width_mm
    mm_per_px = 1.0 / px_per_mm
    ppd_sensor = cfg.smallest_defect_mm * px_per_mm
    meets_sensor = ppd_sensor >= cfg.min_pixels_per_defect

    if cfg.model_input_px is not None:
        scale = cfg.model_input_px / cfg.sensor_width_px
        ppd_model = ppd_sensor * scale
        meets_model = ppd_model >= cfg.min_pixels_per_defect
        blur_model_px = cfg.max_motion_blur_px * scale
    else:
        ppd_model = None
        meets_model = None
        blur_model_px = None

    blur_mm = cfg.max_motion_blur_px * mm_per_px
    exp_us = max_exposure_us(cfg.max_motion_blur_px, cfg.part_speed_m_s, px_per_mm)
    exp_ms = exp_us * 1e-3

    # Continuous area-scan coverage along travel axis (fov_height_mm) with overlap
    effective_advance_mm = fov_h_mm * (1.0 - cfg.frame_overlap)
    min_fps = (cfg.part_speed_m_s * 1e3) / effective_advance_mm
    budget_ms = 1e3 / min_fps

    mag = None
    wd_mm = cfg.working_distance_mm
    fl_mm = cfg.focal_length_mm
    if cfg.pixel_pitch_um is not None:
        if cfg.pixel_pitch_um <= 0:
            raise ValueError("pixel_pitch_um must be > 0")
        sensor_w_mm = cfg.sensor_width_px * cfg.pixel_pitch_um * 1e-3
        mag = sensor_w_mm / cfg.fov_width_mm
        if fl_mm is not None and wd_mm is None:
            wd_mm = thin_lens_working_distance_mm(fl_mm, mag)
        elif wd_mm is not None and fl_mm is None:
            fl_mm = thin_lens_focal_length_mm(wd_mm, mag)

    return CameraSetupReport(
        fov_width_mm=cfg.fov_width_mm,
        fov_height_mm=fov_h_mm,
        sensor_width_px=cfg.sensor_width_px,
        sensor_height_px=sensor_h_px,
        px_per_mm_sensor=px_per_mm,
        mm_per_px_sensor=mm_per_px,
        pixels_per_defect_sensor=ppd_sensor,
        pixels_per_defect_model=ppd_model,
        meets_sensor_sampling=meets_sensor,
        meets_model_sampling=meets_model,
        max_motion_blur_px=cfg.max_motion_blur_px,
        max_motion_blur_mm=blur_mm,
        max_motion_blur_model_px=blur_model_px,
        max_exposure_us=exp_us,
        max_exposure_ms=exp_ms,
        min_fps_continuous=min_fps,
        frame_budget_ms=budget_ms,
        magnification=mag,
        working_distance_mm=wd_mm,
        focal_length_mm=fl_mm,
    )
