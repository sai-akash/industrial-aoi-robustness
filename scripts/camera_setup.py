"""
camera_setup.py

CLI calculator and trade-off plot for area-scan camera setup on moving parts
(conveyor belts and gravity-fed sorting chutes).

Computes pixels per defect (native sensor and downsampled model input), thin-lens
working distance, longest allowable exposure time t_max for a target motion-blur
limit, minimum continuous frame rate with frame overlap, and per-frame inference
latency budget compared against the repository's measured CPU detectors.

Usage:
    python scripts/camera_setup.py
    python scripts/camera_setup.py --fov-mm 40 --sensor-px 1024 --defect-mm 0.5 --speed-m-s 1.0 --max-blur-px 1.0 --plot
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from camera_setup import CameraSetupConfig, compute_camera_setup, max_exposure_us  # noqa: E402

# Measured batch-1 CPU p50 latencies (4 threads, 256 px) from sections 3 & 4 of TECHNICAL_REPORT.md
CPU_PIPELINES_MS = [
    ("ONNX PatchCore (r=0.01)", 36.04, "#27ae60"),
    ("PyTorch PatchCore (r=0.01)", 43.90, "#2980b9"),
    ("PyTorch PatchCore (r=0.25)", 330.80, "#c0392b"),
]


def print_report(cfg: CameraSetupConfig) -> None:
    r = compute_camera_setup(cfg)
    print("=" * 72)
    print("AREA-SCAN CAMERA SETUP & MOTION-BLUR EXPOSURE REPORT")
    print("=" * 72)
    print(f"  Field of view (W x H)        : {r.fov_width_mm:.1f} x {r.fov_height_mm:.1f} mm")
    print(f"  Sensor resolution            : {r.sensor_width_px} x {r.sensor_height_px} px")
    print(f"  Spatial sampling (sensor)    : {r.px_per_mm_sensor:.2f} px/mm ({r.mm_per_px_sensor * 1e3:.1f} um/px)")
    if r.magnification is not None:
        print(f"  Optical magnification (M)    : {r.magnification:.4f}x")
    if r.focal_length_mm is not None and r.working_distance_mm is not None:
        print(f"  Lens focal length / WD       : f = {r.focal_length_mm:.1f} mm -> WD = {r.working_distance_mm:.1f} mm")

    s_flag = "OK" if r.meets_sensor_sampling else f"LOW (< {cfg.min_pixels_per_defect:.1f} px)"
    print(f"  Smallest defect ({cfg.smallest_defect_mm:.2f} mm)    : {r.pixels_per_defect_sensor:.2f} px on sensor [{s_flag}]")
    if r.pixels_per_defect_model is not None:
        m_flag = "OK" if r.meets_model_sampling else f"LOW (< {cfg.min_pixels_per_defect:.1f} px after resize)"
        print(f"  At {cfg.model_input_px}x{cfg.model_input_px} model input       : {r.pixels_per_defect_model:.2f} px on model  [{m_flag}]")

    print("-" * 72)
    print(f"  Part speed                   : {cfg.part_speed_m_s:.2f} m/s ({cfg.part_speed_m_s * 1e3:.0f} mm/s)")
    blur_note = f" ({r.max_motion_blur_model_px:.2f} model px)" if r.max_motion_blur_model_px is not None else ""
    print(f"  Motion-blur limit            : <= {r.max_motion_blur_px:.2f} sensor px ({r.max_motion_blur_mm * 1e3:.1f} um){blur_note}")
    print(f"  Max exposure time (t_max)    : {r.max_exposure_us:.1f} us ({r.max_exposure_ms:.3f} ms)")
    print(f"  Min frame rate ({int(cfg.frame_overlap * 100)}% overlap) : {r.min_fps_continuous:.1f} FPS (frame budget: {r.frame_budget_ms:.1f} ms)")
    print("-" * 72)

    feasible = [name for name, ms, _ in CPU_PIPELINES_MS if ms <= r.frame_budget_ms]
    verdict = ", ".join(feasible) if feasible else "None on 4-thread CPU (requires wider FOV, more threads, or GPU)"
    print(f"  Feasible 4-thr CPU pipelines : {verdict}")
    if r.max_exposure_us < 250.0:
        print(
            "  Illumination note            : Short shutter (< 250 us); use strobed LED lighting rather than\n"
            "                                 high analog sensor gain (noise sigma=10 drops PatchCore AUROC\n"
            "                                 0.955 -> 0.687, whereas -30% brightness has no significant drop)."
        )

    print("\nSpeed sweep (same optics & FOV):")
    print(f"  {'Speed (m/s)':>11} | {'t_max (us)':>10} | {'Min FPS':>8} | {'Budget (ms)':>11} | Fastest feasible 4-thr CPU pipeline")
    print("  " + "-" * 68)
    for spd in (0.25, 0.50, 0.80, 1.00, 1.50, 2.50):
        rs = compute_camera_setup(
            CameraSetupConfig(**{**cfg.__dict__, "part_speed_m_s": spd})
        )
        ok = [name for name, ms, _ in CPU_PIPELINES_MS if ms <= rs.frame_budget_ms]
        best = ok[0] if ok else "Exceeds 4-thr CPU budget"
        print(f"  {spd:11.2f} | {rs.max_exposure_us:10.1f} | {rs.min_fps_continuous:8.1f} | {rs.frame_budget_ms:11.1f} | {best}")


def save_plot(cfg: CameraSetupConfig, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    r0 = compute_camera_setup(cfg)
    speeds = np.linspace(0.15, 3.0, 120)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)

    # Panel 1: Max exposure time vs part speed for different motion-blur limits
    ax1 = axes[0]
    for b_lim, col, ls in [(0.5, "#1e8449", "--"), (1.0, "#2980b9", "-"), (2.0, "#e67e22", "-.")]:
        t_us = [max_exposure_us(b_lim, v, r0.px_per_mm_sensor) for v in speeds]
        ax1.plot(speeds, t_us, lw=2.0, ls=ls, color=col, label=f"Blur limit <= {b_lim:.1f} sensor px")
    ax1.axvline(cfg.part_speed_m_s, color="grey", ls=":", lw=1.1, label=f"Design speed ({cfg.part_speed_m_s:.2f} m/s)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Part / stream velocity (m/s)")
    ax1.set_ylabel("Longest exposure time t_max (us, log scale)")
    ax1.set_title(
        f"Motion-Blur Exposure Limit ({r0.px_per_mm_sensor:.1f} px/mm, {r0.pixels_per_defect_sensor:.1f} px / {cfg.smallest_defect_mm} mm defect)",
        fontweight="bold",
        fontsize=10.5,
    )
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Panel 2: Per-frame latency budget vs measured CPU pipelines
    ax2 = axes[1]
    eff_adv_mm = r0.fov_height_mm * (1.0 - cfg.frame_overlap)
    budgets_ms = [1e3 / ((v * 1e3) / eff_adv_mm) for v in speeds]
    ax2.plot(speeds, budgets_ms, lw=2.2, color="#2c3e50", label=f"Frame budget ({int(cfg.frame_overlap * 100)}% FOV overlap)")
    for name, ms, col in CPU_PIPELINES_MS:
        ax2.axhline(ms, color=col, ls="--", lw=1.5, label=f"{name}: {ms:.0f} ms")
    ax2.axvline(cfg.part_speed_m_s, color="grey", ls=":", lw=1.1)
    ax2.set_yscale("log")
    ax2.set_xlabel("Part / stream velocity (m/s)")
    ax2.set_ylabel("Per-frame latency budget (ms, log scale)")
    ax2.set_title(f"Continuous Area-Scan Budget (FOV H = {r0.fov_height_mm:.0f} mm)", fontweight="bold", fontsize=10.5)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8.2, loc="upper right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved trade-off plot to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fov-mm", type=float, default=40.0, help="Horizontal field of view in mm")
    p.add_argument("--fov-height-mm", type=float, default=None, help="Along-track FOV in mm (defaults to aspect-matched)")
    p.add_argument("--sensor-px", type=int, default=1024, help="Sensor width in pixels")
    p.add_argument("--sensor-height-px", type=int, default=None, help="Sensor height in pixels (defaults to square)")
    p.add_argument("--model-px", type=int, default=256, help="Detector input resolution in pixels (0 to disable)")
    p.add_argument("--defect-mm", type=float, default=0.5, help="Smallest target defect size in mm")
    p.add_argument("--min-ppd", type=float, default=3.0, help="Minimum required pixels across smallest defect")
    p.add_argument("--speed-m-s", type=float, default=0.8, help="Part velocity along conveyor or chute in m/s")
    p.add_argument("--max-blur-px", type=float, default=1.0, help="Maximum allowable motion blur in sensor pixels")
    p.add_argument("--overlap", type=float, default=0.20, help="Fractional frame-to-frame overlap [0, 1)")
    p.add_argument("--pitch-um", type=float, default=3.45, help="Sensor pixel pitch in micrometers (e.g. 3.45 for IMX250)")
    p.add_argument("--focal-mm", type=float, default=35.0, help="Lens focal length in mm")
    p.add_argument("--plot", action="store_true", help="Save exposure & frame-budget trade-off plot")
    p.add_argument("--out", type=Path, default=Path("results/camera_setup_tradeoff.png"))
    args = p.parse_args()

    cfg = CameraSetupConfig(
        fov_width_mm=args.fov_mm,
        fov_height_mm=args.fov_height_mm,
        sensor_width_px=args.sensor_px,
        sensor_height_px=args.sensor_height_px,
        model_input_px=args.model_px if args.model_px > 0 else None,
        smallest_defect_mm=args.defect_mm,
        min_pixels_per_defect=args.min_ppd,
        part_speed_m_s=args.speed_m_s,
        max_motion_blur_px=args.max_blur_px,
        frame_overlap=args.overlap,
        pixel_pitch_um=args.pitch_um if args.pitch_um > 0 else None,
        focal_length_mm=args.focal_mm if args.focal_mm > 0 else None,
    )
    print_report(cfg)
    if args.plot:
        save_plot(cfg, args.out)


if __name__ == "__main__":
    main()
