import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from camera_setup import (
    CameraSetupConfig,
    compute_camera_setup,
    max_exposure_us,
    motion_blur_px,
    thin_lens_focal_length_mm,
    thin_lens_working_distance_mm,
)


class TestCameraSetup(unittest.TestCase):
    def test_spatial_sampling_and_model_downsampling(self):
        cfg = CameraSetupConfig(
            fov_width_mm=40.0,
            sensor_width_px=1024,
            model_input_px=256,
            smallest_defect_mm=0.5,
            part_speed_m_s=1.0,
            max_motion_blur_px=1.0,
        )
        r = compute_camera_setup(cfg)
        self.assertAlmostEqual(r.px_per_mm_sensor, 25.6)
        self.assertAlmostEqual(r.pixels_per_defect_sensor, 12.8)
        self.assertAlmostEqual(r.pixels_per_defect_model, 3.2)
        self.assertTrue(r.meets_sensor_sampling)
        self.assertTrue(r.meets_model_sampling)

        # A 0.2 mm defect gives 5.12 px on sensor (OK) but 1.28 px after 4x resize to 256 px (LOW)
        r_small = compute_camera_setup(CameraSetupConfig(**{**cfg.__dict__, "smallest_defect_mm": 0.2}))
        self.assertTrue(r_small.meets_sensor_sampling)
        self.assertFalse(r_small.meets_model_sampling)

    def test_exposure_and_motion_blur_roundtrip(self):
        # At 25 px/mm (40 um/px) and 2.0 m/s (2000 mm/s), 1 px blur = 0.04 mm -> 20 us exposure
        t_us = max_exposure_us(max_blur_px=1.0, part_speed_m_s=2.0, px_per_mm=25.0)
        self.assertAlmostEqual(t_us, 20.0)
        blur = motion_blur_px(exposure_us=t_us, part_speed_m_s=2.0, px_per_mm=25.0)
        self.assertAlmostEqual(blur, 1.0, places=12)

    def test_thin_lens_working_distance_and_focal_length_roundtrip(self):
        cfg = CameraSetupConfig(
            fov_width_mm=40.0,
            sensor_width_px=1024,
            smallest_defect_mm=0.5,
            part_speed_m_s=0.8,
            pixel_pitch_um=3.45,
            focal_length_mm=35.0,
        )
        r = compute_camera_setup(cfg)
        expected_mag = (1024 * 3.45e-3) / 40.0
        self.assertAlmostEqual(r.magnification, expected_mag)
        self.assertAlmostEqual(r.working_distance_mm, thin_lens_working_distance_mm(35.0, expected_mag))
        self.assertAlmostEqual(thin_lens_focal_length_mm(r.working_distance_mm, expected_mag), 35.0)

    def test_frame_rate_and_overlap_scaling(self):
        # FOV height = 50 mm, speed = 1.0 m/s (1000 mm/s):
        # 0% overlap -> 20 FPS (50 ms budget); 50% overlap -> 40 FPS (25 ms budget)
        r0 = compute_camera_setup(
            CameraSetupConfig(fov_width_mm=50.0, sensor_width_px=1000, smallest_defect_mm=0.5, part_speed_m_s=1.0, frame_overlap=0.0)
        )
        r50 = compute_camera_setup(
            CameraSetupConfig(fov_width_mm=50.0, sensor_width_px=1000, smallest_defect_mm=0.5, part_speed_m_s=1.0, frame_overlap=0.5)
        )
        self.assertAlmostEqual(r0.min_fps_continuous, 20.0)
        self.assertAlmostEqual(r0.frame_budget_ms, 50.0)
        self.assertAlmostEqual(r50.min_fps_continuous, 40.0)
        self.assertAlmostEqual(r50.frame_budget_ms, 25.0)

    def test_invalid_parameters_raise(self):
        base = dict(fov_width_mm=40.0, sensor_width_px=1024, smallest_defect_mm=0.5, part_speed_m_s=1.0)
        with self.assertRaises(ValueError):
            compute_camera_setup(CameraSetupConfig(**{**base, "part_speed_m_s": 0.0}))
        with self.assertRaises(ValueError):
            compute_camera_setup(CameraSetupConfig(**{**base, "frame_overlap": 1.0}))
        with self.assertRaises(ValueError):
            compute_camera_setup(CameraSetupConfig(**{**base, "max_motion_blur_px": -0.5}))


if __name__ == "__main__":
    unittest.main()
