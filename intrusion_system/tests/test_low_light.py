"""Unit tests for image quality assessment and adaptive low-light enhancement."""

import numpy as np
import pytest

from intrusion_system.imaging.image_quality import ImageQualityAssessor
from intrusion_system.imaging.low_light import LowLightEnhancer


def test_image_quality_assessment():
    assessor = ImageQualityAssessor(min_brightness=30.0, max_brightness=230.0)

    # 1. Very dark frame
    dark_frame = np.full((100, 100, 3), 15, dtype=np.uint8)
    metrics_dark = assessor.assess(dark_frame)
    assert metrics_dark.is_underexposed is True
    assert metrics_dark.is_degraded is True
    assert metrics_dark.quality_label == "LOW_LIGHT"

    # 2. Overexposed frame
    bright_frame = np.full((100, 100, 3), 245, dtype=np.uint8)
    metrics_bright = assessor.assess(bright_frame)
    assert metrics_bright.is_overexposed is True
    assert metrics_bright.is_degraded is True
    assert metrics_bright.quality_label == "OVEREXPOSED"

    # 3. High quality textured frame
    normal_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    normal_frame[::2, :] = 120
    normal_frame[1::2, :] = 160
    metrics_normal = assessor.assess(normal_frame)
    assert metrics_normal.is_degraded is False
    assert metrics_normal.quality_label == "GOOD"


def test_low_light_enhancement():
    enhancer = LowLightEnhancer(enable_clahe=True)
    assessor = ImageQualityAssessor()

    # Dark low-contrast frame
    dark_frame = np.full((100, 100, 3), 25, dtype=np.uint8)
    # Add faint feature
    dark_frame[40:60, 40:60] = 35
    metrics = assessor.assess(dark_frame)

    enhanced = enhancer.enhance_for_inference(dark_frame, metrics)
    assert enhanced.shape == dark_frame.shape
    # Enhanced frame should have higher contrast than original
    assert np.std(enhanced) >= np.std(dark_frame)
