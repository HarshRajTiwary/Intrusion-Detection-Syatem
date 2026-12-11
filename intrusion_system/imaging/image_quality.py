"""Image quality assessment: brightness, contrast, sharpness, and scene degradation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Optional

import cv2
import numpy as np


@dataclass
class ImageQualityMetrics:
    """Metrics assessing scene illumination and capture quality."""
    brightness: float                  # Mean luminance [0.0, 255.0]
    contrast: float                    # Standard deviation of luminance
    sharpness: float                   # Variance of Laplacian (blurriness check)
    is_underexposed: bool = False
    is_overexposed: bool = False
    is_blurred: bool = False
    is_degraded: bool = False
    quality_label: str = "GOOD"        # "GOOD", "LOW_LIGHT", "OVEREXPOSED", "BLURRY", "DEGRADED"


class ImageQualityAssessor:
    """Computes photometric and sharpness metrics to detect scene degradation."""

    def __init__(
        self,
        min_brightness: float = 30.0,
        max_brightness: float = 235.0,
        min_sharpness: float = 40.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_sharpness = min_sharpness
        self.logger = logger or logging.getLogger(__name__)

    def assess(self, frame: np.ndarray) -> ImageQualityMetrics:
        """Evaluates image frame and flags degraded visual conditions."""
        # Downsample first for fast real-time calculation and minimal memory
        h, w = frame.shape[:2]
        if w > 320:
            small = cv2.resize(frame, (320, int(320 * (h / w))), interpolation=cv2.INTER_NEAREST)
        else:
            small = frame

        if len(small.shape) == 3:
            small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            small_gray = small

        # 1. Brightness: mean pixel intensity
        brightness = float(np.mean(small_gray))

        # 2. Contrast: standard deviation of pixel intensities
        contrast = float(np.std(small_gray))

        # 3. Sharpness: variance of Laplacian
        laplacian = cv2.Laplacian(small_gray, cv2.CV_64F)
        sharpness = float(laplacian.var())

        is_underexposed = brightness < self.min_brightness
        is_overexposed = brightness > self.max_brightness
        is_blurred = sharpness < self.min_sharpness

        is_degraded = is_underexposed or is_overexposed or is_blurred

        if is_underexposed:
            label = "LOW_LIGHT"
        elif is_overexposed:
            label = "OVEREXPOSED"
        elif is_blurred:
            label = "BLURRY_OR_FOGGY"
        else:
            label = "GOOD"

        return ImageQualityMetrics(
            brightness=brightness,
            contrast=contrast,
            sharpness=sharpness,
            is_underexposed=is_underexposed,
            is_overexposed=is_overexposed,
            is_blurred=is_blurred,
            is_degraded=is_degraded,
            quality_label=label,
        )
