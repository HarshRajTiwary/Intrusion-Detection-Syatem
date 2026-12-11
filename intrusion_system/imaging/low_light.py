"""Adaptive low-light and nighttime image enhancement for detection inference."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from intrusion_system.imaging.image_quality import ImageQualityAssessor, ImageQualityMetrics


class LowLightEnhancer:
    """Provides conservative photometric enhancement for poor illumination scenes.
    
    IMPORTANT: Enhanced frames are fed ONLY to inference stages to boost detector recall.
    Original unadulterated frames are always preserved as evidence.
    """

    def __init__(
        self,
        enable_clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: tuple[int, int] = (8, 8),
        night_mode_threshold: float = 45.0,
        adaptive_denoising: bool = True,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.enable_clahe = enable_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.night_mode_threshold = night_mode_threshold
        self.adaptive_denoising = adaptive_denoising
        self.logger = logger or logging.getLogger(__name__)

        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid_size,
        )

    def is_night_mode(self, metrics: ImageQualityMetrics) -> bool:
        """Determines if the scene requires night-mode thresholds."""
        return metrics.brightness < self.night_mode_threshold

    def enhance_for_inference(
        self,
        frame: np.ndarray,
        metrics: Optional[ImageQualityMetrics] = None,
    ) -> np.ndarray:
        """Produces a contrast-enhanced and denoised copy for model inference."""
        # Check if illumination is already adequate
        if metrics and not metrics.is_underexposed and metrics.contrast > 25.0:
            return frame

        # Use YCrCb luminance channel (~2x faster on ARM than LAB split/merge)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y_chan = ycrcb[:, :, 0]

        if self.enable_clahe:
            y_chan = self._clahe.apply(y_chan)

        # Conservative denoising if high noise or extreme low light
        if self.adaptive_denoising and metrics and metrics.brightness < 30.0:
            y_chan = cv2.bilateralFilter(y_chan, d=5, sigmaColor=35, sigmaSpace=35)

        ycrcb[:, :, 0] = y_chan
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
