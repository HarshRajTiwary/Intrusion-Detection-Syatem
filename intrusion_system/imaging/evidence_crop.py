"""High-fidelity evidence cropping subsystem with padding margins and aspect ratio preservation."""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np


class EvidenceCropper:
    """Crops detected targets with contextual margins for evidence preservation."""

    def __init__(
        self,
        padding_ratio: float = 0.25,
        min_crop_size: int = 64,
        target_output_size: Optional[tuple[int, int]] = None,
        watermark_timestamp: bool = True,
    ) -> None:
        self.padding_ratio = padding_ratio
        self.min_crop_size = min_crop_size
        self.target_output_size = target_output_size
        self.watermark_timestamp = watermark_timestamp

    def crop_target(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
        confidence: Optional[float] = None,
        track_id: Optional[int] = None,
        timestamp_str: Optional[str] = None,
        threat_category: Optional[str] = None,
        class_name: Optional[str] = None,
    ) -> np.ndarray:
        """Crops the target bounding box with contextual padding and optional metadata annotations."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox

        bw = max(10.0, x2 - x1)
        bh = max(10.0, y2 - y1)

        # Add proportional context margin (35% margin for surrounding context)
        pad_x = max(bw * self.padding_ratio, 20.0)
        pad_y = max(bh * self.padding_ratio, 20.0)

        cx1 = int(max(0, x1 - pad_x))
        cy1 = int(max(0, y1 - pad_y))
        cx2 = int(min(w, x2 + pad_x))
        cy2 = int(min(h, y2 + pad_y))

        # Ensure minimum dimensions (at least 120x120 crop)
        min_dim = max(self.min_crop_size, 120)
        if cx2 - cx1 < min_dim:
            extra_w = (min_dim - (cx2 - cx1)) // 2
            cx1 = max(0, cx1 - extra_w)
            cx2 = min(w, cx1 + min_dim)
        if cy2 - cy1 < min_dim:
            extra_h = (min_dim - (cy2 - cy1)) // 2
            cy1 = max(0, cy1 - extra_h)
            cy2 = min(h, cy1 + min_dim)

        cropped = frame[cy1:cy2, cx1:cx2].copy()

        # High-res upscale if small so intruder is clearly visible and zoomed
        ch, cw = cropped.shape[:2]
        target_size = self.target_output_size or (max(cw, 480), max(ch, 480))
        if cw < target_size[0] or ch < target_size[1]:
            scale = max(target_size[0] / float(cw), target_size[1] / float(ch))
            new_w = int(cw * scale)
            new_h = int(ch * scale)
            cropped = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            # Subtle unsharp masking for crisp zoomed edges
            gaussian = cv2.GaussianBlur(cropped, (0, 0), 2.0)
            cropped = cv2.addWeighted(cropped, 1.35, gaussian, -0.35, 0)
        else:
            scale = 1.0

        # Draw relative target targeting box on the zoomed image
        rel_x1 = int((x1 - cx1) * scale)
        rel_y1 = int((y1 - cy1) * scale)
        rel_x2 = int((x2 - cx1) * scale)
        rel_y2 = int((y2 - cy1) * scale)

        cat = (threat_category or "THREAT").upper()
        cls = (class_name or "TARGET").upper()

        if "HUMAN" in cat:
            box_col = (0, 30, 255)      # Red
        elif "VEHICLE" in cat:
            box_col = (255, 220, 0)     # Cyan
        elif "FLYING" in cat:
            box_col = (255, 0, 220)     # Magenta
        else:
            box_col = (0, 230, 255)     # Amber

        # Corner reticles on the target inside the zoomed crop
        c_len = min(24, max(8, int(min(rel_x2 - rel_x1, rel_y2 - rel_y1) * 0.25)))
        cv2.line(cropped, (rel_x1, rel_y1), (rel_x1 + c_len, rel_y1), box_col, 2, cv2.LINE_AA)
        cv2.line(cropped, (rel_x1, rel_y1), (rel_x1, rel_y1 + c_len), box_col, 2, cv2.LINE_AA)
        cv2.line(cropped, (rel_x2, rel_y1), (rel_x2 - c_len, rel_y1), box_col, 2, cv2.LINE_AA)
        cv2.line(cropped, (rel_x2, rel_y1), (rel_x2, rel_y1 + c_len), box_col, 2, cv2.LINE_AA)
        cv2.line(cropped, (rel_x1, rel_y2), (rel_x1 + c_len, rel_y2), box_col, 2, cv2.LINE_AA)
        cv2.line(cropped, (rel_x1, rel_y2), (rel_x1, rel_y2 - c_len), box_col, 2, cv2.LINE_AA)
        cv2.line(cropped, (rel_x2, rel_y2), (rel_x2 - c_len, rel_y2), box_col, 2, cv2.LINE_AA)
        cv2.line(cropped, (rel_x2, rel_y2), (rel_x2, rel_y2 - c_len), box_col, 2, cv2.LINE_AA)

        # Tactical HUD Watermark Bar (Frosted glass header)
        if self.watermark_timestamp:
            h_crop, w_crop = cropped.shape[:2]
            header_h = 32
            header_overlay = cropped[:header_h, :].copy()
            cv2.rectangle(header_overlay, (0, 0), (w_crop, header_h), (12, 14, 18), -1)
            cv2.addWeighted(header_overlay, 0.75, cropped[:header_h, :], 0.25, 0, cropped[:header_h, :])
            cv2.line(cropped, (0, header_h), (w_crop, header_h), box_col, 1)

            # Left badge
            badge_text = f"● {cat}: {cls}"
            cv2.putText(cropped, badge_text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_col, 1, cv2.LINE_AA)

            # Right telemetry
            conf_str = f"CONF: {int(confidence * 100)}%" if confidence else ""
            trk_str = f"TRK #{track_id}" if track_id else ""
            right_text = f"{trk_str} | {conf_str}".strip(" |")
            if right_text:
                (rt_w, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                cv2.putText(cropped, right_text, (w_crop - rt_w - 10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1, cv2.LINE_AA)

            # Bottom timestamp bar
            bot_h = 22
            bot_overlay = cropped[h_crop - bot_h:, :].copy()
            cv2.rectangle(bot_overlay, (0, 0), (w_crop, bot_h), (12, 14, 18), -1)
            cv2.addWeighted(bot_overlay, 0.75, cropped[h_crop - bot_h:, :], 0.25, 0, cropped[h_crop - bot_h:, :])
            ts_text = f"DIGITAL CROP | {timestamp_str or ''}"
            cv2.putText(cropped, ts_text, (10, h_crop - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 160, 180), 1, cv2.LINE_AA)

        return cropped
