"""World-Class Tactical HUD (Heads-Up Display) for live surveillance, threat visualization, and capture notifications."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Optional

import cv2
import numpy as np

from intrusion_system.detection.person_detector import Detection
from intrusion_system.detection.tracker import TrackedTarget
from intrusion_system.detection.zone_manager import ZoneDefinition


class HudRenderer:
    """Renders a polished, cyber-tactical heads-up display overlay on live video frames."""

    def __init__(self, node_id: str = "SEC-NODE-01") -> None:
        self.node_id = node_id
        self._last_snapshot_notice: Optional[str] = None
        self._snapshot_notice_time: float = 0.0
        self._last_gimbal_notice: Optional[str] = None
        self._gimbal_notice_time: float = 0.0
        self.show_zones = True
        self.show_motion = False
        self.show_hud = True

    def notify_snapshot(self, message: str) -> None:
        """Triggers an on-screen capture badge notification."""
        self._last_snapshot_notice = message
        self._snapshot_notice_time = time.time()

    def notify_gimbal(self, message: str) -> None:
        """Triggers an on-screen gimbal telemetry notification."""
        self._last_gimbal_notice = message
        self._gimbal_notice_time = time.time()

    def render(
        self,
        frame: np.ndarray,
        tracks: list[TrackedTarget],
        detections: list[Detection],
        zones: list[ZoneDefinition],
        motion_score: float = 0.0,
        fps: float = 30.0,
        latency_ms: float = 20.0,
        is_threat_alert: bool = False,
        threat_summary: Optional[dict[str, int]] = None,
        zoom_level: float = 1.0,
    ) -> np.ndarray:
        """Draws tactical HUD, bounding boxes, trajectories, zones, and telemetry."""
        if not self.show_hud:
            return frame

        vis = frame if getattr(frame.flags, "writeable", True) else frame.copy()
        h, w = vis.shape[:2]

        # 1. Draw Zones (Optimized bounding-box ROI blending to avoid full 1080p frame duplication)
        if self.show_zones:
            for z in zones:
                pts = np.array([[int(px * w), int(py * h)] for (px, py) in z.polygon], dtype=np.int32)
                if len(pts) < 3:
                    continue
                bx, by, bw_z, bh_z = cv2.boundingRect(pts)
                x1, y1 = max(0, bx), max(0, by)
                x2, y2 = min(w, bx + bw_z), min(h, by + bh_z)
                if x2 > x1 and y2 > y1:
                    sub = vis[y1:y2, x1:x2]
                    sub_pts = pts - np.array([x1, y1])
                    if z.is_exclusion_mask:
                        zone_color = (40, 40, 45)
                        alpha = 0.25
                        line_color = (120, 120, 130)
                        line_thick = 1
                    else:
                        zone_color = (0, 0, 180) if is_threat_alert else (0, 160, 255)
                        alpha = 0.12
                        line_color = zone_color
                        line_thick = 2
                    overlay = sub.copy()
                    cv2.fillPoly(overlay, [sub_pts], zone_color)
                    cv2.addWeighted(overlay, alpha, sub, 1.0 - alpha, 0, sub)
                    cv2.polylines(vis, [pts], True, line_color, line_thick, cv2.LINE_AA)
                    cv2.putText(
                        vis,
                        f"ZONE: {z.name.upper()}",
                        (pts[0][0] + 5, pts[0][1] + 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        zone_color,
                        1,
                        cv2.LINE_AA,
                    )

        # 2. Draw Tracking Breadcrumbs / Trajectories
        for trk in tracks:
            if len(trk.history) > 1:
                pts_history = np.array(trk.history, dtype=np.int32)
                for i in range(1, len(pts_history)):
                    alpha = float(i) / len(pts_history)
                    thickness = max(1, int(alpha * 3))
                    color = (int(0 * alpha), int(255 * alpha), int(255 * alpha))
                    cv2.line(vis, tuple(pts_history[i - 1]), tuple(pts_history[i]), color, thickness, cv2.LINE_AA)

        # 3. Draw Detections with Tactical Corner Brackets & Category Badges
        for d in detections:
            x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
            bw = x2 - x1
            bh = y2 - y1
            corner_len = min(20, max(8, int(min(bw, bh) * 0.2)))
            col = getattr(d, "color", (0, 30, 255))

            # Translucent box fill
            sub = vis[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
            if sub.size > 0:
                color_rect = np.full(sub.shape, col, dtype=np.uint8)
                cv2.addWeighted(color_rect, 0.15, sub, 0.85, 0, sub)
                vis[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = sub

            # Tactical corner brackets
            # Top-Left
            cv2.line(vis, (x1, y1), (x1 + corner_len, y1), col, 2, cv2.LINE_AA)
            cv2.line(vis, (x1, y1), (x1, y1 + corner_len), col, 2, cv2.LINE_AA)
            # Top-Right
            cv2.line(vis, (x2, y1), (x2 - corner_len, y1), col, 2, cv2.LINE_AA)
            cv2.line(vis, (x2, y1), (x2, y1 + corner_len), col, 2, cv2.LINE_AA)
            # Bottom-Left
            cv2.line(vis, (x1, y2), (x1 + corner_len, y2), col, 2, cv2.LINE_AA)
            cv2.line(vis, (x1, y2), (x1, y2 - corner_len), col, 2, cv2.LINE_AA)
            # Bottom-Right
            cv2.line(vis, (x2, y2), (x2 - corner_len, y2), col, 2, cv2.LINE_AA)
            cv2.line(vis, (x2, y2), (x2, y2 - corner_len), col, 2, cv2.LINE_AA)

            # Badge pill
            threat_cat = getattr(d, "threat_category", "threat").upper()
            label = f"{threat_cat}: {d.class_name.upper()} {int(d.confidence * 100)}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.42
            (tw, th_box), baseline = cv2.getTextSize(label, font, font_scale, 1)

            badge_y1 = max(0, y1 - th_box - 10)
            badge_y2 = y1
            cv2.rectangle(vis, (x1, badge_y1), (x1 + tw + 12, badge_y2), col, -1)
            cv2.putText(vis, label, (x1 + 6, badge_y2 - 4), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # Tiny video frames retain boxes without overlays that cannot fit safely.
        if w < 320 or h < 180:
            return vis

        # 3b. Live Dynamic Picture-in-Picture (PiP) Digital Target Insets
        # Dynamically matches the exact number of active moving intruder targets
        moving_targets = []
        if tracks:
            for t in tracks:
                if t.time_since_update == 0 and not getattr(t, "is_stationary", False):
                    # Target is actively tracked and confirmed or moving
                    if t.state.value == "confirmed" or getattr(t, "is_moving", False):
                        moving_targets.append(t)
        if not moving_targets and detections:
            # Fallback to high-confidence detections
            moving_targets = [d for d in detections if getattr(d, "confidence", 0.0) >= 0.25][:2]

        num_targets = min(len(moving_targets), 4)

        if num_targets > 0:
            if num_targets == 1:
                pip_w, pip_h = 300, 180
                gap = 16
            elif num_targets == 2:
                pip_w, pip_h = 270, 160
                gap = 14
            else:
                pip_w, pip_h = 240, 140
                gap = 10

            top_y_start = 46

            for i, target in enumerate(moving_targets[:num_targets]):
                bx1, by1, bx2, by2 = [int(v) for v in target.bbox]
                tbw = max(10, bx2 - bx1)
                tbh = max(10, by2 - by1)
                pad_w = int(tbw * 0.40)
                pad_h = int(tbh * 0.40)
                cx1 = max(0, bx1 - pad_w)
                cy1 = max(0, by1 - pad_h)
                cx2 = min(w, bx2 + pad_w)
                cy2 = min(h, by2 + pad_h)

                crop_patch = frame[cy1:cy2, cx1:cx2]
                if crop_patch.size == 0:
                    continue

                pip_resized = cv2.resize(crop_patch, (pip_w, pip_h), interpolation=cv2.INTER_LINEAR)

                # Target color identification
                p_cat = getattr(target, "threat_category", "threat").upper()
                p_cls = getattr(target, "class_name", "target").upper()
                p_id = getattr(target, "track_id", "")
                p_conf = getattr(target, "confidence", 1.0)

                if "HUMAN" in p_cat:
                    t_col = (0, 30, 255)       # Red
                elif "VEHICLE" in p_cat:
                    t_col = (255, 220, 0)      # Cyan
                elif "FLYING" in p_cat:
                    t_col = (255, 0, 220)      # Magenta
                else:
                    t_col = (0, 230, 255)      # Amber

                # Center crosshairs
                ccx, ccy = pip_w // 2, pip_h // 2
                cv2.line(pip_resized, (ccx - 12, ccy), (ccx + 12, ccy), (0, 255, 255), 1, cv2.LINE_AA)
                cv2.line(pip_resized, (ccx, ccy - 12), (ccx, ccy + 12), (0, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(pip_resized, (ccx, ccy), 16, (0, 255, 255), 1, cv2.LINE_AA)

                # PiP Header Banner
                header_h = 22 if num_targets >= 3 else 24
                cv2.rectangle(pip_resized, (0, 0), (pip_w, header_h), (14, 16, 20), -1)
                cv2.line(pip_resized, (0, header_h), (pip_w, header_h), t_col, 1)
                header_text = f"TARGET {i+1}/{num_targets} | DIGITAL CROP"
                cv2.putText(pip_resized, header_text, (8, header_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.36, t_col, 1, cv2.LINE_AA)

                # PiP Footer Banner
                footer_h = 20 if num_targets >= 3 else 22
                cv2.rectangle(pip_resized, (0, pip_h - footer_h), (pip_w, pip_h), (14, 16, 20), -1)
                footer_str = f"LOCKED: {p_cat}:{p_cls} {f'#{p_id}' if p_id else ''} ({int(p_conf*100)}%)"
                cv2.putText(pip_resized, footer_str, (8, pip_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)

                # Render onto vis along right margin
                px1 = w - pip_w - 18
                py1 = top_y_start + i * (pip_h + gap)
                px2 = px1 + pip_w
                py2 = py1 + pip_h

                if px1 >= 0 and py2 <= h - 40:
                    vis[py1:py2, px1:px2] = pip_resized
                    cv2.rectangle(vis, (px1, py1), (px2, py2), t_col, 1, cv2.LINE_AA)
                    # Outer glow border corners
                    c_size = 10
                    cv2.line(vis, (px1, py1), (px1 + c_size, py1), (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(vis, (px1, py1), (px1, py1 + c_size), (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(vis, (px2, py1), (px2 - c_size, py1), (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(vis, (px2, py1), (px2, py1 + c_size), (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(vis, (px1, py2), (px1 + c_size, py2), (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(vis, (px1, py2), (px1, py2 - c_size), (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(vis, (px2, py2), (px2 - c_size, py2), (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(vis, (px2, py2), (px2 - c_size, py2), (0, 255, 255), 2, cv2.LINE_AA)

        # 4. Top Telemetry Status Bar (Dark frosted glass)
        bar_h = 36
        overlay_bar = vis[:bar_h, :].copy()
        cv2.rectangle(overlay_bar, (0, 0), (w, bar_h), (18, 20, 24), -1)
        cv2.addWeighted(overlay_bar, 0.78, vis[:bar_h, :], 0.22, 0, vis[:bar_h, :])
        cv2.line(vis, (0, bar_h), (w, bar_h), (50, 55, 65), 1)

        # Status Badge Pill
        if is_threat_alert:
            badge_text = "● THREAT DETECTED"
            badge_bg = (0, 0, 220)  # Bright Red
        elif motion_score > 0.05:
            badge_text = "● MOTION DETECTED"
            badge_bg = (0, 140, 255)  # Amber
        else:
            badge_text = "● ARMED [ACTIVE]"
            badge_bg = (20, 160, 40)  # Emerald Green

        cv2.rectangle(vis, (8, 6), (160, 30), badge_bg, -1)
        cv2.putText(vis, badge_text, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # FPS & Latency
        telemetry_str = f"FPS: {fps:.1f} | LATENCY: {latency_ms:.0f}ms | TARGETS: {len(detections)}"
        if zoom_level > 1.01:
            telemetry_str += f" | ZOOM: {zoom_level:.1f}x"
        cv2.putText(vis, telemetry_str, (175, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 220, 230), 1, cv2.LINE_AA)

        # Date & Time (Top Right)
        time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        (tw_time, _), _ = cv2.getTextSize(time_str, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(vis, time_str, (w - tw_time - 12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 190), 1, cv2.LINE_AA)

        # 5. Snapshot Capture Notification (Golden badge overlay)
        if self._last_snapshot_notice and (time.time() - self._snapshot_notice_time < 2.5):
            notice = f"CAPTURE SAVED: {self._last_snapshot_notice}"
            (tw_not, th_not), _ = cv2.getTextSize(notice, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            nx1 = max(0, w // 2 - tw_not // 2 - 16)
            ny1 = 50
            nx2 = min(w, nx1 + tw_not + 32)
            ny2 = min(h, ny1 + th_not + 16)

            overlay_not = vis[ny1:ny2, nx1:nx2].copy()
            cv2.rectangle(overlay_not, (0, 0), (nx2 - nx1, ny2 - ny1), (0, 130, 230), -1)
            cv2.addWeighted(overlay_not, 0.85, vis[ny1:ny2, nx1:nx2], 0.15, 0, vis[ny1:ny2, nx1:nx2])
            cv2.rectangle(vis, (nx1, ny1), (nx2, ny2), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(vis, notice, (nx1 + 16, ny1 + th_not + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # 5b. Gimbal & Optics Notification (Tactical Cyan badge overlay)
        if self._last_gimbal_notice and (time.time() - self._gimbal_notice_time < 1.8):
            if any(self._last_gimbal_notice.startswith(p) for p in ("ZOOM", "FOCUS", "GIMBAL", "CAMERA")):
                g_notice = self._last_gimbal_notice
            else:
                g_notice = f"GIMBAL: {self._last_gimbal_notice}"
            (tw_g, th_g), _ = cv2.getTextSize(g_notice, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            gx1 = max(0, w // 2 - tw_g // 2 - 14)
            gy1 = 82 if (self._last_snapshot_notice and (time.time() - self._snapshot_notice_time < 2.5)) else 50
            gx2 = min(w, gx1 + tw_g + 28)
            gy2 = min(h, gy1 + th_g + 14)

            overlay_g = vis[gy1:gy2, gx1:gx2].copy()
            cv2.rectangle(overlay_g, (0, 0), (gx2 - gx1, gy2 - gy1), (180, 110, 0), -1)  # Deep cyan/blue
            cv2.addWeighted(overlay_g, 0.85, vis[gy1:gy2, gx1:gx2], 0.15, 0, vis[gy1:gy2, gx1:gx2])
            cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (240, 240, 100), 1, cv2.LINE_AA)
            cv2.putText(vis, g_notice, (gx1 + 14, gy1 + th_g + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        # 6. Bottom Controls Bar
        bot_h = 24
        overlay_bot = vis[h - bot_h :, :].copy()
        cv2.rectangle(overlay_bot, (0, 0), (w, bot_h), (12, 14, 18), -1)
        cv2.addWeighted(overlay_bot, 0.75, vis[h - bot_h :, :], 0.25, 0, vis[h - bot_h :, :])
        cv2.line(vis, (0, h - bot_h), (w, h - bot_h), (40, 45, 55), 1)

        help_str = "[Q] Quit | [Arrows] Gimbal | [+/-] Smooth Zoom | [0] 1x | [F] Autofocus | [[]/] Focus | [C] Center | [S] Snap"
        cv2.putText(vis, help_str, (12, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (140, 150, 165), 1, cv2.LINE_AA)

        save_notice = "OVERVIEW + DIGITAL CROP"
        (tw_sn, _), _ = cv2.getTextSize(save_notice, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.putText(vis, save_notice, (w - tw_sn - 12, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 200, 120), 1, cv2.LINE_AA)

        return vis
