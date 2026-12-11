"""Pipeline metrics and throughput tracking for latency, FPS, and resource monitoring."""

from __future__ import annotations

import collections
from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Any, Optional
from intrusion_system.events.storage import atomic_json


@dataclass
class PerformanceSnapshot:
    """Current runtime performance metrics."""
    timestamp: float
    fps_acquisition: float
    fps_processing: float
    avg_inference_ms: float
    avg_pipeline_ms: float
    total_frames_processed: int
    dropped_frames: int
    total_intrusion_events: int
    reconnect_count: int
    inference_calls: int
    inference_skipped_frames: int


class MetricsTracker:
    """Measures rolling FPS, pipeline latency, and resource utilization."""

    def __init__(self, window_size: int = 50, logger: Optional[logging.Logger] = None) -> None:
        self.window_size = window_size
        self.logger = logger or logging.getLogger(__name__)

        self._frame_times: collections.deque[float] = collections.deque(maxlen=window_size)
        self._inference_latencies: collections.deque[float] = collections.deque(maxlen=window_size)
        self._pipeline_latencies: collections.deque[float] = collections.deque(maxlen=window_size)
        self._processed_times: collections.deque[float] = collections.deque(maxlen=window_size)
        self._inference_calls = 0
        self._inference_skipped_frames = 0

        self._total_frames = 0
        self._dropped_frames = 0
        self._event_count = 0
        self._reconnect_count = 0
        self._source_dropped_frames = 0
        self._start_time = time.time()

    def record_frame_acquired(self) -> None:
        self._frame_times.append(time.monotonic())

    def record_frame_processed(self, inference_ms: float, total_pipeline_ms: float, inference_ran: bool = True) -> None:
        self._total_frames += 1
        self._processed_times.append(time.monotonic())
        if inference_ran:
            self._inference_latencies.append(inference_ms)
            self._inference_calls += 1
        else:
            self._inference_skipped_frames += 1
        self._pipeline_latencies.append(total_pipeline_ms)

    def record_dropped_frame(self) -> None:
        self._dropped_frames += 1

    def record_event_triggered(self) -> None:
        self._event_count += 1

    def record_reconnect(self) -> None:
        self._reconnect_count += 1

    def update_source_stats(self, stats: dict) -> None:
        self._source_dropped_frames = int(stats.get("dropped_frames", 0))
        self._reconnect_count = int(stats.get("reconnect_count", 0))

    def compute_snapshot(self) -> PerformanceSnapshot:
        now = time.time()
        # FPS over window
        fps_acq = 0.0
        if len(self._frame_times) > 1:
            duration = self._frame_times[-1] - self._frame_times[0]
            if duration > 0:
                fps_acq = (len(self._frame_times) - 1) / duration

        avg_inf = float(sum(self._inference_latencies) / max(1, len(self._inference_latencies)))
        avg_pipe = float(sum(self._pipeline_latencies) / max(1, len(self._pipeline_latencies)))
        fps_proc = 0.0
        if len(self._processed_times) > 1:
            span = self._processed_times[-1] - self._processed_times[0]
            if span > 0:
                fps_proc = (len(self._processed_times) - 1) / span

        return PerformanceSnapshot(
            timestamp=now,
            fps_acquisition=round(fps_acq, 2),
            fps_processing=round(fps_proc, 2),
            avg_inference_ms=round(avg_inf, 2),
            avg_pipeline_ms=round(avg_pipe, 2),
            total_frames_processed=self._total_frames,
            dropped_frames=self._dropped_frames + self._source_dropped_frames,
            total_intrusion_events=self._event_count,
            reconnect_count=self._reconnect_count,
            inference_calls=self._inference_calls,
            inference_skipped_frames=self._inference_skipped_frames,
        )

    def get_current_fps(self) -> float:
        """Returns the current processing FPS or acquisition FPS."""
        snap = self.compute_snapshot()
        return snap.fps_processing if snap.fps_processing > 0 else snap.fps_acquisition

    def export_json(self, file_path: str | Path) -> None:
        snap = self.compute_snapshot()
        p = Path(file_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(p, asdict(snap))
