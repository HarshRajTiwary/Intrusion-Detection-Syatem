"""End-to-end integration tests for the intrusion detection pipeline."""

from pathlib import Path
import tempfile
import threading
import time

import pytest
import yaml

from intrusion_system.main import IntrusionDetectionApp


def test_pipeline_end_to_end_synthetic_loop():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "events.db"
        ev_dir = tmp / "events"
        log_file = tmp / "system.log"

        test_config = {
            "system": {
                "display": False,
                "device_id": "integration_node",
                "log_level": "INFO",
                "log_file": str(log_file),
                "max_log_bytes": 1048576,
                "log_backup_count": 2,
            },
            "camera": {
                "type": "synthetic",
                "width": 320,
                "height": 240,
                "fps": 30,
                "queue_size": 2,
                "frozen_frame_timeout_sec": 2.0,
                "reconnect_initial_delay_sec": 0.1,
                "reconnect_max_delay_sec": 1.0,
            },
            "imaging": {
                "min_brightness": 30.0,
                "max_brightness": 235.0,
                "min_laplacian_sharpness": 20.0,
                "enable_clahe": True,
                "clahe_clip_limit": 2.0,
                "night_mode_threshold_brightness": 45.0,
                "adaptive_denoising": False,
            },
            "motion": {
                "method": "mog2",
                "history": 50,
                "var_threshold": 16.0,
                "detect_shadows": False,
                "min_contour_area": 50,
                "max_contour_area_ratio": 0.85,
                "vegetation_noise_filter": False,
                "camera_motion_compensation": False,
            },
            "detection": {
                "detector_backend": "mock",
                "model_path": "mock",
                "confidence_threshold": 0.5,
                "nms_iou_threshold": 0.45,
                "imgsz": 320,
                "enable_motion_gating": False,
            },
            "tracking": {
                "track_buffer": 15,
                "match_thresh": 0.3,
            },
            "temporal_confirmation": {
                "min_consecutive_detections": 2,
                "min_duration_seconds": 0.05,
                "max_coast_seconds": 0.5,
                "require_motion_overlap": False,
            },
            "zones": {
                "enabled": True,
                "mode": "general",
                "list": [],
            },
            "camera_control": {
                "enabled": False,
                "overview_yaw_deg": 0.0,
                "overview_pitch_deg": -15.0,
                "settle_time_seconds": 0.1,
                "rate_limit_interval_sec": 0.1,
            },
            "events": {
                "detected_intruder_dir": str(tmp / "gallery"),
                "storage_root": str(tmp),
                "database_path": str(db_path),
                "evidence_dir": str(ev_dir),
                "record_video_clips": False,
                "pre_event_seconds": 1.0,
                "post_event_seconds": 0.0,
                "cooldown_seconds": 0.2,
                "max_storage_usage_percent": 90.0,
                "min_free_space_mb": 100.0,
                "retention_days": 1,
            },
            "monitoring": {
                "watchdog_timeout_seconds": 3.0,
                "health_check_interval_seconds": 1.0,
                "metrics_export_path": str(tmp / "metrics.json"),
            },
        }

        cfg_path = tmp / "test_config.yaml"
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.dump(test_config, f)

        app = IntrusionDetectionApp(config_path=cfg_path)

        # Inject mock detections into MockPersonDetector
        from intrusion_system.detection.person_detector import Detection
        mock_det = [
            Detection(bbox=(50.0, 50.0, 100.0, 150.0), confidence=0.92, class_name="person", class_id=0)
        ]
        app.person_detector.set_next_detections(mock_det)

        # Run pipeline in background thread for 1.5 seconds
        t = threading.Thread(target=app.start, daemon=True)
        t.start()
        time.sleep(1.2)
        app.stop()
        t.join(timeout=2.0)

        # Verify database has recorded events
        count = app.database.count_events()
        assert count >= 1

        recent = app.database.query_recent_events(limit=5)
        assert len(recent) >= 1
        assert recent[0]["detection_class"] == "person"
        assert recent[0]["confidence"] == pytest.approx(0.92)

        # Verify metrics were exported
        metrics_file = tmp / "metrics.json"
        assert metrics_file.exists()
