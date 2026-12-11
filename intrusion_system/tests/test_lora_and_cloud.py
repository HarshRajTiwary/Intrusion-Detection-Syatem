#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for LoRa Person Transmitter and Cloud Uploader modules."""
import json
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from lora_person_transmitter import LoRaPersonTransmitter, get_lora_transmitter
from intrusion_system.events.cloud_uploader import CloudUploader, get_cloud_uploader


class TestLoRaPersonTransmitter:
    """Tests for SX1278 bit-bang telemetry broadcaster."""

    def test_default_config(self):
        tx = LoRaPersonTransmitter(interval=2.5)
        assert tx.interval == 2.5
        assert tx.frequency_hz == 433000000
        assert tx.latest_count == 0
        assert tx.pin_sck == 23
        assert tx.pin_mosi == 37
        assert tx.pin_miso == 22
        assert tx.pin_cs == 24
        assert tx.pin_rst == 18

    def test_count_increment_and_clamping(self):
        tx = LoRaPersonTransmitter()
        assert tx.latest_count == 0

        # Increment
        c1 = tx.increment_count()
        assert c1 == 1
        assert tx.latest_count == 1

        c2 = tx.increment_count()
        assert c2 == 2

        # Manual update
        tx.update_count(42)
        assert tx.latest_count == 42

        # Test format helper
        tx.is_ready = True
        with patch.object(tx, "send_message", return_value=True) as mock_send:
            tx.send_count(5)
            mock_send.assert_called_with("05")

            tx.send_count(0)
            mock_send.assert_called_with("00")

            tx.send_count(99)
            mock_send.assert_called_with("99")

            # Out of bounds clamping
            tx.send_count(-10)
            mock_send.assert_called_with("00")

            tx.send_count(150)
            mock_send.assert_called_with("99")

    def test_thread_lifecycle(self):
        tx = LoRaPersonTransmitter(interval=0.05)
        # Without real hardware, init fails gracefully
        tx.start()
        assert tx._running is True
        assert tx._thread is not None and tx._thread.is_alive()

        # Update count while running
        tx.increment_count()
        time.sleep(0.1)
        assert tx.latest_count == 1

        tx.cleanup()
        assert tx._running is False
        assert not tx._thread.is_alive()

    def test_singleton_getter(self):
        import lora_person_transmitter as lpt
        lpt._lora_transmitter = None
        inst1 = get_lora_transmitter(interval=3.0)
        inst2 = get_lora_transmitter(interval=3.0)
        assert inst1 is inst2

    def test_singleton_pin_overrides_and_live_person_count(self, tmp_path, monkeypatch):
        import yaml
        import lora_person_transmitter as lpt
        from intrusion_system.detection.person_detector import Detection
        from intrusion_system.main import IntrusionDetectionApp

        lpt._lora_transmitter = None
        monkeypatch.setattr(lpt, "_JETSON_GPIO", None)
        monkeypatch.setattr(lpt, "_RPI_GPIO", None)
        monkeypatch.setattr(lpt, "GPIO", None)
        monkeypatch.setattr(lpt, "_LGPIO", None)
        monkeypatch.setattr(lpt, "_GPIO_AVAILABLE", False)

        cfg = {
            "system": {"display": False, "device_id": "test_lora", "log_file": str(tmp_path / "sys.log")},
            "camera": {"type": "synthetic", "width": 320, "height": 240, "fps": 25, "queue_size": 2},
            "imaging": {"adaptive_denoising": False},
            "motion": {"method": "mog2", "detect_shadows": False, "camera_motion_compensation": False, "min_contour_area": 50},
            "detection": {"detector_backend": "mock", "model_path": "mock", "enable_motion_gating": False},
            "tracking": {"track_buffer": 15, "match_thresh": 0.3},
            "temporal_confirmation": {"min_consecutive_detections": 2, "min_duration_seconds": 0.05, "require_motion_overlap": False},
            "zones": {"enabled": True, "mode": "general", "list": []},
            "camera_control": {"enabled": False},
            "events": {
                "storage_root": str(tmp_path),
                "database_path": str(tmp_path / "events.db"),
                "evidence_dir": str(tmp_path / "events"),
                "detected_intruder_dir": str(tmp_path / "gallery"),
                "record_video_clips": False,
                "cloud_sync_enabled": False,
            },
            "lora": {
                "enabled": True,
                "interval_seconds": 2.0,
                "frequency_hz": 433000000,
                "pin_sck": 23,
                "pin_mosi": 19,
                "pin_miso": 21,
                "pin_cs": 24,
                "pin_rst": 22,
            },
            "monitoring": {"metrics_export_path": str(tmp_path / "metrics.json")},
        }
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        app = IntrusionDetectionApp(config_path=cfg_path)
        try:
            assert app.lora_transmitter is not None
            assert app.lora_transmitter.pin_sck == 23
            assert app.lora_transmitter.pin_mosi == 19
            assert app.lora_transmitter.pin_miso == 21
            assert app.lora_transmitter.pin_cs == 24
            assert app.lora_transmitter.pin_rst == 22
            assert app.lora_transmitter.interval == 2.0

            dets = [
                Detection(bbox=(10, 10, 50, 90), confidence=0.9, class_name="person", class_id=0),
                Detection(bbox=(60, 10, 100, 90), confidence=0.85, class_name="person", class_id=0),
                Detection(bbox=(120, 20, 160, 80), confidence=0.72, class_name="moving_object", class_id=-1, threat_category="motion"),
            ]
            assert app._update_lora_person_count(dets, True) == 2
            assert app.lora_transmitter.latest_count == 2
            # Single missed frame holds 2; second empty frame drops to 0
            assert app._update_lora_person_count([], True) == 2
            assert app._update_lora_person_count([], True) == 0
            assert app.lora_transmitter.latest_count == 0
            # Reset clears count on frame dropout
            app._update_lora_person_count(dets[:1], True)
            assert app.lora_transmitter.latest_count == 1
            app._reset_lora_person_count()
            assert app.lora_transmitter.latest_count == 0

            # Verify live _run_loop updates count to 1 (not cumulative events) and drops back to 0
            import threading, time
            app.person_detector.set_next_detections([dets[0]])
            t = threading.Thread(target=app.start, daemon=True)
            t.start()
            time.sleep(0.45)
            assert app.lora_transmitter.latest_count == 1
            app.person_detector.set_next_detections([])
            time.sleep(0.3)
            assert app.lora_transmitter.latest_count == 0
            app.stop()
            t.join(timeout=2.0)
        finally:
            app.stop()
            lpt._lora_transmitter = None


class TestCloudUploader:
    """Tests for asynchronous Google Drive uploader and local cleanup."""

    def test_queue_and_cleanup_verified(self, tmp_path):
        test_file = tmp_path / "intruder_snapshot.jpg"
        test_file.write_bytes(b"\xFF\xD8\xFF\xE0TESTDATA")

        uploader = CloudUploader(
            remote_base="gdrive:test_bucket",
            verify_uploads=True,
            delete_after_upload=True,
            tpslimit=2,
        )

        # Mock rclone subprocess calls
        def mock_subprocess_run(cmd, *args, **kwargs):
            mock_res = MagicMock()
            mock_res.returncode = 0
            if "copyto" in cmd:
                pass
            elif "lsjson" in cmd:
                mock_res.stdout = json.dumps([{"Path": test_file.name, "Size": 12}]).encode("utf-8")
            return mock_res

        with patch.object(uploader, "_rclone_available", return_value=True), patch("subprocess.run", side_effect=mock_subprocess_run):
            uploader.start()
            enqueued = uploader.enqueue_file(test_file, f"2026-11-23/{test_file.name}")
            assert enqueued is True

            # Wait for worker to process queue
            empty = uploader.wait_until_empty(timeout=3.0)
            uploader.stop(wait_seconds=1.0)

            assert empty is True
            # File must be deleted after verified upload
            assert not test_file.exists()

    def test_failed_upload_preserves_local_file(self, tmp_path):
        test_file = tmp_path / "important_evidence.jpg"
        test_file.write_bytes(b"CRITICAL_DATA")

        uploader = CloudUploader(
            remote_base="gdrive:test_bucket",
            verify_uploads=True,
            delete_after_upload=True,
        )

        # Mock failing rclone command
        def mock_subprocess_failed(cmd, *args, **kwargs):
            mock_res = MagicMock()
            mock_res.returncode = 1
            mock_res.stdout = b""
            return mock_res

        with patch.object(uploader, "_rclone_available", return_value=True), patch("subprocess.run", side_effect=mock_subprocess_failed):
            uploader.start()
            uploader.enqueue_file(test_file)
            uploader.wait_until_empty(timeout=2.0)
            uploader.stop(wait_seconds=1.0)

            # Local file must NOT be deleted if upload failed!
            assert test_file.exists()
