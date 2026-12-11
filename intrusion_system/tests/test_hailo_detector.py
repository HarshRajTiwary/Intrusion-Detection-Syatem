"""Tests for Hailo-10H NPU detector integration and metadata reporting."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from intrusion_system.detection.person_detector import create_person_detector
from intrusion_system.monitoring.system_info import parse_model_metadata
from intrusion_system.utils.validation import validate_config


def test_parse_model_metadata_hailo_hef():
    m = parse_model_metadata("models/yolov11m_h10.hef", "hailo")
    assert m["model_name"] == "YOLO11m"
    assert m["model_family"] == "YOLO11"
    assert "INT8" in m["precision"]
    assert "Hailo-10H" in m["backend_label"]


def test_config_accepts_hailo_backend(tmp_path):
    import yaml

    repo_root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((repo_root / "config" / "config_pi5.yaml").read_text(encoding="utf-8"))
    cfg["detection"]["detector_backend"] = "hailo"
    cfg["events"]["storage_root"] = str(tmp_path / "data")
    cfg["events"]["evidence_dir"] = str(tmp_path / "data/events")
    cfg["events"]["database_path"] = str(tmp_path / "data/db/events.db")
    cfg["events"]["detected_intruder_dir"] = str(tmp_path / "detected_intruder")
    validate_config(cfg)


def test_hailo_detector_nms_parsing_with_mock_runtime(tmp_path, monkeypatch):
    hef_file = tmp_path / "yolov11m_h10.hef"
    hef_file.write_bytes(b"HEF_DUMMY")

    captured_out_buf = {}

    class FakeParam:
        def __init__(self, shape):
            self.shape = shape
            self.name = "tensor"
            self.format = SimpleNamespace(type="UINT8", order="NHWC")

        def set_format_type(self, fmt):
            pass

        def set_buffer(self, buf):
            if buf.dtype == np.float32:
                captured_out_buf["buf"] = buf

    class FakeConfiguredModel:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def create_bindings(self):
            return SimpleNamespace(
                input=lambda: FakeParam([640, 640, 3]),
                output=lambda: FakeParam([40080]),
            )

        def run(self, bindings_list, timeout):
            buf = captured_out_buf["buf"]
            buf.fill(0.0)
            buf[0] = 1.0
            buf[1:6] = [0.25, 0.25, 0.75, 0.50, 0.92]

    fake_hp = SimpleNamespace(
        HEF=lambda p: SimpleNamespace(
            get_output_vstream_infos=lambda: [
                SimpleNamespace(nms_shape=SimpleNamespace(number_of_classes=80, max_bboxes_per_class=100))
            ]
        ),
        VDevice=lambda: SimpleNamespace(
            get_physical_devices_ids=lambda: ["0001:01:00.0"],
            create_infer_model=lambda p: SimpleNamespace(
                input=lambda: FakeParam([640, 640, 3]),
                output=lambda: FakeParam([40080]),
                configure=lambda: FakeConfiguredModel(),
            ),
            release=lambda: None,
        ),
        Device=lambda dev_id: SimpleNamespace(
            control=SimpleNamespace(identify=lambda: SimpleNamespace(device_architecture="HAILO10H"))
        ),
        FormatType=SimpleNamespace(UINT8="UINT8", FLOAT32="FLOAT32"),
    )
    monkeypatch.setitem(sys.modules, "hailo_platform", fake_hp)

    det = create_person_detector(
        {
            "detection": {
                "detector_backend": "auto",
                "model_path": str(hef_file),
                "confidence_threshold": 0.5,
                "target_classes": ["person"],
            }
        }
    )
    try:
        frame = np.zeros((640, 640, 3), dtype=np.uint8)
        res = det.detect(frame)
        assert res.backend_used == "hailo"
        assert len(res.detections) == 1
        d = res.detections[0]
        assert d.class_name == "person"
        assert d.confidence == pytest.approx(0.92, abs=1e-4)
        assert d.bbox == pytest.approx((160.0, 160.0, 320.0, 480.0), abs=1.0)
        info = det.get_info()
        assert info["backend"] == "hailo"
        assert "Hailo-10H" in info["backend_label"]
    finally:
        det.close()
