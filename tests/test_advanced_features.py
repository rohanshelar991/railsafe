import numpy as np
import cv2

from dashboard.incident_store import IncidentStore
from enhanced.pipeline import predict_corridor_entry
from enhanced.risk.engine import RiskEngine
from enhanced.demo_cue import locate_green_demo_target
from enhanced.video_enhancement import enhance_low_light


def test_incident_store_persists_filters_and_state(tmp_path):
    store_path = tmp_path / "incidents.sqlite3"
    store = IncidentStore(store_path)
    event = {
        "incident_id": "incident-1", "session_id": "session-1", "timestamp": "2026-11-29T12:00:00+05:30",
        "category": "person", "tracking_id": "12", "confidence": 0.92, "distance_m": 16.0,
        "ttc_s": 3.2, "risk": "HIGH", "braking_decision": "WARNING", "reason": "low margin",
    }
    store.add(event)
    store.add(event)  # duplicate incident IDs are idempotent
    assert store.count() == 1
    assert len(store.list(category="person", risk="HIGH", start="2026-11-01", end="2026-11-30")) == 1
    store.update("incident-1", acknowledged=True, resolved=True)
    store.add_detection({
        "session_id": "session-1", "timestamp": "2026-11-29T12:00:01+05:30", "frame": 1,
        "source": "0", "category": "person", "tracking_id": "12", "confidence": 0.92,
        "distance_m": 16.0, "ttc_s": 3.2, "risk": "HIGH", "track_status": "ON_TRACK",
        "trajectory": "APPROACHING", "bbox_json": '{"center_normalized": [0.5, 0.5]}',
    })
    store.add_performance({
        "session_id": "session-1", "timestamp": "2026-11-29T12:00:01+05:30", "source": "0",
        "frame": 1, "fps": 24.0, "latency_ms": 41.7, "inference_ms": 31.2, "cpu_percent": 20.0,
    })
    reopened = IncidentStore(store_path)
    record = reopened.list()[0]
    assert record["acknowledged"] == 1
    assert record["resolved"] == 1
    assert len(reopened.list_detections(category="person", start="2026-11-29", source="0")) == 1
    assert reopened.list_performance(end="2026-11-30")[0]["fps"] == 24.0


def test_store_recreates_schema_if_database_file_is_replaced(tmp_path):
    store = IncidentStore(tmp_path / "recreated.sqlite3")
    store.path.unlink()
    store.add_performance({
        "session_id": "session-2", "timestamp": "2026-11-29T13:00:00+05:30", "source": "video",
        "frame": 2, "fps": 20.0, "latency_ms": 50.0, "inference_ms": 42.0, "cpu_percent": 15.0,
    })
    assert len(store.list_performance()) == 1


def test_predict_corridor_entry_uses_mask_and_bounded_horizon():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[40:80, 45:75] = 255
    predicted, entry_time = predict_corridor_entry((20, 50), (20.0, 0.0), mask)
    assert predicted == (40, 50)
    assert entry_time == 1.25

    _, no_entry = predict_corridor_entry((5, 5), (-10.0, 0.0), mask)
    assert no_entry is None


def test_low_light_enhancement_returns_same_shape_and_measured_latency():
    frame = np.full((24, 32, 3), 8, dtype=np.uint8)
    enhanced, elapsed_ms = enhance_low_light(frame, brightness=35, contrast=1.4)
    assert enhanced.shape == frame.shape
    assert enhanced.dtype == np.uint8
    assert elapsed_ms >= 0
    assert np.any(enhanced != frame)


def test_ttc_uses_relative_closing_rate_when_available_and_speed_fallback_otherwise():
    assert RiskEngine.ttc(30.0, 36.0, 5.0) == 6.0
    assert RiskEngine.ttc(30.0, 36.0, -0.2) is None
    assert RiskEngine.ttc(30.0, 36.0) == 3.0


def test_demo_green_cue_detects_only_a_sufficient_right_side_target():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame, (220, 95), (252, 135), (0, 255, 0), -1)
    bbox = locate_green_demo_target(frame)
    assert bbox is not None
    assert bbox[0] >= 220
    assert bbox[2] >= 30 and bbox[3] >= 35

    left_only = np.zeros_like(frame)
    cv2.rectangle(left_only, (40, 95), (75, 135), (0, 255, 0), -1)
    assert locate_green_demo_target(left_only) is None
