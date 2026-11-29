from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from enhanced.config import load_config
from enhanced.logging import SafetyCSVLogger
from enhanced.pipeline import RailSafetyPipeline
from enhanced.types import RiskLevel, SafetyAssessment
from simulation.train import TrainPhysics


st.set_page_config(page_title="RailSafe", page_icon="RS", layout="wide")


def discover_videos(config: dict) -> list[Path]:
    video_dir = ROOT / config["project"]["source_video_dir"]
    return sorted(path for path in video_dir.glob("*.*") if path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"})


def start_evidence_session() -> None:
    session_id = uuid.uuid4().hex[:12]
    st.session_state.session_id = session_id
    st.session_state.logger = SafetyCSVLogger(ROOT / "outputs/logs" / f"session_{session_id}.csv")


def initialize() -> None:
    if "pipeline" not in st.session_state:
        config = load_config(ROOT / "configs/default.yaml")
        st.session_state.config = config
        st.session_state.pipeline = RailSafetyPipeline(config)
        st.session_state.model_loaded = False
        st.session_state.capture = None
        st.session_state.source = None
        st.session_state.source_fps = 30.0
        st.session_state.frame_id = 0
        start_evidence_session()
        st.session_state.history = []


def open_capture(source: str | int) -> None:
    current = st.session_state.capture
    if current is not None:
        current.release()
    capture = cv2.VideoCapture(source)
    st.session_state.capture = capture if capture.isOpened() else None
    st.session_state.source = source
    reported_fps = capture.get(cv2.CAP_PROP_FPS) if capture.isOpened() else 0
    st.session_state.source_fps = reported_fps if reported_fps and 1 <= reported_fps <= 240 else 30.0
    st.session_state.frame_id = 0
    st.session_state.autoplay = False
    pipeline.reset()
    st.session_state.crash_clip_demo = isinstance(source, str) and Path(source).name.lower() == "complex_crash.mp4"
    st.session_state.demo_brake_triggered = False
    st.session_state.playback_stopped_by_braking = False
    st.session_state.tree_reflection = None
    st.session_state.tree_metrics = None
    if st.session_state.capture is not None:
        # Playback drives the virtual train from rest using configured acceleration.
        st.session_state.autoplay = True
    st.session_state.history = []
    st.session_state.result = None
    start_evidence_session()


def green_tree_reflection(frame) -> tuple[int, int, int, int] | None:
    """Locate the clip's green tree with a transparent HSV color cue."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (32, 55, 35), (90, 255, 255))
    height, width = green.shape
    # In this clip the tree first enters from the far right, above the rails.
    green[:int(height * 0.25), :] = 0
    green[int(height * 0.82):, :] = 0
    green[:, :int(width * 0.50)] = 0
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(green)
    candidates = [
        index for index in range(1, count)
        if int(stats[index, cv2.CC_STAT_AREA]) >= 300
        and int(stats[index, cv2.CC_STAT_WIDTH]) >= 12
        and int(stats[index, cv2.CC_STAT_HEIGHT]) >= 12
    ]
    if not candidates:
        return None
    target = max(candidates, key=lambda index: int(stats[index, cv2.CC_STAT_AREA]))
    return tuple(int(value) for value in stats[target, :4])


initialize()
st.session_state.setdefault("history", [])
st.session_state.setdefault("autoplay", False)
st.session_state.setdefault("result", None)
pipeline: RailSafetyPipeline = st.session_state.pipeline
config = st.session_state.config

st.title("RailSafe Control Room")
st.caption("Research prototype. Perception, distance, TTC, and braking are software simulation only; this system controls no real train.")

with st.sidebar:
    st.subheader("Input")
    repository_videos = discover_videos(config)
    source_kind = st.radio("Source", ["Repository video", "Upload", "Webcam"], horizontal=True)
    selected_path: str | int | None = None
    if source_kind == "Repository video":
        if repository_videos:
            default_video = next((i for i, path in enumerate(repository_videos) if path.name.lower() == "complex_crash.mp4"), 0)
            selected_path = str(st.selectbox("Available repository footage", repository_videos, index=default_video, format_func=lambda value: value.name))
        else:
            st.warning("The upstream video catalog is known but its large MP4 files are not checked out locally yet.")
    elif source_kind == "Upload":
        upload = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
        if upload is not None:
            upload_dir = ROOT / "data/uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            target = upload_dir / f"{uuid.uuid4().hex[:10]}_{Path(upload.name).name}"
            target.write_bytes(upload.getbuffer())
            selected_path = str(target)
    else:
        selected_path = int(st.number_input("Camera index", min_value=0, max_value=16, value=0, step=1))
    if st.button("Open source", width="stretch", disabled=selected_path is None):
        open_capture(selected_path)
    if st.button("Close source", width="stretch", disabled=st.session_state.get("capture") is None):
        st.session_state.capture.release()
        st.session_state.capture = None
        st.session_state.source = None
        st.session_state.autoplay = False
    if st.button("Pause video" if st.session_state.get("autoplay", False) else ("Stopped by braking" if st.session_state.get("playback_stopped_by_braking", False) else "Play video"), width="stretch", disabled=st.session_state.get("capture") is None or st.session_state.get("playback_stopped_by_braking", False)):
        st.session_state.autoplay = not st.session_state.get("autoplay", False)

    if st.button("Load YOLO11n", width="stretch"):
        st.session_state.model_loaded = pipeline.load_models()
        if st.session_state.model_loaded and st.session_state.capture is not None:
            st.session_state.autoplay = True
    if pipeline.detector.error:
        st.error(pipeline.detector.error)
    st.subheader("Analysis settings")
    confidence = st.slider("Detector confidence", 0.05, 0.95, float(config["detection"]["confidence_threshold"]), 0.05)
    config["detection"]["confidence_threshold"] = confidence
    pipeline.detector.config["confidence_threshold"] = confidence
    st.caption("Confidence changes apply to the next processed frame.")
    st.session_state.playback_interval = st.slider("Playback refresh (seconds)", 0.05, 1.0, 0.15, 0.05)

st.caption(f"Video playback: {'PLAYING' if st.session_state.get('autoplay', False) else 'PAUSED'}")
st.caption("Green scan lines mark detected objects. Automatic braking is enabled for complex_crash.mp4; other videos show detections and risk without stopping the virtual train.")
def advance_frame() -> None:
    capture = st.session_state.capture
    if capture is None:
        return
    ok, frame = capture.read()
    if not ok:
        st.session_state.autoplay = False
        return
    dt_s = 1.0 / st.session_state.get("source_fps", 30.0)
    if not pipeline.train.brake_active:
        pipeline.train.accelerate(dt_s)
    speed_before_frame = pipeline.train.speed_kmh
    reflection = green_tree_reflection(frame) if st.session_state.get("crash_clip_demo", False) else None
    st.session_state.tree_reflection = reflection
    if reflection is not None:
        _, _, _, tree_height_px = reflection
        distance_m = float(config["distance"]["focal_length_px"]) * 0.15 / max(1, tree_height_px)
        ttc_s = distance_m / (speed_before_frame / 3.6) if speed_before_frame > 0 else None
        previous_tree_metrics = st.session_state.get("tree_metrics") or {}
        if ttc_s is None:
            ttc_s = previous_tree_metrics.get("ttc_s")
        stopping = TrainPhysics.stopping_metrics(
            speed_kmh=speed_before_frame,
            emergency_deceleration_mps2=float(config["train"]["emergency_brake_mps2"]),
            reaction_time_s=float(config["train"]["reaction_time_s"]),
            obstacle_distance_m=distance_m,
        )
        st.session_state.tree_metrics = {
            "distance_m": distance_m,
            "ttc_s": ttc_s,
            "braking_distance_m": stopping.braking_distance_m,
            "reaction_distance_m": stopping.reaction_distance_m,
            "stopping_distance_m": stopping.stopping_distance_m,
            "safety_margin_m": stopping.safety_margin_m,
        }
    result = pipeline.process(frame, dt_s, auto_brake=st.session_state.get("crash_clip_demo", False))
    st.session_state.result = result
    st.session_state.frame_id += 1
    if st.session_state.get("crash_clip_demo", False) and not st.session_state.get("demo_brake_triggered", False) and reflection is not None:
        pipeline.train.emergency_stop()
        st.session_state.demo_brake_triggered = True
    tree_metrics = st.session_state.get("tree_metrics")
    if st.session_state.get("crash_clip_demo", False) and st.session_state.get("demo_brake_triggered", False) and tree_metrics:
        result.assessment = SafetyAssessment(
            risk=RiskLevel.CRITICAL,
            ttc_s=tree_metrics["ttc_s"],
            reason="Green tree cue detected; emergency stop active for this clip demo",
            braking_distance_m=tree_metrics["braking_distance_m"],
            reaction_distance_m=tree_metrics["reaction_distance_m"],
            stopping_distance_m=tree_metrics["stopping_distance_m"],
            safety_margin_m=tree_metrics["safety_margin_m"],
            decision="EMERGENCY_BRAKING",
            distance_m=tree_metrics["distance_m"],
        )
        result.assessments.append(result.assessment)
    object_names = [f"{d.label} #{d.track_id if d.track_id is not None else '-'}" for d in result.detections]
    if st.session_state.get("crash_clip_demo", False) and st.session_state.get("demo_brake_triggered", False):
        object_names.append("green tree cue")
    st.session_state.history.append({
        "frame": st.session_state.frame_id,
        "time_s": pipeline.elapsed_s,
        "speed_kmh": pipeline.train.speed_kmh,
        "objects_detected": len(object_names),
        "objects": ", ".join(object_names),
        "distance_m": result.assessment.distance_m if result.assessment.distance_m is not None else (result.detections[0].estimated_distance_m if result.detections else None),
        "ttc_s": result.assessment.ttc_s,
        "stopping_distance_m": result.assessment.stopping_distance_m,
        "safety_margin_m": result.assessment.safety_margin_m,
        "risk": "UNSAFE / CRITICAL" if st.session_state.get("crash_clip_demo", False) and st.session_state.get("demo_brake_triggered", False) else result.assessment.risk.value,
        "decision": result.assessment.decision,
        "train_state": pipeline.train.state.value,
        "latency_ms": result.latency_ms,
    })
    st.session_state.logger.write(st.session_state.frame_id, result, pipeline.train.speed_kmh, pipeline.train.brake_active)
    if pipeline.train.brake_active and pipeline.train.speed_kmh <= 0:
        st.session_state.playback_stopped_by_braking = True
        st.session_state.autoplay = False


@st.fragment(run_every=st.session_state.get("playback_interval", 0.15))
def playback() -> None:
    if st.session_state.autoplay:
        advance_frame()
    result = st.session_state.get("result")
    left, right = st.columns([1.7, 1])
    with left:
        st.subheader("Front Camera")
        if result is not None:
            rendered = pipeline.render(result)
            height, width = rendered.shape[:2]
            scan_origin = (width // 2, height - 1)
            for detection in result.detections:
                x1, y1, x2, y2 = detection.bbox
                target = ((x1 + x2) // 2, (y1 + y2) // 2)
                cv2.line(rendered, scan_origin, target, (0, 255, 80), 3, cv2.LINE_AA)
                cv2.circle(rendered, target, 9, (0, 255, 80), 2, cv2.LINE_AA)
                cv2.putText(rendered, f"SCAN: {detection.label}", (max(8, target[0] - 80), max(32, target[1] - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 80), 2, cv2.LINE_AA)
            reflection = st.session_state.get("tree_reflection")
            if st.session_state.get("crash_clip_demo", False) and reflection is not None:
                x, y, box_width, box_height = reflection
                reflection = (x + box_width // 2, y + box_height // 2)
                cv2.line(rendered, scan_origin, reflection, (0, 255, 80), 4, cv2.LINE_AA)
                cv2.circle(rendered, reflection, 14, (0, 255, 80), 3, cv2.LINE_AA)
                cv2.putText(rendered, "GREEN TREE REFLECTION", (max(8, reflection[0] - 180), max(35, reflection[1] - 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 80), 2, cv2.LINE_AA)
            if st.session_state.get("crash_clip_demo", False) and st.session_state.get("demo_brake_triggered", False):
                brake_label = "EMERGENCY BRAKING" if pipeline.train.speed_kmh > 0 else "TRAIN STOPPED"
                cv2.putText(rendered, brake_label, (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 255, 80), 2, cv2.LINE_AA)
            st.image(cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB), width="stretch")
            st.caption(f"Frame {st.session_state.frame_id} | Source time {pipeline.elapsed_s:.2f} s")
        else:
            st.info("Open a source, load YOLO11n, and process a frame. Enable Auto-play video to advance continuously.")
    with right:
        st.subheader("Train Status")
        if st.session_state.get("playback_stopped_by_braking", False):
            message = (
                "Virtual train stopped before the tree impact segment. The clip is paused here."
                if st.session_state.get("crash_clip_demo", False)
                else "Virtual train reached a stop after emergency braking. The clip is paused here."
            )
            st.success(message)
        elif st.session_state.get("demo_brake_triggered", False):
            st.warning("Green tree cue detected: virtual emergency braking.")
        if st.session_state.get("crash_clip_demo", False) and st.session_state.get("demo_brake_triggered", False):
            st.error("UNSAFE: tree detected; emergency braking is active.")
        a, b = st.columns(2)
        a.metric("State", pipeline.train.state.value)
        b.metric("Speed", f"{pipeline.train.speed_kmh:.1f} km/h")
        a, b = st.columns(2)
        a.metric("Acceleration", f"{pipeline.train.acceleration_mps2:.1f} m/s2")
        b.metric("Brake", "ACTIVE" if pipeline.train.brake_active else "NORMAL")
        st.caption("Speed changes with video playback using the configured train acceleration; safety braking reduces it when triggered. This is simulated, not measured from the footage.")
        st.subheader("Safety Analysis")
        if result is None:
            st.metric("Risk", "SAFE")
        else:
            risk_label = "UNSAFE / CRITICAL" if st.session_state.get("crash_clip_demo", False) and st.session_state.get("demo_brake_triggered", False) else result.assessment.risk.value
            st.metric("Risk", risk_label)
            st.metric("Estimated distance", f"{result.assessment.distance_m:.2f} m" if result.assessment.distance_m is not None else "N/A")
            st.metric("Estimated TTC", f"{result.assessment.ttc_s:.2f} s" if result.assessment.ttc_s is not None else "N/A")
            st.metric("Safety margin", f"{result.assessment.safety_margin_m:.2f} m" if result.assessment.safety_margin_m is not None else "N/A")
            st.caption(result.assessment.reason)
            if st.session_state.get("crash_clip_demo", False) and st.session_state.get("tree_metrics"):
                st.caption("Tree distance is a rough monocular estimate using an assumed 0.15 m toy-tree height.")
            if result.assessment.risk.value in {"CRITICAL", "HIGH"} or pipeline.train.brake_active:
                st.subheader("Why is the system braking?")
                threat = next((item for item in result.assessments if item.object_id == result.assessment.object_id), result.assessment)
                detection = next((item for item in result.detections if item.track_id == result.assessment.object_id), None)
                st.write({
                    "obstacle_id": result.assessment.object_id,
                    "class": detection.label if detection else None,
                    "confidence": detection.confidence if detection else None,
                    "track_status": detection.track_status.value if detection else None,
                    "lateral_position": detection.lateral_position if detection else None,
                    "estimated_distance_m": detection.estimated_distance_m if detection else None,
                    "train_speed_kmh": pipeline.train.speed_kmh,
                    "ttc_s": threat.ttc_s,
                    "braking_distance_m": threat.braking_distance_m,
                    "stopping_distance_m": threat.stopping_distance_m,
                    "safety_margin_m": threat.safety_margin_m,
                    "trajectory": detection.trajectory_status.value if detection else None,
                    "risk": threat.risk.value,
                    "decision": threat.decision,
                })
            st.metric("Pipeline latency", f"{result.latency_ms:.1f} ms")
            st.metric("Pipeline FPS", f"{1000 / result.latency_ms:.1f}" if result.latency_ms else "N/A")
            st.caption(f"Stage timing: track mask {result.segmentation_ms:.1f} ms · detector {result.detection_ms:.1f} ms · safety {result.safety_ms:.1f} ms")
            st.metric("CPU utilization", f"{psutil.cpu_percent(interval=None):.0f}%")
            st.caption(f"Detector: YOLO11n / ByteTrack | Device: {pipeline.detector.model.device if pipeline.detector.available else 'not loaded'} | Track region: {result.segmentation_method}")
            if result.segmentation_error:
                st.warning(f"Track-region inference issue: {result.segmentation_error}")
            if pipeline.detector.error:
                st.error(pipeline.detector.error)
            if result.detections:
                detection = result.detections[0]
                st.subheader("Primary Detection")
                st.write({"class": detection.label, "confidence": f"{detection.confidence:.0%}", "object_id": detection.track_id, "on_track": detection.on_track, "track_overlap": f"{detection.track_overlap:.0%}", "estimated_distance_m": detection.estimated_distance_m})
            elif st.session_state.model_loaded:
                st.info("No eligible obstacle was detected in this frame.")
    st.divider()
    if st.session_state.history:
        st.subheader("Safety trends")
        chart = pd.DataFrame(st.session_state.history).set_index("time_s")
        st.line_chart(chart[["speed_kmh", "distance_m", "ttc_s", "stopping_distance_m", "safety_margin_m"]])
        summary_columns = [
            "frame", "objects_detected", "objects", "risk", "speed_kmh", "distance_m",
            "ttc_s", "stopping_distance_m", "safety_margin_m",
        ]
        st.dataframe(chart[summary_columns].tail(20), width="stretch")
        st.subheader("Session evidence")
        summary_csv = pd.DataFrame(st.session_state.history).to_csv(index=False).encode("utf-8")
        st.download_button("Download session summary CSV", summary_csv,
                           file_name=f"railsafe_{st.session_state.session_id}_summary.csv", mime="text/csv")
        log_path = st.session_state.logger.path
        if log_path.exists():
            st.download_button("Download detailed detection log", log_path.read_bytes(),
                               file_name=f"railsafe_{st.session_state.session_id}_detections.csv", mime="text/csv")
        latest = st.session_state.get("result")
        if latest and latest.detections:
            rows = []
            for index, detection in enumerate(latest.detections):
                assessment = latest.assessments[index] if index < len(latest.assessments) else latest.assessment
                rows.append({
                    "ID": detection.track_id,
                    "Class": detection.label,
                    "Confidence": round(detection.confidence, 3),
                    "Track status": detection.track_status.value,
                    "Confirmation": detection.temporal_status.value,
                    "Distance (m)": assessment.distance_m if assessment.distance_m is not None else detection.estimated_distance_m,
                    "TTC (s)": assessment.ttc_s,
                    "Stopping distance (m)": assessment.stopping_distance_m,
                    "Safety margin (m)": assessment.safety_margin_m,
                    "Risk": assessment.risk.value,
                    "Trajectory": detection.trajectory_status.value,
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Distance and TTC are estimates based on configured monocular assumptions. Verify against calibrated ground truth before using any quantitative research claim.")


if st.button("Process next frame", type="primary", width="stretch", disabled=st.session_state.get("playback_stopped_by_braking", False)):
    if st.session_state.capture is None:
        st.warning("Open a valid video or webcam source first.")
    else:
        advance_frame()

playback()
