from __future__ import annotations

import sys
import uuid
import json
import importlib
import math
import struct
import wave
from datetime import date, datetime
from io import BytesIO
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
from enhanced.demo_cue import locate_green_demo_target
from enhanced.logging import SafetyCSVLogger
from enhanced.pipeline import RailSafetyPipeline
from enhanced.types import RiskLevel
from enhanced.video_enhancement import enhance_low_light
from simulation.train import TrainPhysics
import dashboard.incident_store as incident_store_module

# Streamlit reruns this file in a persistent process. Reload our local store
# module so added methods are not hidden by Python's module cache after edits.
importlib.reload(incident_store_module)
IncidentStore = incident_store_module.IncidentStore


st.set_page_config(page_title="RailSafe TrackGuard", page_icon="🚆", layout="wide")

RISK_COLORS = {
    "SAFE": "#39d98a", "LOW": "#6ed6b5", "CAUTION": "#f5c451",
    "WARNING": "#f5c451", "HIGH": "#ff963d", "CRITICAL": "#ff5364",
}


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
        st.session_state.history = []
        st.session_state.incidents = []
        st.session_state.snapshots = []
        st.session_state.last_alert_risk = {}
        st.session_state.detection_points = []
        st.session_state.service_braking = False
        st.session_state.alert_sound_enabled = False
        st.session_state.low_light_enabled = False
        st.session_state.low_light_brightness = 0
        st.session_state.low_light_contrast = 1.25
        st.session_state.demo_brake_triggered = False
        st.session_state.demo_tree_reflection = None
        track_cfg = config.get("track_detection", config.get("track_segmentation", {}))
        st.session_state.multi_roi_horizon = int(float(track_cfg.get("fallback_horizon_ratio", 0.42)) * 100)
        top_width = float(track_cfg.get("fallback_top_width_ratio", 0.10))
        bottom_width = float(track_cfg.get("fallback_bottom_width_ratio", 0.86))
        st.session_state.multi_roi_left_top = int(50 - top_width * 50)
        st.session_state.multi_roi_right_top = int(50 + top_width * 50)
        st.session_state.multi_roi_left_bottom = int(50 - bottom_width * 50)
        st.session_state.multi_roi_right_bottom = int(50 + bottom_width * 50)
        st.session_state.incident_store = IncidentStore(ROOT / "outputs/railsafe_incidents.sqlite3")
        start_evidence_session()


def open_capture(source: str) -> None:
    current = st.session_state.capture
    if current is not None:
        current.release()
    capture = cv2.VideoCapture(source)
    st.session_state.capture = capture if capture.isOpened() else None
    st.session_state.source = source
    reported_fps = capture.get(cv2.CAP_PROP_FPS) if capture.isOpened() else 0
    st.session_state.source_fps = reported_fps if reported_fps and 1 <= reported_fps <= 240 else 30.0
    st.session_state.frame_id = 0
    st.session_state.autoplay = bool(st.session_state.capture is not None and st.session_state.model_loaded)
    st.session_state.pipeline.reset()
    st.session_state.history = []
    st.session_state.incidents = []
    st.session_state.snapshots = []
    st.session_state.last_alert_risk = {}
    st.session_state.detection_points = []
    st.session_state.new_alert = None
    st.session_state.audio_alert_pending = False
    st.session_state.result = None
    st.session_state.playback_stopped_by_braking = False
    st.session_state.service_braking = False
    st.session_state.demo_clip = isinstance(source, str) and Path(source).name.lower() == "complex_crash.mp4"
    st.session_state.demo_brake_triggered = False
    st.session_state.demo_tree_reflection = None
    start_evidence_session()


def badge(label: str, value: str, tone: str = "neutral") -> None:
    st.markdown(f'<div class="status-chip {tone}"><span class="dot"></span><b>{label}</b><span>{value}</span></div>', unsafe_allow_html=True)


def make_alert_tone() -> bytes:
    rate, duration = 22050, 0.34
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        samples = [int(9000 * math.sin(2 * math.pi * 880 * index / rate)) for index in range(int(rate * duration))]
        wav.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))
    return output.getvalue()


def render_demo_reflection(frame: np.ndarray, bbox: tuple[int, int, int, int] | None, braking: bool) -> np.ndarray:
    """Draw the visible line-to-target cue for the named tabletop demo."""
    output = frame.copy()
    if bbox is None:
        return output
    x, y, box_width, box_height = bbox
    target = (x + box_width // 2, y + box_height // 2)
    origin = (output.shape[1] // 2, output.shape[0] - 1)
    green = (0, 255, 80)
    cv2.line(output, origin, target, green, 4, cv2.LINE_AA)
    cv2.circle(output, target, max(12, box_height // 2), green, 3, cv2.LINE_AA)
    cv2.rectangle(output, (x, y), (x + box_width, y + box_height), green, 2, cv2.LINE_AA)
    cv2.putText(output, "DEMO GREEN REFLECTION CUE", (24, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.8, green, 2, cv2.LINE_AA)
    if braking:
        label = "VIRTUAL EMERGENCY BRAKING" if pipeline.train.speed_kmh > 0 else "VIRTUAL TRAIN STOPPED"
        cv2.putText(output, label, (24, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 70, 255), 2, cv2.LINE_AA)
    return output


def pdf_report(frame: pd.DataFrame) -> bytes:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    output = BytesIO()
    with PdfPages(output) as pdf:
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        fig.patch.set_facecolor("#101923")
        ax.set_facecolor("#101923")
        ax.axis("off")
        ax.text(0.02, .94, "RailSafe TrackGuard", color="white", fontsize=24, weight="bold")
        ax.text(.02, .88, "Session safety analysis · software-only research prototype", color="#a8bacb", fontsize=12)
        ax.text(.02, .80, f"Frames analyzed: {len(frame)}", color="white", fontsize=13)
        if not frame.empty:
            critical = int(frame["risk"].isin(["CRITICAL", "HIGH", "UNSAFE / CRITICAL"]).sum())
            ax.text(.02, .75, f"High / critical frames: {critical}", color="#ff6876", fontsize=13)
            ax.text(.02, .70, f"Peak speed: {frame['speed_kmh'].max():.1f} km/h", color="white", fontsize=13)
            recent = frame.tail(18)
            columns = [c for c in ["frame", "time_s", "objects", "risk", "speed_kmh", "distance_m", "ttc_s"] if c in recent]
            table = ax.table(cellText=recent[columns].fillna("—").round(2).values, colLabels=columns,
                             cellLoc="left", colLoc="left", bbox=[.02, .08, .96, .54])
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            for cell in table.get_celld().values():
                cell.set_facecolor("#182431")
                cell.set_edgecolor("#314253")
                cell.get_text().set_color("white")
        pdf.savefig(fig, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        if not frame.empty:
            fig, ax = plt.subplots(figsize=(11.7, 5.5))
            for col, color in [("speed_kmh", "#55b7ff"), ("distance_m", "#44d69a"), ("ttc_s", "#ffb84d")]:
                if col in frame and frame[col].notna().any():
                    ax.plot(frame["time_s"], frame[col], label=col.replace("_", " "), color=color)
            ax.set_title("Session trends")
            ax.set_xlabel("Source time (s)")
            ax.grid(alpha=.2)
            ax.legend()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return output.getvalue()


def page_incidents(store: IncidentStore) -> None:
    st.header("Incident Management")
    current_result = st.session_state.get("result")
    if pipeline.train.brake_active:
        st.error("VIRTUAL EMERGENCY BRAKING ACTIVE · Review the braking decision in the selected incident. This simulation controls no train equipment.")
    if current_result is not None and current_result.assessment.risk in {RiskLevel.HIGH, RiskLevel.CRITICAL}:
        st.error(f"{current_result.assessment.risk.value} ALERT · {current_result.assessment.reason}")
    all_events = store.list()
    categories = ["All", *sorted({item["category"] for item in all_events})]
    risks = ["All", *sorted({item["risk"] for item in all_events})]
    a, b, c = st.columns([1, 1, 1.5])
    category = a.selectbox("Obstacle category", categories, key="incident_category_filter")
    risk = b.selectbox("Risk level", risks, key="incident_risk_filter")
    search = c.text_input("Search ID, object, tracking ID, or explanation")
    date_range = st.date_input("Incident date range", value=(date.today().replace(day=1), date.today()), key="incident_dates")
    start, end = (date_range[0].isoformat(), date_range[-1].isoformat()) if isinstance(date_range, (tuple, list)) else (None, None)
    events = store.list(category=category, risk=risk, start=start, end=end)
    if search:
        term = search.casefold()
        events = [event for event in events if term in " ".join(str(event.get(field) or "") for field in
                  ("incident_id", "category", "tracking_id", "reason", "source")).casefold()]
    if not events:
        st.info("No incidents match these filters. Events are stored locally in SQLite.")
        return
    table_rows = [{
        "Time": event["timestamp"], "Incident ID": event["incident_id"], "Obstacle": event["category"],
        "Track ID": event["tracking_id"] or "N/A", "Confidence": f"{event['confidence']:.0%}" if event["confidence"] is not None else "N/A",
        "Distance": f"{event['distance_m']:.1f} m" if event["distance_m"] is not None else "N/A",
        "TTC": f"{event['ttc_s']:.1f} s" if event["ttc_s"] is not None else "N/A",
        "Risk": event["risk"], "Braking": event["braking_decision"],
        "Acknowledged": "Yes" if event["acknowledged"] else "No", "Resolved": "Yes" if event["resolved"] else "No",
    } for event in events]
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")
    selected_id = st.selectbox("Incident details", [event["incident_id"] for event in events])
    selected = next(event for event in events if event["incident_id"] == selected_id)
    st.markdown(f"### {selected['category']} · {selected['risk']}")
    st.write(selected["reason"])
    st.json({key: selected[key] for key in ("incident_id", "timestamp", "source", "tracking_id", "confidence", "distance_m", "ttc_s", "braking_decision", "bbox_json")})
    if selected["snapshot_path"] and Path(selected["snapshot_path"]).exists():
        st.image(selected["snapshot_path"], caption=f"Saved frame · {selected['incident_id']}", width=720)
    a, b = st.columns(2)
    if a.button("Acknowledge incident", disabled=bool(selected["acknowledged"])):
        store.update(selected_id, acknowledged=True)
        st.rerun()
    if b.button("Mark resolved", disabled=bool(selected["resolved"])):
        store.update(selected_id, resolved=True)
        st.rerun()


def page_analytics(store: IncidentStore) -> None:
    import matplotlib.pyplot as plt

    st.header("Safety Analytics")
    date_range = st.date_input("Detection date range", value=(date.today().replace(day=1), date.today()), key="analytics_dates")
    start, end = (date_range[0].isoformat(), date_range[-1].isoformat()) if isinstance(date_range, (tuple, list)) else (None, None)
    selected_class = st.selectbox("Heatmap category", ["All", *sorted({d["category"] for d in store.list_detections(start=start, end=end)})])
    detections = store.list_detections(category=selected_class, start=start, end=end)
    incidents = store.list(start=start, end=end)
    performance = store.list_performance(start=start, end=end)
    performance_frame = pd.DataFrame(performance)
    if not performance_frame.empty:
        performance_frame["fps"] = pd.to_numeric(performance_frame["fps"], errors="coerce")
        # Older runs recorded 1 / a near-zero no-model latency as frame rate.
        # Treat those impossible rates as unavailable rather than plotting them.
        performance_frame.loc[(performance_frame["fps"] <= 0) | (performance_frame["fps"] > 240), "fps"] = np.nan
    total_detections = len(detections)
    critical_count = sum(event["risk"] == "CRITICAL" for event in incidents)
    brake_count = sum("BRAKING" in (event["braking_decision"] or "") for event in incidents)
    avg_fps = performance_frame["fps"].dropna().mean() if not performance_frame.empty else None
    avg_latency = performance_frame["latency_ms"].dropna().mean() if not performance_frame.empty else None
    a, b, c, d = st.columns(4)
    a.metric("Detected objects", total_detections)
    b.metric("Incidents", len(incidents))
    c.metric("Critical incidents", critical_count)
    d.metric("Brake events", brake_count)
    a, b = st.columns(2)
    a.metric("Mean live pipeline FPS", f"{avg_fps:.1f}" if avg_fps is not None and pd.notna(avg_fps) else "N/A")
    b.metric("Mean live latency", f"{avg_latency:.1f} ms" if avg_latency is not None and pd.notna(avg_latency) else "N/A")
    left, right = st.columns(2)
    with left:
        st.subheader("Obstacle categories")
        if detections:
            st.bar_chart(pd.Series([item["category"] for item in detections]).value_counts(), height=260)
        else:
            st.info("No detections in this date range.")
    with right:
        st.subheader("Risk distribution · incidents")
        severity_risks = {"SAFE", "LOW", "CAUTION", "WARNING", "HIGH", "CRITICAL"}
        classified_risks = [item["risk"] for item in incidents if item.get("risk") in severity_risks]
        if classified_risks:
            st.bar_chart(pd.Series(classified_risks).value_counts().reindex(
                ["SAFE", "LOW", "CAUTION", "WARNING", "HIGH", "CRITICAL"], fill_value=0), height=260)
        else:
            st.info("No severity-classified incidents in this date range. Demo and simulated events are excluded.")
    st.subheader("Detection frequency")
    if detections:
        times = pd.to_datetime([item["timestamp"] for item in detections], errors="coerce")
        frequency = pd.Series(1, index=times).dropna().resample("min").sum().rename("detections per minute")
        st.line_chart(frequency, height=220)
    else:
        st.info("No timestamped detections are available for this range.")
    st.subheader("Detection concentration heatmap")
    if detections:
        points = []
        for item in detections:
            try:
                center = json.loads(item["bbox_json"])["center_normalized"]
                points.append((float(center[0]), float(center[1])))
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                continue
        if points:
            x_values, y_values = zip(*points)
            heat, xedges, yedges = np.histogram2d(x_values, y_values, bins=(36, 24), range=((0, 1), (0, 1)))
            fig, ax = plt.subplots(figsize=(10, 4.3))
            image = ax.imshow(heat.T, origin="upper", extent=(0, 1, 1, 0), cmap="inferno", aspect="auto")
            ax.set_xlabel("Frame-relative horizontal position")
            ax.set_ylabel("Frame-relative vertical position")
            ax.set_title("Recorded detection concentration · not geographic coordinates")
            incident_x, incident_y = [], []
            for item in incidents:
                if selected_class != "All" and item["category"] != selected_class:
                    continue
                try:
                    box = json.loads(item["bbox_json"] or "{}")
                    bbox, size = box["bbox_px"], box["frame_size_px"]
                    incident_x.append((bbox[0] + bbox[2]) / (2 * size[0]))
                    incident_y.append((bbox[1] + bbox[3]) / (2 * size[1]))
                except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                    continue
            if incident_x:
                ax.scatter(incident_x, incident_y, marker="*", color="#53d8ff", edgecolors="white", s=90, label="recorded incidents")
                ax.legend(loc="upper right")
            fig.colorbar(image, ax=ax, label="observations")
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
    else:
        st.caption("Heatmap needs recorded bounding-box coordinates from analyzed frames.")
    st.subheader("Pipeline performance")
    if not performance_frame.empty:
        performance_frame["timestamp"] = pd.to_datetime(performance_frame["timestamp"], errors="coerce")
        performance_frame = performance_frame.dropna(subset=["timestamp"]).sort_values("timestamp")
        st.line_chart(performance_frame.set_index("timestamp")[["fps", "latency_ms", "inference_ms"]], height=230)
    else:
        st.caption("Performance metrics become available after frames are processed.")


def page_digital_twin(result) -> None:
    import matplotlib.pyplot as plt

    st.header("Railway Digital Twin")
    st.caption("Schematic view synchronized to the latest detector frame. Positions are normalized image coordinates, not GPS or surveyed track coordinates.")
    track_ids = sorted({d.track_id for d in result.detections if d.track_id is not None}) if result is not None else []
    focus_track = st.selectbox("Object focus", ["All tracked objects", *track_ids], key="digital_twin_focus")
    speed = pipeline.train.speed_kmh
    distance = result.assessment.distance_m if result else None
    metrics = TrainPhysics.stopping_metrics(speed, float(config["train"]["emergency_brake_mps2"]), float(config["train"]["reaction_time_s"]), distance)
    left, right = st.columns([1.5, 1])
    with left:
        if result is None:
            st.info("Process a frame to populate the digital twin with actual detections.")
        else:
            fig, ax = plt.subplots(figsize=(8, 5))
            chart_background = "#101923"
            chart_text = "#e9f0f6"
            chart_grid = "#7890a3"
            ax.set_facecolor(chart_background)
            fig.patch.set_facecolor(chart_background)
            mask = result.mask
            height, width = mask.shape
            ys = np.arange(height)
            left_edge, right_edge = [], []
            for y in ys:
                xs = np.flatnonzero(mask[y])
                if xs.size:
                    left_edge.append((xs[0] / width, y / height))
                    right_edge.append((xs[-1] / width, y / height))
            if left_edge:
                polygon = np.array(left_edge + right_edge[::-1])
                ax.fill(polygon[:, 0], polygon[:, 1], color="#159d67", alpha=.22, label="detected corridor mask")
                ax.plot(*np.array(left_edge).T, color="#39d98a", linewidth=1)
                ax.plot(*np.array(right_edge).T, color="#39d98a", linewidth=1)
            ax.scatter([.5], [.97], marker="^", s=180, color="#4db6ff", label="virtual train / video viewpoint")
            for detection in result.detections:
                if focus_track != "All tracked objects" and detection.track_id != focus_track:
                    continue
                x1, y1, x2, y2 = detection.bbox
                x, y = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
                color = "#ff5364" if detection.track_status.value == "ON_TRACK" else "#ff963d" if detection.track_status.value == "PARTIALLY_ON_TRACK" else "#f5c451"
                ax.scatter([x], [y], color=color, s=65, edgecolors="white", linewidths=.6)
                label = f"{detection.label} #{detection.track_id if detection.track_id is not None else '—'}"
                if detection.corridor_entry_s is not None:
                    label += f" · entry ~{detection.corridor_entry_s:.1f}s"
                ax.annotate(label, (x, y), xytext=(5, 6), textcoords="offset points", color=chart_text, fontsize=8)
                if detection.predicted_center is not None:
                    px, py = detection.predicted_center
                    ax.annotate("", xy=(px / width, py / height), xytext=(x, y),
                                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5})
            ax.set_xlim(0, 1)
            ax.set_ylim(1, 0)
            ax.set_xlabel("image-relative lateral position", color=chart_text)
            ax.set_ylabel("image-relative vertical position", color=chart_text)
            ax.tick_params(colors=chart_text)
            ax.legend(loc="upper right", labelcolor=chart_text, facecolor=chart_background, edgecolor=chart_grid)
            ax.grid(alpha=.15, color=chart_grid)
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
            fig, ax = plt.subplots(figsize=(8, 1.8))
            ax.set_title("Longitudinal stopping projection · metres from current train position")
            ax.hlines(0, 0, max(10, metrics.stopping_distance_m * 1.2, distance or 0), color="#7890a3", linewidth=2)
            ax.scatter([0], [0], marker="^", s=120, color="#4db6ff", label="virtual train")
            ax.scatter([metrics.stopping_distance_m], [0], marker="|", s=380, linewidths=3, color="#ff963d", label="estimated stop")
            if distance is not None:
                ax.scatter([distance], [0], marker="x", s=100, linewidths=2, color="#ff5364", label="estimated obstacle")
            ax.set_yticks([])
            ax.set_xlabel("distance from virtual train (m)")
            ax.legend(loc="upper center", ncol=3, fontsize=8)
            ax.grid(axis="x", alpha=.18)
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
    with right:
        st.metric("Virtual train state", pipeline.train.state.value.replace("_", " "))
        st.metric("Simulated speed", f"{speed:.1f} km/h")
        st.metric("Estimated stopping position", f"{metrics.stopping_distance_m:.1f} m from current position")
        st.metric("Latest obstacle risk", result.assessment.risk.value if result else "N/A")
        st.metric("On-track objects", sum(d.track_status.value == "ON_TRACK" for d in result.detections) if result else "N/A")
        st.caption("The stopping position is a physics estimate from the virtual train state; obstacle distances remain monocular estimates.")


def page_assistant(result) -> None:
    st.header("AI Safety Assistant")
    st.caption("Explanation generated from current pipeline fields and configured rules. It does not independently verify the video.")
    if st.session_state.get("demo_clip") and st.session_state.get("demo_brake_triggered"):
        st.warning("The named clip's green color cue has latched the virtual emergency brake. This demonstration heuristic is separate from YOLO object detection.")
    if result is None:
        st.info("No analyzed frame is available. Load a model and process video to see a grounded explanation.")
        return
    assessment = result.assessment
    detection = next((item for item in result.detections if item.track_id == assessment.object_id), None)
    if detection is None and result.detections:
        detection = result.detections[0]
    if detection is None:
        if st.session_state.get("demo_clip") and st.session_state.get("demo_brake_triggered"):
            st.warning("YOLO did not detect a tree in the latest frame. The separate green reflection cue for complex_crash.mp4 activated virtual emergency braking; distance and TTC for that cue are unavailable.")
        elif pipeline.train.brake_active:
            st.warning("No object was detected by the configured detector in the latest analyzed frame. The virtual emergency brake is active from a simulation control or earlier frame; no obstacle distance or TTC is available for this frame.")
        else:
            st.success("No object was detected by the configured detector in the latest analyzed frame. No obstacle distance or TTC is available, and the current frame assessment is SAFE.")
        st.caption(f"Pipeline reason: {assessment.reason}")
        return
    x1, y1, x2, y2 = detection.bbox
    frame_h, frame_w = result.frame.shape[:2]
    location = ("left" if (x1 + x2) / 2 < frame_w / 3 else "right" if (x1 + x2) / 2 > frame_w * 2 / 3 else "center") + ", " + ("upper" if (y1 + y2) / 2 < frame_h / 3 else "lower" if (y1 + y2) / 2 > frame_h * 2 / 3 else "middle") + " part of frame"
    braking = "has been activated" if pipeline.train.brake_active else "has not been activated"
    st.markdown(f"### {detection.label.title()} · {assessment.risk.value}")
    st.write(f"{detection.label.title()} detected in the {location}. Tracking ID: {detection.track_id if detection.track_id is not None else 'unavailable'}. Confidence: {detection.confidence:.0%}. Corridor classification: {detection.track_status.value}. Risk is {assessment.risk.value} because {assessment.reason.lower()}. The virtual braking simulation {braking}.")
    st.markdown("**Available measurements**")
    st.write({"estimated_distance_m": assessment.distance_m if assessment.distance_m is not None else "N/A",
              "estimated_ttc_s": assessment.ttc_s if assessment.ttc_s is not None else "N/A",
              "ttc_basis": assessment.ttc_method or "N/A",
              "safety_margin_m": assessment.safety_margin_m if assessment.safety_margin_m is not None else "N/A",
              "movement": detection.trajectory_status.value,
              "projected_corridor_entry_s": detection.corridor_entry_s if detection.corridor_entry_s is not None else "N/A",
              "braking_decision": assessment.decision})
    st.caption("Distance and TTC depend on configured monocular assumptions; trajectory is a short-horizon image-space projection.")


def page_reports(store: IncidentStore) -> None:
    st.header("Reports & Diagnostics")
    date_range = st.date_input("Report date range", value=(date.today().replace(day=1), date.today()), key="report_dates")
    start, end = (date_range[0].isoformat(), date_range[-1].isoformat()) if isinstance(date_range, (tuple, list)) else (None, None)
    incidents = store.list(start=start, end=end)
    detections = store.list_detections(start=start, end=end)
    performance = store.list_performance(start=start, end=end)
    incident_frame = pd.DataFrame(incidents)
    detection_frame = pd.DataFrame(detections)
    st.metric("Incidents in range", len(incidents))
    st.metric("Detections in range", len(detections))
    performance_frame = pd.DataFrame(performance)
    if not performance_frame.empty:
        performance_frame["fps"] = pd.to_numeric(performance_frame["fps"], errors="coerce")
        performance_frame.loc[(performance_frame["fps"] <= 0) | (performance_frame["fps"] > 240), "fps"] = np.nan
    p1, p2, p3 = st.columns(3)
    valid_fps = performance_frame["fps"].dropna() if not performance_frame.empty else pd.Series(dtype=float)
    p1.metric("Mean pipeline FPS", f"{valid_fps.mean():.1f}" if not valid_fps.empty else "N/A")
    p2.metric("Mean latency", f"{performance_frame['latency_ms'].mean():.1f} ms" if not performance_frame.empty else "N/A")
    p3.metric("Emergency brake events", sum("EMERGENCY" in (event["braking_decision"] or "") for event in incidents))
    if not incident_frame.empty:
        st.dataframe(incident_frame[["timestamp", "incident_id", "category", "tracking_id", "confidence", "distance_m", "ttc_s", "risk", "braking_decision", "reason"]], hide_index=True, width="stretch")
    st.download_button("Download incident history CSV", incident_frame.to_csv(index=False).encode(),
                       file_name="railsafe_incidents.csv", mime="text/csv", disabled=incident_frame.empty)
    st.download_button("Download detection records CSV", detection_frame.to_csv(index=False).encode(),
                       file_name="railsafe_detections.csv", mime="text/csv", disabled=detection_frame.empty)
    st.download_button("Generate PDF safety report", incident_pdf_report(incidents, detections, performance),
                       file_name="railsafe_safety_report.pdf", mime="application/pdf", disabled=not incidents and not detections)
    st.markdown("#### Current system diagnostics")
    a, b, c = st.columns(3)
    a.metric("YOLO11n", "READY" if pipeline.detector.available else "NOT LOADED")
    b.metric("ByteTrack", "ACTIVE" if pipeline.detector.available else "STANDBY")
    c.metric("Video source", "OPEN" if st.session_state.capture is not None else "STANDBY")
    st.caption("Persistent records are stored in outputs/railsafe_incidents.sqlite3; snapshots are stored under outputs/incidents/.")


def incident_pdf_report(incidents: list[dict], detections: list[dict], performance: list[dict] | None = None) -> bytes:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    output = BytesIO()
    with PdfPages(output) as pdf:
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.axis("off")
        ax.set_title("RailSafe TrackGuard · Safety Report", loc="left", fontsize=22, pad=24)
        perf_frame = pd.DataFrame(performance or [])
        if not perf_frame.empty:
            perf_frame["fps"] = pd.to_numeric(perf_frame["fps"], errors="coerce")
            perf_frame.loc[(perf_frame["fps"] <= 0) | (perf_frame["fps"] > 240), "fps"] = np.nan
        valid_fps = perf_frame["fps"].dropna() if not perf_frame.empty else pd.Series(dtype=float)
        mean_fps = f"{valid_fps.mean():.1f}" if not valid_fps.empty else "N/A"
        mean_latency = f"{perf_frame['latency_ms'].mean():.1f} ms" if not perf_frame.empty else "N/A"
        brake_events = sum("EMERGENCY" in (item.get("braking_decision") or "") for item in incidents)
        risk_counts = pd.Series([item.get("risk", "N/A") for item in incidents]).value_counts().to_dict()
        category_counts = pd.Series([item.get("category", "N/A") for item in detections]).value_counts().to_dict()
        ax.text(0, .94, f"Generated: {datetime.now().astimezone().isoformat(timespec='minutes')}\nProject: RailSafe · software-only research prototype\nIncidents: {len(incidents)} · Detection records: {len(detections)} · Emergency brake events: {brake_events}\nRisk distribution: {risk_counts or 'N/A'}\nObstacle categories: {category_counts or 'N/A'}\nMean pipeline FPS: {mean_fps} · Mean latency: {mean_latency}", transform=ax.transAxes, va="top")
        if incidents:
            frame = pd.DataFrame(incidents).head(24)
            cols = [name for name in ("timestamp", "category", "tracking_id", "risk", "braking_decision", "distance_m", "ttc_s") if name in frame]
            table = ax.table(cellText=frame[cols].fillna("N/A").values, colLabels=cols, cellLoc="left", colLoc="left", bbox=[0, .02, 1, .55])
            table.auto_set_font_size(False)
            table.set_fontsize(7)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        for item in incidents:
            snapshot = item.get("snapshot_path")
            if snapshot and Path(snapshot).exists():
                image = cv2.imread(snapshot)
                if image is None:
                    continue
                fig, ax = plt.subplots(figsize=(11.7, 7))
                ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                ax.axis("off")
                ax.set_title(f"{item['timestamp']} · {item['category']} · {item['risk']} · {item['incident_id']}")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
    return output.getvalue()


initialize()
# Release any device capture left active from an earlier app version.
if isinstance(st.session_state.get("source"), int):
    stale_capture = st.session_state.get("capture")
    if stale_capture is not None:
        stale_capture.release()
    st.session_state.capture = None
    st.session_state.source = None
    st.session_state.autoplay = False
st.session_state.setdefault("history", [])
st.session_state.setdefault("incidents", [])
st.session_state.setdefault("snapshots", [])
st.session_state.setdefault("autoplay", False)
st.session_state.setdefault("result", None)
st.session_state.setdefault("service_braking", False)
st.session_state.setdefault("last_alert_risk", {})
st.session_state.setdefault("detection_points", [])
st.session_state.setdefault("alert_sound_enabled", False)
st.session_state.setdefault("low_light_enabled", False)
st.session_state.setdefault("low_light_brightness", 0)
st.session_state.setdefault("low_light_contrast", 1.25)
st.session_state.setdefault("demo_clip", False)
st.session_state.setdefault("demo_brake_triggered", False)
st.session_state.setdefault("demo_tree_reflection", None)
_track_cfg = st.session_state.config.get("track_detection", st.session_state.config.get("track_segmentation", {}))
_top_width = float(_track_cfg.get("fallback_top_width_ratio", 0.10))
_bottom_width = float(_track_cfg.get("fallback_bottom_width_ratio", 0.86))
st.session_state.setdefault("multi_view_speed", 1.0)
st.session_state.setdefault("live_view_mode", "3 screens")
st.session_state.setdefault("multi_view_enhanced", True)
st.session_state.setdefault("multi_view_brightness", 0)
st.session_state.setdefault("multi_view_contrast", 1.25)
st.session_state.setdefault("multi_view_detection_overlay", True)
st.session_state.setdefault("multi_view_boundaries", True)
st.session_state.setdefault("multi_view_trajectories", True)
st.session_state.setdefault("multi_view_danger_zone", True)
st.session_state.setdefault("multi_roi_horizon", int(float(_track_cfg.get("fallback_horizon_ratio", 0.42)) * 100))
st.session_state.setdefault("multi_roi_left_top", int(50 - _top_width * 50))
st.session_state.setdefault("multi_roi_right_top", int(50 + _top_width * 50))
st.session_state.setdefault("multi_roi_left_bottom", int(50 - _bottom_width * 50))
st.session_state.setdefault("multi_roi_right_bottom", int(50 + _bottom_width * 50))
# Rebind on each full Streamlit rerun. The store is a lightweight path wrapper;
# its constructor validates/recreates schema after file replacement or upgrades.
st.session_state.incident_store = IncidentStore(ROOT / "outputs/railsafe_incidents.sqlite3")
pipeline: RailSafetyPipeline = st.session_state.pipeline
config = st.session_state.config

with st.sidebar:
    st.markdown("**Appearance**")
    st.caption("Dark control-room theme")

dark_css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#0b1118; --panel:#111b25; --line:#243443; --muted:#93a5b7; --text:#e9f0f6; }
#MainMenu { display:none!important; }
.stApp { background:radial-gradient(ellipse at 50% -20%,#1a2a38 0%,#0b1118 52%); color:var(--text); font-family:'Manrope',sans-serif; }
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { background:#0b1118!important; }
[data-testid="stToolbar"] { background:transparent!important; }
[data-testid="stSidebar"] { background:#0e1720!important; border-right:1px solid var(--line); color:#d9e4ed; }
[data-testid="stSidebar"] label,[data-testid="stSidebar"] p,[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color:#c5d2de!important; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stRadio"] label,
[data-testid="stCheckbox"] label, [data-testid="stToggle"] label { color:#c5d2de!important; }
h1,h2,h3 { letter-spacing:-.035em; } h1 { font-size:2.05rem!important; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#14212c,#101922); border:1px solid #263847; padding:14px 16px; border-radius:12px; }
[data-testid="stMetricLabel"] { color:#9fb1c1; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] > div { color:#edf5fa!important; font-size:clamp(1.15rem, 1.8vw, 1.85rem)!important; line-height:1.18!important; white-space:normal!important; overflow-wrap:anywhere; }
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] > div { background:#111b25!important; color:#e9f0f6!important; border-color:#344757!important; }
[data-testid="stSelectbox"] [data-baseweb="select"] svg { fill:#c5d2de!important; }
[data-baseweb="popover"],[data-baseweb="menu"] { background:#111b25!important; }
[role="option"] { color:#e9f0f6!important; }
.statusbar { display:flex; flex-wrap:wrap; gap:9px; margin:12px 0 20px; }
.status-chip { display:flex; align-items:center; gap:9px; padding:9px 13px; border:1px solid #263847; background:#111b25; border-radius:10px; color:#a9bac8; font:500 11px 'DM Mono',monospace; }
.status-chip b { color:#e5edf3; letter-spacing:.04em; } .status-chip .dot { width:8px;height:8px;border-radius:50%;background:#718293; }
.status-chip.ok .dot { background:#39d98a; box-shadow:0 0 9px #39d98a99; } .status-chip.warn .dot { background:#f5c451; } .status-chip.alert .dot { background:#ff5364; box-shadow:0 0 9px #ff536499; }
.eyebrow { color:#68b9ff; font:500 10px 'DM Mono',monospace; letter-spacing:.17em; text-transform:uppercase; }
.panel-title { display:flex; align-items:center; gap:9px; margin:0 0 12px; font-size:1.1rem; font-weight:800; }
div[data-testid="stTabs"] button { font-weight:700; }
div[data-testid="stDataFrame"] { border:1px solid #253746; border-radius:10px; }
button[kind="primary"] { background:#1685d5; border-color:#1685d5; }
@media(max-width:800px) { h1 { font-size:1.6rem!important; } .statusbar { gap:6px; } }
</style>
"""
st.markdown(dark_css, unsafe_allow_html=True)

st.markdown('<div class="eyebrow">AAVISHKAR · TRACKGUARD CONTROL SYSTEM</div>', unsafe_allow_html=True)
st.title("Railway Safety Monitoring")
st.caption("AI-assisted track surveillance · YOLO11n + ByteTrack · Virtual train response")

source_open = st.session_state.capture is not None

with st.sidebar:
    st.markdown('<div class="eyebrow">SOURCE & CONTROLS</div>', unsafe_allow_html=True)
    repository_videos = discover_videos(config)
    source_kind = st.radio("Input source", ["Repository video", "Upload"], horizontal=True)
    selected_path: str | None = None
    if source_kind == "Repository video":
        if repository_videos:
            default_video = next((i for i, path in enumerate(repository_videos) if path.name.lower() == "complex_crash.mp4"), 0)
            selected_path = str(st.selectbox("Footage", repository_videos, index=default_video, format_func=lambda value: value.name))
        else:
            st.info("No local MP4 files found in the source catalog.")
    elif source_kind == "Upload":
        upload = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
        if upload is not None:
            upload_dir = ROOT / "data/uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            target = upload_dir / f"{uuid.uuid4().hex[:10]}_{Path(upload.name).name}"
            target.write_bytes(upload.getbuffer())
            selected_path = str(target)
    if st.button("Open source", width="stretch", disabled=selected_path is None):
        open_capture(selected_path)
        source_open = st.session_state.capture is not None
    c1, c2 = st.columns(2)
    if c1.button("Pause" if st.session_state.autoplay else "Resume", width="stretch", disabled=not source_open):
        st.session_state.autoplay = not st.session_state.autoplay
    if c2.button("Replay", width="stretch", disabled=not source_open or not isinstance(st.session_state.source, str)):
        open_capture(st.session_state.source)
    c1, c2 = st.columns(2)
    if c1.button("Reset simulation", width="stretch"):
        pipeline.reset()
        st.session_state.service_braking = False
        st.session_state.demo_brake_triggered = False
        st.session_state.demo_tree_reflection = None
        st.session_state.result = None
        st.session_state.frame_id = 0
        st.session_state.history = []
        st.session_state.incidents = []
        st.session_state.snapshots = []
        start_evidence_session()
        st.session_state.playback_stopped_by_braking = False
    if c2.button("Close source", width="stretch", disabled=not source_open):
        st.session_state.capture.release()
        st.session_state.capture = None
        st.session_state.source = None
        st.session_state.autoplay = False
        st.session_state.demo_clip = False
        st.session_state.demo_tree_reflection = None
        source_open = False
    st.divider()
    if st.button("Load YOLO11n + ByteTrack", width="stretch"):
        st.session_state.model_loaded = pipeline.load_models()
        if st.session_state.model_loaded and source_open:
            st.session_state.autoplay = True
    if pipeline.detector.error:
        st.error(pipeline.detector.error)
    st.markdown("**Simulation controls**")
    c1, c2 = st.columns(2)
    if c1.button("Release brake" if st.session_state.get("service_braking", False) else "Service brake", width="stretch", disabled=not source_open):
        st.session_state.service_braking = not st.session_state.service_braking
    if c2.button("Emergency stop", width="stretch", disabled=not source_open):
        st.session_state.service_braking = False
        pipeline.train.emergency_stop()
        event = {
            "incident_id": uuid.uuid4().hex[:12], "session_id": st.session_state.session_id,
            "frame": st.session_state.frame_id, "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": str(st.session_state.source), "category": "Virtual train control", "tracking_id": None,
            "confidence": None, "distance_m": None, "ttc_s": None, "risk": "SIMULATED",
            "braking_decision": "MANUAL_EMERGENCY_BRAKING", "reason": "Operator initiated a virtual emergency stop.",
            "snapshot_path": None, "bbox_json": None,
        }
        st.session_state.incident_store.add(event)
    st.divider()
    st.markdown("**Perception settings**")
    confidence = st.slider("Detector confidence", 0.05, 0.95, float(config["detection"]["confidence_threshold"]), 0.05)
    config["detection"]["confidence_threshold"] = confidence
    pipeline.detector.config["confidence_threshold"] = confidence
    st.session_state.playback_interval = st.slider("Playback refresh (seconds)", 0.05, 1.0, 0.15, 0.05)
    st.session_state.alert_sound_enabled = st.toggle("Enable audio alerts", value=st.session_state.alert_sound_enabled)
    st.session_state.low_light_enabled = st.toggle("Enhance low-light input", value=st.session_state.low_light_enabled)
    if st.session_state.low_light_enabled:
        st.session_state.low_light_brightness = st.slider("Brightness", -60, 100, int(st.session_state.low_light_brightness), 5)
        st.session_state.low_light_contrast = st.slider("Contrast", 0.7, 2.2, float(st.session_state.low_light_contrast), 0.1)
    st.caption("Risk decisions and automatic braking use the configured safety engine. Manual controls affect the virtual train only.")


def advance_frame() -> None:
    capture = st.session_state.capture
    if capture is None:
        return
    ok, frame = capture.read()
    if not ok:
        st.session_state.autoplay = False
        return
    dt_s = 1.0 / st.session_state.source_fps
    if not pipeline.train.brake_active:
        if st.session_state.get("service_braking", False):
            pipeline.train.decelerate(dt_s, emergency=False)
        else:
            pipeline.train.accelerate(dt_s)
    demo_bbox = locate_green_demo_target(frame) if st.session_state.get("demo_clip", False) else None
    st.session_state.demo_tree_reflection = demo_bbox
    newly_triggered_demo = demo_bbox is not None and not st.session_state.demo_brake_triggered
    if newly_triggered_demo:
        pipeline.train.emergency_stop()
        st.session_state.demo_brake_triggered = True
    analysis_frame = frame
    enhancement_ms = 0.0
    if st.session_state.low_light_enabled:
        analysis_frame, enhancement_ms = enhance_low_light(
            frame, st.session_state.low_light_brightness, st.session_state.low_light_contrast
        )
        st.session_state.enhanced_preview = analysis_frame
    else:
        st.session_state.enhanced_preview = None
    result = pipeline.process(analysis_frame, dt_s, auto_brake=True)
    result.frame = frame
    result.latency_ms += enhancement_ms
    st.session_state.result = result
    st.session_state.frame_id += 1
    detections = result.detections
    dominant = result.assessment
    object_names = [f"{d.label} #{d.track_id if d.track_id is not None else 'untracked'}" for d in detections]
    row = {
        "frame": st.session_state.frame_id, "time_s": pipeline.elapsed_s,
        "speed_kmh": pipeline.train.speed_kmh, "objects_detected": len(detections),
        "objects": ", ".join(object_names), "distance_m": dominant.distance_m,
        "ttc_s": dominant.ttc_s, "braking_distance_m": dominant.braking_distance_m,
        "stopping_distance_m": dominant.stopping_distance_m,
        "safety_margin_m": dominant.safety_margin_m, "risk": dominant.risk.value,
        "decision": dominant.decision, "train_state": pipeline.train.state.value,
        "latency_ms": result.latency_ms,
        "fps": min(1000 / result.latency_ms, float(st.session_state.source_fps))
        if pipeline.detector.available and result.latency_ms > 0 and st.session_state.get("source_fps") else None,
        "detection_labels": ", ".join(d.label for d in detections),
        "enhancement_ms": enhancement_ms,
        "demo_cue": demo_bbox is not None,
        "demo_braking": st.session_state.demo_brake_triggered,
    }
    st.session_state.history.append(row)
    logger = st.session_state.logger
    logger.write(st.session_state.frame_id, result, pipeline.train.speed_kmh, pipeline.train.brake_active)
    incident_store: IncidentStore = st.session_state.incident_store
    incident_store.add_performance({
        "session_id": st.session_state.session_id,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": str(st.session_state.source), "frame": st.session_state.frame_id,
        "fps": row["fps"], "latency_ms": result.latency_ms,
        "inference_ms": result.detection_ms, "cpu_percent": psutil.cpu_percent(interval=None),
    })
    for index, detection in enumerate(detections):
        assessment = result.assessments[index] if index < len(result.assessments) else dominant
        center_x = (detection.bbox[0] + detection.bbox[2]) / (2 * max(1, frame.shape[1]))
        center_y = (detection.bbox[1] + detection.bbox[3]) / (2 * max(1, frame.shape[0]))
        detection_time = datetime.now().astimezone().isoformat(timespec="seconds")
        st.session_state.detection_points.append({
            "time_s": pipeline.elapsed_s, "category": detection.label, "x": center_x, "y": center_y,
            "on_track": detection.track_status.value != "OFF_TRACK", "risk": assessment.risk.value,
        })
        incident_store.add_detection({
            "session_id": st.session_state.session_id, "timestamp": detection_time,
            "frame": st.session_state.frame_id, "source": str(st.session_state.source),
            "category": detection.label, "tracking_id": str(detection.track_id) if detection.track_id is not None else None,
            "confidence": detection.confidence, "distance_m": assessment.distance_m,
            "ttc_s": assessment.ttc_s, "risk": assessment.risk.value,
            "track_status": detection.track_status.value, "trajectory": detection.trajectory_status.value,
            "bbox_json": json.dumps({"bbox_px": detection.bbox, "frame_size_px": [frame.shape[1], frame.shape[0]],
                                     "center_normalized": [center_x, center_y],
                                     "corridor_entry_s": detection.corridor_entry_s}),
        })
    if len(st.session_state.detection_points) > 20000:
        del st.session_state.detection_points[:-20000]

    if newly_triggered_demo:
        incident_id = uuid.uuid4().hex[:12]
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        image = render_demo_reflection(frame, demo_bbox, braking=True)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        snapshot_path = None
        snapshot_bytes = None
        if ok:
            snapshot_bytes = encoded.tobytes()
            incident_dir = ROOT / "outputs/incidents"
            incident_dir.mkdir(parents=True, exist_ok=True)
            target_path = incident_dir / f"{incident_id}.jpg"
            target_path.write_bytes(snapshot_bytes)
            snapshot_path = str(target_path)
        demo_event = {
            "incident_id": incident_id, "session_id": st.session_state.session_id,
            "frame": st.session_state.frame_id, "timestamp": timestamp,
            "source": str(st.session_state.source), "category": "Green reflection demo cue",
            "tracking_id": None, "confidence": None, "distance_m": None, "ttc_s": None,
            "risk": "DEMO", "braking_decision": "DEMO_EMERGENCY_BRAKING",
            "reason": "The green pixel cue entered the configured demo region in complex_crash.mp4; virtual emergency braking engaged. This cue is separate from YOLO object detection.",
            "snapshot_path": snapshot_path,
            "bbox_json": json.dumps({"bbox_px": demo_bbox, "frame_size_px": [frame.shape[1], frame.shape[0]], "source": "demo color cue"}),
        }
        incident_store.add(demo_event)
        st.session_state.incidents.append({**demo_event, "event": "Demo emergency braking engaged"})
        st.session_state.new_alert = demo_event
        st.session_state.audio_alert_pending = True
        if snapshot_bytes:
            st.session_state.snapshots.append({"time_s": round(pipeline.elapsed_s, 2), "risk": "DEMO",
                                               "object": "green reflection cue", "image": snapshot_bytes,
                                               "incident_id": incident_id})
        st.toast("DEMO CUE: green reflection target found; virtual emergency braking engaged.", icon="🚨")

    rendered_snapshot = None
    for index, detection in enumerate(detections):
        assessment = result.assessments[index] if index < len(result.assessments) else dominant
        risk = assessment.risk
        key = f"{detection.label}:{detection.track_id}" if detection.track_id is not None else detection.label
        old_risk = st.session_state.last_alert_risk.get(key)
        st.session_state.last_alert_risk[key] = risk.value
        if risk not in {RiskLevel.WARNING, RiskLevel.HIGH, RiskLevel.CRITICAL} or risk.value == old_risk:
            continue
        incident_id = uuid.uuid4().hex[:12]
        event_time = datetime.now().astimezone().isoformat(timespec="seconds")
        rendered_snapshot = rendered_snapshot if rendered_snapshot is not None else pipeline.render(result)
        ok, encoded = cv2.imencode(".jpg", rendered_snapshot, [cv2.IMWRITE_JPEG_QUALITY, 88])
        snapshot_path = None
        snapshot_bytes = None
        if ok:
            snapshot_bytes = encoded.tobytes()
            incident_dir = ROOT / "outputs/incidents"
            incident_dir.mkdir(parents=True, exist_ok=True)
            path = incident_dir / f"{incident_id}.jpg"
            path.write_bytes(snapshot_bytes)
            snapshot_path = str(path)
        event = {
            "incident_id": incident_id, "session_id": st.session_state.session_id,
            "frame": st.session_state.frame_id, "timestamp": event_time,
            "source": str(st.session_state.source), "category": detection.label,
            "tracking_id": str(detection.track_id) if detection.track_id is not None else None,
            "confidence": detection.confidence, "distance_m": assessment.distance_m,
            "ttc_s": assessment.ttc_s, "risk": risk.value,
            "braking_decision": "EMERGENCY_BRAKING" if pipeline.train.brake_active else assessment.decision,
            "reason": assessment.reason, "snapshot_path": snapshot_path,
            "bbox_json": json.dumps({"bbox_px": detection.bbox, "frame_size_px": [frame.shape[1], frame.shape[0]],
                                     "track_status": detection.track_status.value,
                                     "trajectory": detection.trajectory_status.value,
                                     "corridor_entry_s": detection.corridor_entry_s}),
        }
        incident_store.add(event)
        st.session_state.incidents.append({**event, "event": "Emergency braking engaged" if pipeline.train.brake_active else "Safety alert"})
        if snapshot_bytes:
            st.session_state.snapshots.append({"time_s": round(pipeline.elapsed_s, 2), "risk": risk.value,
                                               "object": detection.label, "image": snapshot_bytes, "incident_id": incident_id})
        st.session_state.new_alert = event
        st.session_state.audio_alert_pending = True
        st.toast(f"{risk.value}: {detection.label} — {assessment.reason}", icon="🚨" if risk == RiskLevel.CRITICAL else "⚠️")
    if pipeline.train.brake_active and pipeline.train.speed_kmh <= 0:
        st.session_state.playback_stopped_by_braking = True
        st.session_state.autoplay = False


def manual_corridor_polygon(frame: np.ndarray) -> np.ndarray:
    """Build the configured display-only corridor polygon in source-frame pixels."""
    height, width = frame.shape[:2]
    top_y = int(height * float(st.session_state.multi_roi_horizon) / 100)
    left_top = int(width * float(st.session_state.multi_roi_left_top) / 100)
    right_top = int(width * float(st.session_state.multi_roi_right_top) / 100)
    left_bottom = int(width * float(st.session_state.multi_roi_left_bottom) / 100)
    right_bottom = int(width * float(st.session_state.multi_roi_right_bottom) / 100)
    return np.array([
        [left_top, top_y], [right_top, top_y],
        [right_bottom, height - 1], [left_bottom, height - 1],
    ], dtype=np.int32)


def render_multi_view_ai(
    result, corridor: np.ndarray, *, show_detections: bool, show_boundaries: bool,
    show_trajectories: bool, show_danger: bool,
) -> tuple[np.ndarray, int, int]:
    """Draw UI overlays on an existing pipeline result; never runs another inference."""
    output = result.frame.copy()
    in_zone_count = 0
    crossing_count = 0
    if show_danger:
        layer = output.copy()
        cv2.fillPoly(layer, [corridor], (0, 0, 230))
        output = cv2.addWeighted(layer, 0.12, output, 0.88, 0)
        cv2.polylines(output, [corridor], True, (0, 0, 255), 2, cv2.LINE_AA)
    if show_boundaries:
        cv2.polylines(output, [corridor], True, (0, 230, 80), 3, cv2.LINE_AA)
        top_left, top_right, bottom_right, bottom_left = corridor
        cv2.line(output, tuple(top_left), tuple(bottom_left), (0, 230, 80), 3, cv2.LINE_AA)
        cv2.line(output, tuple(top_right), tuple(bottom_right), (0, 230, 80), 3, cv2.LINE_AA)
        cv2.putText(output, "MANUAL ROI BOUNDARIES", (18, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 230, 80), 2, cv2.LINE_AA)
    for detection in result.detections:
        x1, y1, x2, y2 = detection.bbox
        footpoint = ((x1 + x2) // 2, y2)
        in_zone = cv2.pointPolygonTest(corridor, footpoint, False) >= 0
        in_zone_count += int(in_zone)
        color = (0, 0, 255) if in_zone else (0, 180, 255)
        if show_detections:
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            track_id = f"ID {detection.track_id}" if detection.track_id is not None else "ID unavailable"
            label = f"{detection.label.title()} · {detection.confidence:.0%} · {track_id}"
            cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.56, color, 2, cv2.LINE_AA)
        if in_zone and show_detections:
            cv2.putText(output, "IN MANUAL DANGER ZONE", (x1, min(output.shape[0] - 12, y2 + 22)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        if show_trajectories and len(detection.trajectory) > 1:
            points = np.asarray(detection.trajectory, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(output, [points], False, (255, 190, 30), 2, cv2.LINE_AA)
            previous, current = tuple(detection.trajectory[-2]), tuple(detection.trajectory[-1])
            cv2.arrowedLine(output, previous, current, (255, 190, 30), 2, cv2.LINE_AA, tipLength=0.35)
            was_inside = cv2.pointPolygonTest(corridor, previous, False) >= 0
            crossing_count += int(was_inside != in_zone)
    return output, in_zone_count, crossing_count


def page_multi_view() -> None:
    st.header("Multi-View AI Monitoring")
    st.caption("Selectable synchronized software views of the same selected video frame, not separate physical cameras.")
    source_open = st.session_state.capture is not None and isinstance(st.session_state.source, str)
    play_col, reset_col, speed_col = st.columns([1, 1, 1.25])
    if play_col.button("Pause All" if st.session_state.autoplay else "Play All", disabled=not source_open, width="stretch"):
        st.session_state.autoplay = not st.session_state.autoplay
    if reset_col.button("Reset All", disabled=not source_open, width="stretch"):
        open_capture(st.session_state.source)
    view_mode = st.segmented_control(
        "Screen layout", ["Single", "2 screens", "3 screens"],
        default="3 screens", key="live_view_mode", label_visibility="collapsed",
        width="stretch",
    ) or "3 screens"
    speed_col.select_slider("Playback speed", options=[0.5, 1.0, 1.5, 2.0], key="multi_view_speed",
                            format_func=lambda value: f"{value:g}×")
    st.caption({
        "Single": "Single screen: AI Detection.",
        "2 screens": "Two screens: Original + AI Detection.",
        "3 screens": "Three screens: Original + Enhanced + AI Detection.",
    }[view_mode])

    with st.expander("View and corridor controls", expanded=False):
        control_cols = st.columns(5)
        control_cols[0].toggle("Enhanced view", key="multi_view_enhanced")
        control_cols[1].toggle("Detection overlay", key="multi_view_detection_overlay")
        control_cols[2].toggle("Track boundaries", key="multi_view_boundaries")
        control_cols[3].toggle("Trajectory lines", key="multi_view_trajectories")
        control_cols[4].toggle("Danger zone", key="multi_view_danger_zone")
        brightness_col, contrast_col = st.columns(2)
        brightness_col.slider("Enhanced-view brightness", -60, 100, key="multi_view_brightness", step=5)
        contrast_col.slider("Enhanced-view contrast", 0.7, 2.2, key="multi_view_contrast", step=0.1)
        st.markdown("**Manual corridor / danger-zone polygon**")
        roi_cols = st.columns(5)
        roi_cols[0].slider("Horizon (%)", 10, 85, key="multi_roi_horizon")
        roi_cols[1].slider("Left at horizon (%)", 0, 95, key="multi_roi_left_top")
        roi_cols[2].slider("Right at horizon (%)", 5, 100, key="multi_roi_right_top")
        roi_cols[3].slider("Left at bottom (%)", 0, 95, key="multi_roi_left_bottom")
        roi_cols[4].slider("Right at bottom (%)", 5, 100, key="multi_roi_right_bottom")
        st.caption("The polygon is a manually configurable visual ROI. It does not claim detected rails and does not change pipeline risk or braking decisions.")
        st.caption("Click a panel image to open Streamlit's expanded image view.")

    if st.session_state.multi_roi_left_top >= st.session_state.multi_roi_right_top or st.session_state.multi_roi_left_bottom >= st.session_state.multi_roi_right_bottom:
        st.error("For a valid corridor, set each left boundary value below its matching right boundary value.")

    speed = float(st.session_state.multi_view_speed)
    interval = max(0.04, float(st.session_state.get("playback_interval", 0.15)) / max(0.5, speed))

    @st.fragment(run_every=interval)
    def synchronized_views() -> None:
        if st.session_state.autoplay:
            advance_frame()
        result = st.session_state.get("result") if source_open else None
        frame = result.frame if result is not None else None
        if frame is None:
            panel_indexes = [2] if view_mode == "Single" else [0, 2] if view_mode == "2 screens" else [0, 1, 2]
            panel_cols = st.columns(len(panel_indexes), gap="medium")
            titles = ["CAMERA 01 · ORIGINAL", "CAMERA 02 · ENHANCED", "CAMERA 03 · AI DETECTION"]
            for column, index in zip(panel_cols, panel_indexes):
                with column:
                    with st.container(border=True):
                        st.markdown(f"### {titles[index]}")
                        st.info("Open a video and process a frame to show this synchronized view.")
            return

        roi_valid = (st.session_state.multi_roi_left_top < st.session_state.multi_roi_right_top
                     and st.session_state.multi_roi_left_bottom < st.session_state.multi_roi_right_bottom)
        displayed_frame_id = int(st.session_state.frame_id)
        displayed_timestamp = float(pipeline.elapsed_s)
        corridor = manual_corridor_polygon(frame) if roi_valid else np.empty((0, 2), dtype=np.int32)
        if st.session_state.multi_view_enhanced:
            enhanced, _ = enhance_low_light(frame, st.session_state.multi_view_brightness,
                                            st.session_state.multi_view_contrast)
        else:
            enhanced = frame
        if roi_valid:
            ai_view, in_zone_count, crossing_count = render_multi_view_ai(
                result, corridor,
                show_detections=st.session_state.multi_view_detection_overlay,
                show_boundaries=st.session_state.multi_view_boundaries,
                show_trajectories=st.session_state.multi_view_trajectories,
                show_danger=st.session_state.multi_view_danger_zone,
            )
        else:
            ai_view, in_zone_count, crossing_count = result.frame.copy(), 0, 0
        inference_fps = (min(1000.0 / result.latency_ms, float(st.session_state.source_fps))
                         if pipeline.detector.available and result.latency_ms > 0 else None)
        source_name = Path(str(st.session_state.source)).name if st.session_state.source else "No video source"
        video_fps = float(st.session_state.get("source_fps") or 0)
        panel_images = [frame, enhanced, ai_view]
        panel_titles = ["CAMERA 01 · ORIGINAL", "CAMERA 02 · ENHANCED", "CAMERA 03 · AI DETECTION"]
        panel_status = ["SOURCE OPEN" if source_open else "STANDBY",
                        "ENHANCEMENT ON" if st.session_state.multi_view_enhanced else "ORIGINAL PASSTHROUGH",
                        "YOLO11n READY" if pipeline.detector.available else "MODEL NOT LOADED"]
        panel_indexes = [2] if view_mode == "Single" else [0, 2] if view_mode == "2 screens" else [0, 1, 2]
        panel_cols = st.columns(len(panel_indexes), gap="medium")
        for column, index in zip(panel_cols, panel_indexes):
            title, image, status = panel_titles[index], panel_images[index], panel_status[index]
            with column:
                with st.container(border=True):
                    st.markdown(f"### {title}")
                    if index == 2 and not pipeline.detector.available:
                        st.warning(status)
                    elif index == 2 and result.detections:
                        st.success(status)
                    else:
                        st.info(status)
                    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width="stretch")
                    fps_label = f"{inference_fps:.1f}" if index == 2 and inference_fps is not None else f"{video_fps:.1f}" if index < 2 and video_fps > 0 else "N/A"
                    st.caption(f"{source_name} · frame {displayed_frame_id} · {displayed_timestamp:.2f}s · FPS {fps_label}")
                    if index == 2:
                        if pipeline.detector.available:
                            st.caption(f"{len(result.detections)} detections · {in_zone_count} inside manual ROI · {crossing_count} tracked boundary crossings")
                        else:
                            st.caption("Detection values unavailable until YOLO11n is loaded.")
        st.caption(f"One playback controller and one inference result feed all visible panels. Enhanced preview is view-only. Current pipeline corridor: {result.segmentation_method}; the displayed polygon is manual and does not alter safety decisions.")

    synchronized_views()


@st.fragment(run_every=st.session_state.get("playback_interval", 0.15))
def playback() -> None:
    source_open = st.session_state.capture is not None
    if st.session_state.autoplay:
        advance_frame()
    result = st.session_state.get("result")
    alert_risk = result.assessment.risk.value if result is not None else "SAFE"
    if st.session_state.get("demo_clip") and st.session_state.get("demo_brake_triggered"):
        alert_risk = "DEMO TRAIN STOPPED" if pipeline.train.speed_kmh <= 0 else "DEMO BRAKING"
    elif pipeline.train.brake_active:
        alert_risk = "EMERGENCY BRAKING"
    alert_tone = "alert" if alert_risk in {"HIGH", "CRITICAL", "DEMO BRAKING", "DEMO TRAIN STOPPED", "EMERGENCY BRAKING"} else "warn" if alert_risk in {"WARNING", "CAUTION"} else "ok"
    st.markdown('<div class="statusbar">', unsafe_allow_html=True)
    badge("SYSTEM", "ONLINE", "ok")
    badge("VIDEO SOURCE", "OPEN" if st.session_state.capture is not None else "STANDBY", "ok" if st.session_state.capture is not None else "warn")
    badge("AI MODEL", "YOLO11n READY" if pipeline.detector.available else "NOT LOADED", "ok" if pipeline.detector.available else "warn")
    badge("ALERT", alert_risk, alert_tone)
    st.markdown('</div>', unsafe_allow_html=True)
    left, right = st.columns([1.8, 1])
    with left:
        st.markdown('<div class="panel-title">📹 Video Feed <span class="eyebrow">LIVE PLAYBACK</span></div>', unsafe_allow_html=True)
        view_mode = st.segmented_control(
            "Screen layout", ["Single", "2 screens", "3 screens"],
            default="3 screens", key="live_view_mode", label_visibility="collapsed",
            width="stretch",
        )
        view_mode = view_mode or "3 screens"
        lower_view_count = {"Single": 0, "2 screens": 1, "3 screens": 2}[view_mode]
        st.caption({
            "Single": "One large AI detection view.",
            "2 screens": "Large AI detection view with the original video below.",
            "3 screens": "Large AI detection view with original and enhanced video below.",
        }[view_mode])
        if result is not None:
            caption = f"Frame {st.session_state.frame_id} · source time {pipeline.elapsed_s:.2f} s · green region = monitored corridor"
            if st.session_state.get("demo_clip"):
                caption += " · green ray is a clip-specific demo cue, not a YOLO detection"

            raw_view = result.frame.copy()
            enhanced_view, _ = enhance_low_light(
                raw_view,
                st.session_state.low_light_brightness,
                st.session_state.low_light_contrast,
            )
            ai_view = pipeline.render(result)
            if st.session_state.get("demo_clip"):
                ai_view = render_demo_reflection(
                    ai_view, st.session_state.get("demo_tree_reflection"),
                    st.session_state.get("demo_brake_triggered", False),
                )
            with st.container(border=True):
                st.markdown("### CAMERA 03 · AI DETECTION — PRIMARY VIEW")
                st.image(cv2.cvtColor(ai_view, cv2.COLOR_BGR2RGB), width="stretch")
                st.caption("YOLO11n + ByteTrack overlay · same live inference")
            lower_views = [
                ("CAMERA 01 · ORIGINAL", raw_view, "Raw video · no AI overlays"),
                ("CAMERA 02 · ENHANCED", enhanced_view, "Brightness and contrast adjusted · same frame"),
            ][:lower_view_count]
            if lower_views:
                view_columns = st.columns(len(lower_views), gap="medium")
                for view_column, (title, image, description) in zip(view_columns, lower_views):
                    with view_column:
                        with st.container(border=True):
                            st.markdown(f"#### {title}")
                            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width="stretch")
                            st.caption(description)
            st.caption(caption)
            if result.detections:
                st.dataframe(pd.DataFrame([{
                    "Track ID": d.track_id if d.track_id is not None else "—", "Object": d.label,
                    "Confidence": f"{d.confidence:.0%}", "Corridor": d.track_status.value,
                    "Temporal": d.temporal_status.value, "Distance (est.)": f"{d.estimated_distance_m:.1f} m" if d.estimated_distance_m is not None else "N/A",
                    "Motion": d.trajectory_status.value,
                    "Corridor entry": f"~{d.corridor_entry_s:.1f} s" if d.corridor_entry_s is not None else "No projected entry",
                } for d in result.detections]), hide_index=True, width="stretch")
            else:
                st.info("No objects passed YOLO's confidence and class filters in this frame. The separate green reflection demo cue may still trigger virtual braking on complex_crash.mp4.")
        else:
            with st.container(border=True):
                st.markdown("### CAMERA 03 · AI DETECTION — PRIMARY VIEW")
                st.info("Select a video, load YOLO11n, then resume playback or process a frame.")
            if lower_view_count:
                lower_titles = ["CAMERA 01 · ORIGINAL", "CAMERA 02 · ENHANCED"][:lower_view_count]
                for view_column, title in zip(st.columns(len(lower_titles), gap="medium"), lower_titles):
                    with view_column:
                        with st.container(border=True):
                            st.markdown(f"#### {title}")
                            st.info("The selected video frame will appear here after processing.")
        if result is not None and st.session_state.alert_sound_enabled and st.session_state.get("audio_alert_pending", False):
            st.caption("New alert sound · playback is user controlled by the browser.")
            st.audio(make_alert_tone(), format="audio/wav")
            st.session_state.audio_alert_pending = False
    with right:
        st.markdown('<div class="panel-title">🚆 Train Status</div>', unsafe_allow_html=True)
        speed = pipeline.train.speed_kmh
        stopping = TrainPhysics.stopping_metrics(speed, float(config["train"]["emergency_brake_mps2"]), float(config["train"]["reaction_time_s"]), result.assessment.distance_m if result else None)
        a, b = st.columns(2)
        a.metric("Speed", f"{speed:.1f} km/h")
        b.metric("Train state", pipeline.train.state.value.replace("_", " "))
        a, b = st.columns(2)
        a.metric("Acceleration", f"{pipeline.train.acceleration_mps2:.2f} m/s²")
        b.metric("Braking", "EMERGENCY" if pipeline.train.brake_active else "SERVICE" if pipeline.train.acceleration_mps2 < 0 else "OFF")
        st.metric("Simulated stopping distance", f"{stopping.stopping_distance_m:.1f} m")
        st.caption("Virtual train dynamics are simulated. They are not measured from video and do not control railway equipment.")
        if st.session_state.get("demo_clip") and st.session_state.get("demo_brake_triggered"):
            st.warning("DEMO BRAKE: a green reflection cue engaged the virtual emergency brake. This cue is not a YOLO tree detection; its distance and TTC are unavailable.")

        st.markdown('<div class="panel-title">🛡️ Safety Analysis</div>', unsafe_allow_html=True)
        if result is None:
            st.info("Safety estimates appear after the first analyzed frame.")
        else:
            assessment = result.assessment
            risk_color = RISK_COLORS.get(assessment.risk.value, "#93a5b7")
            st.markdown(f'<div style="padding:12px 14px;border:1px solid {risk_color};border-radius:10px;background:{risk_color}18;color:{risk_color};font-weight:800;letter-spacing:.08em">● {assessment.risk.value} · {assessment.decision}</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            a.metric("Obstacle distance", f"{assessment.distance_m:.1f} m" if assessment.distance_m is not None else "N/A")
            b.metric("Estimated TTC", f"{assessment.ttc_s:.1f} s" if assessment.ttc_s is not None else "N/A")
            a, b = st.columns(2)
            a.metric("Braking distance", f"{assessment.braking_distance_m:.1f} m" if assessment.braking_distance_m is not None else "N/A")
            b.metric("Safety margin", f"{assessment.safety_margin_m:+.1f} m" if assessment.safety_margin_m is not None else "N/A")
            st.caption(assessment.reason)
            if st.session_state.get("demo_clip") and st.session_state.get("demo_brake_triggered"):
                st.error("Clip demo cue active: the virtual train is braking because the green target heuristic fired. YOLO risk, distance, and TTC remain the independent model assessment.")
        if result:
            st.markdown('<div class="eyebrow">SYSTEM DIAGNOSTICS</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.metric("YOLO11n", "READY" if pipeline.detector.available else "OFFLINE")
            c2.metric("ByteTrack", "ACTIVE" if pipeline.detector.available else "STANDBY")
            c1.metric("Inference", f"{result.detection_ms:.1f} ms")
            c2.metric("CPU", f"{psutil.cpu_percent(interval=None):.0f}%")
            pipeline_fps = (min(1000 / result.latency_ms, float(st.session_state.source_fps))
                            if pipeline.detector.available and result.latency_ms > 0 and st.session_state.get("source_fps") else None)
            c1.metric("Pipeline", f"{pipeline_fps:.1f} FPS" if pipeline_fps is not None else "N/A")
            c2.metric("Video source", "OPEN" if source_open else "CLOSED")
            st.caption(f"Track region: {result.segmentation_method} · total latency {result.latency_ms:.1f} ms")
            if pipeline.detector.error:
                st.warning(pipeline.detector.error)
    if st.session_state.get("playback_stopped_by_braking"):
        st.warning("The virtual train has stopped under emergency braking. Video playback is paused.")
    if st.button("Process next frame", type="primary", width="stretch", disabled=not source_open):
        st.session_state.autoplay = False
        advance_frame()
    if st.session_state.history:
        st.divider()
        st.markdown('<div class="panel-title">📊 Detection Analytics</div>', unsafe_allow_html=True)
        history = pd.DataFrame(st.session_state.history)
        a, b, c = st.columns(3)
        a.metric("Frames analyzed", len(history))
        b.metric("Objects in latest frame", int(history.iloc[-1]["objects_detected"]))
        c.metric("Mean pipeline", f"{history["fps"].dropna().mean():.1f} FPS" if history["fps"].notna().any() else "N/A")
        chart_tab, risk_tab, frequency_tab = st.tabs(["Performance", "Risk distribution", "Object frequency"])
        with chart_tab:
            st.line_chart(history.set_index("time_s")[["fps", "latency_ms"]], height=220)
        with risk_tab:
            risk_counts = history["risk"].value_counts().reindex(["SAFE", "LOW", "CAUTION", "WARNING", "HIGH", "CRITICAL"], fill_value=0)
            st.bar_chart(risk_counts, height=220)
        with frequency_tab:
            labels = [label.strip() for value in history["detection_labels"] for label in value.split(",") if label.strip()]
            if labels:
                st.bar_chart(pd.Series(labels).value_counts().rename("detections"), height=220)
            else:
                st.info("No objects detected in this session yet.")

        st.markdown('<div class="panel-title">🧾 Incident Timeline</div>', unsafe_allow_html=True)
        if st.session_state.incidents:
            incident_frame = pd.DataFrame(st.session_state.incidents)
            sort_column = "timestamp" if "timestamp" in incident_frame.columns else "time_s"
            st.dataframe(incident_frame.sort_values(sort_column, ascending=False), hide_index=True, width="stretch")
        else:
            st.caption("No warning, critical, or braking events recorded in this session.")
        if st.session_state.snapshots:
            with st.expander(f"Incident snapshots ({len(st.session_state.snapshots)})"):
                for index, snap in enumerate(reversed(st.session_state.snapshots)):
                    st.image(snap["image"], caption=f"{snap['time_s']:.2f}s · {snap['risk']} · {snap['object']}", width=480)
                    st.download_button("Download snapshot", snap["image"], file_name=f"incident_{index+1}.jpg", mime="image/jpeg", key=f"snapshot_{index}")
        with st.expander("Detection history"):
            st.dataframe(history.tail(100), width="stretch", hide_index=True)
        csv_bytes = history.to_csv(index=False).encode("utf-8")
        c1, c2 = st.columns(2)
        c1.download_button("Export session CSV", csv_bytes, file_name=f"railsafe_{st.session_state.session_id}.csv", mime="text/csv")
        c2.download_button("Generate safety report PDF", pdf_report(history), file_name=f"railsafe_{st.session_state.session_id}_report.pdf", mime="application/pdf")
        log_path = st.session_state.logger.path
        if log_path.exists():
            st.download_button("Export detailed detection log", log_path.read_bytes(), file_name=f"railsafe_{st.session_state.session_id}_detections.csv", mime="text/csv")
    st.caption("Monocular distance and TTC are estimates from configured assumptions. TrackGuard is a research prototype and must not be used for operational railway decisions.")


navigation = st.radio(
    "Navigation",
    ["Live Monitoring", "Incident Management", "Safety Analytics", "Multi-View Monitoring", "Railway Digital Twin",
     "AI Safety Assistant", "Reports & Diagnostics"],
    horizontal=True, label_visibility="collapsed", key="main_navigation",
)
if navigation != "Live Monitoring":
    result_for_status = st.session_state.get("result")
    current_risk = result_for_status.assessment.risk.value if result_for_status is not None else "SAFE"
    if st.session_state.get("demo_clip") and st.session_state.get("demo_brake_triggered"):
        current_risk = "DEMO TRAIN STOPPED" if pipeline.train.speed_kmh <= 0 else "DEMO BRAKING"
    elif pipeline.train.brake_active:
        current_risk = "EMERGENCY BRAKING"
    tone = "alert" if current_risk in {"HIGH", "CRITICAL", "DEMO BRAKING", "DEMO TRAIN STOPPED", "EMERGENCY BRAKING"} else "warn" if current_risk in {"WARNING", "CAUTION"} else "ok"
    st.markdown('<div class="statusbar">', unsafe_allow_html=True)
    badge("SYSTEM", "ONLINE", "ok")
    badge("VIDEO SOURCE", "OPEN" if st.session_state.capture is not None else "STANDBY", "ok" if st.session_state.capture is not None else "warn")
    badge("AI MODEL", "YOLO11n READY" if pipeline.detector.available else "NOT LOADED", "ok" if pipeline.detector.available else "warn")
    badge("ALERT", current_risk, tone)
    st.markdown('</div>', unsafe_allow_html=True)

store: IncidentStore = st.session_state.incident_store
if navigation == "Live Monitoring":
    playback()
elif navigation == "Incident Management":
    page_incidents(store)
elif navigation == "Safety Analytics":
    page_analytics(store)
elif navigation == "Multi-View Monitoring":
    page_multi_view()
elif navigation == "Railway Digital Twin":
    page_digital_twin(st.session_state.get("result"))
elif navigation == "AI Safety Assistant":
    page_assistant(st.session_state.get("result"))
else:
    page_reports(store)
