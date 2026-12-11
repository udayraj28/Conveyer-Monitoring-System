"""Streamlit dashboard. Rendering only: all processing runs in ``PipelineWorker``'s thread.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import copy
import logging
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.calibration.homography import CalibrationError
from src.config_loader import DEFAULT_CONFIG_PATH, PROJECT_ROOT, ConfigError, build_config, load_raw_config
from src.detection.detector import Detector, DetectorError
from src.belt.roi_manager import ROIError
from src.worker import PipelineWorker, Snapshot
from utils.logger import setup_logging

setup_logging(PROJECT_ROOT / "outputs" / "logs")
logger = logging.getLogger("app")

st.set_page_config(page_title="Conveyor Monitor", page_icon=None, layout="wide")

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
DIRECTIONS = {"From config.yaml": None, "Right (+x)": [1.0, 0.0], "Left (-x)": [-1.0, 0.0],
              "Down (+y)": [0.0, 1.0], "Up (-y)": [0.0, -1.0]}
STATUS_COLOURS = {"MOVING": "#2e9e5b", "STOPPED": "#d64545", "INSUFFICIENT DATA": "#d98e04"}


@st.cache_resource(show_spinner="Loading detector weights...")
def load_detector(model_path: str, device: str) -> Detector:
    """Cached so restarting a run does not reload the model."""
    return Detector(Path(model_path), device)


def parse_points(text: str, label: str) -> list[list[float]]:
    """Parse lines of ``x, y`` into a list of pairs; raises ValueError with a helpful message."""
    points = []
    for n, line in enumerate(filter(str.strip, text.splitlines()), 1):
        parts = [p for p in line.replace(";", ",").replace(" ", ",").split(",") if p]
        if len(parts) != 2:
            raise ValueError(f"{label}, line {n}: expected 'x, y' (got '{line.strip()}')")
        try:
            points.append([float(parts[0]), float(parts[1])])
        except ValueError:
            raise ValueError(f"{label}, line {n}: '{line.strip()}' is not numeric") from None
    return points


def points_to_text(points: list | tuple | None) -> str:
    return "\n".join(f"{p[0]:g}, {p[1]:g}" for p in points) if points else ""


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("worker", None)
ss.setdefault("csv_bytes", None)
ss.setdefault("csv_name", None)
ss.setdefault("last_status", "idle")

try:
    base_raw = load_raw_config(DEFAULT_CONFIG_PATH)
except ConfigError as exc:
    st.error(str(exc))
    st.stop()

worker: PipelineWorker | None = ss.worker
active = worker is not None and worker.alive

# ----------------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------------
sb = st.sidebar
sb.header("Input")
videos_dir = PROJECT_ROOT / "videos"
video_files = sorted(p.name for p in videos_dir.glob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
if video_files:
    default_video = Path(str(base_raw["video_path"])).name
    video_name = sb.selectbox("Input video (videos/)", video_files,
                              index=video_files.index(default_video) if default_video in video_files else 0)
else:
    video_name = None
    sb.warning("No videos found. Put an .mp4/.avi file in the videos/ folder (see videos/README.md).")

sb.header("Detection")
model_path = sb.text_input("Model weights path", str(base_raw["model_path"]),
                           help="Relative to the project folder. 'models/yolo11n.pt' is downloaded "
                                "automatically if missing. Use your own .pt for custom classes.")
device = sb.selectbox("Device", ["auto", "cpu", "cuda:0"], index=["auto", "cpu", "cuda:0"].index(
    base_raw["device"]) if base_raw["device"] in ("auto", "cpu", "cuda:0") else 0)
confidence = sb.slider("Detection confidence", 0.05, 0.95, float(base_raw["confidence_threshold"]), 0.05)

class_options: dict[str, int] = {}
model_error = None
model_abs = Path(model_path) if Path(model_path).is_absolute() else PROJECT_ROOT / model_path
if model_abs.is_file() or model_abs.name.startswith(("yolo11", "yolov8", "yolo12")):
    try:
        names = load_detector(str(model_abs), device).class_names
        class_options = {f"{i}: {n}": i for i, n in sorted(names.items())}
    except DetectorError as exc:
        model_error = str(exc)
else:
    model_error = f"Model weights not found: {model_abs}"
if model_error:
    sb.error(model_error)
default_ids = base_raw.get("allowed_class_ids") or []
chosen_classes = sb.multiselect(
    "Class filter (empty = all classes)", list(class_options),
    default=[k for k, v in class_options.items() if v in default_ids],
    help="COCO weights have no 'cardboard box' class. Pick only classes the model really knows.")

sb.header("Counting line")
line = base_raw["counting_line"]
lp1, lp2 = (line["p1"], line["p2"]) if line.get("normalized", True) else ([0.5, 0.0], [0.5, 1.0])
c1, c2 = sb.columns(2)
x1 = c1.slider("Start x", 0.0, 1.0, float(lp1[0]), 0.01)
y1 = c2.slider("Start y", 0.0, 1.0, float(lp1[1]), 0.01)
x2 = c1.slider("End x", 0.0, 1.0, float(lp2[0]), 0.01)
y2 = c2.slider("End y", 0.0, 1.0, float(lp2[1]), 0.01)
direction = sb.selectbox("Counting direction", ["any", "positive", "negative"],
                         index=["any", "positive", "negative"].index(base_raw["counting_direction"]),
                         help="Line is drawn start -> end; positive = crossing towards the side "
                              "(dy, -dx) points to. For a top->bottom vertical line, positive = left->right.")

sb.header("Belt ROI")
roi_cfg = base_raw["belt_roi"]
roi_default = roi_cfg.get("polygon") or (
    [[roi_cfg["rect"][0], roi_cfg["rect"][1]], [roi_cfg["rect"][2], roi_cfg["rect"][1]],
     [roi_cfg["rect"][2], roi_cfg["rect"][3]], [roi_cfg["rect"][0], roi_cfg["rect"][3]]]
    if roi_cfg.get("rect") else [])
roi_text = sb.text_area("ROI polygon (normalised x, y per line)",
                        points_to_text(roi_default) if roi_cfg.get("normalized", True) else "",
                        height=120, help="3+ corner points, values 0..1. Cover belt surface only.")
motion_choice = sb.selectbox("Belt travel direction", list(DIRECTIONS))

sb.header("Calibration (for m/s)")
use_calibration = sb.checkbox("Use homography calibration",
                              value=base_raw.get("calibration_image_points") is not None)
img_pts_text = sb.text_area("Image points (pixels, x, y per line)",
                            points_to_text(base_raw.get("calibration_image_points")), height=100,
                            disabled=not use_calibration)
wld_pts_text = sb.text_area("World points (metres, same order)",
                            points_to_text(base_raw.get("calibration_world_points")), height=100,
                            disabled=not use_calibration)
speed_unit = sb.selectbox("Speed display unit", ["px/s", "m/s"],
                          index=["px/s", "m/s"].index(base_raw["speed_unit"]),
                          help="m/s needs valid calibration; nothing is estimated without it.")

sb.header("Output")
save_video = sb.checkbox("Save annotated video", value=bool(base_raw["annotated_video_enabled"]))
log_csv = sb.checkbox("Write CSV report", value=bool(base_raw["csv_logging_enabled"]))
realtime = sb.checkbox("Real-time playback pacing", value=False,
                       help="Off = process as fast as possible. On = limit to the source FPS.")

sb.header("Run")
b1, b2 = sb.columns(2)
start = b1.button("Start", type="primary", width="stretch", disabled=video_name is None)
pause = b2.button("Pause", width="stretch", disabled=not active)
b3, b4 = sb.columns(2)
resume = b3.button("Resume", width="stretch", disabled=not active)
restart = b4.button("Restart", width="stretch", disabled=not active)
stop = sb.button("Stop", width="stretch", disabled=not active)
export = sb.button("Export CSV", width="stretch", disabled=worker is None)

# ----------------------------------------------------------------------------
# Command handling
# ----------------------------------------------------------------------------
if start:
    raw = copy.deepcopy(base_raw)
    try:
        raw["video_path"], raw["video_source"] = str(videos_dir / str(video_name)), "file"
        raw["model_path"], raw["device"] = model_path, device
        raw["confidence_threshold"] = confidence
        raw["allowed_class_ids"] = [class_options[c] for c in chosen_classes] or None
        raw["counting_line"] = {"p1": [x1, y1], "p2": [x2, y2], "normalized": True}
        raw["counting_direction"] = direction
        raw["belt_roi"] = {"polygon": parse_points(roi_text, "Belt ROI"), "normalized": True}
        if DIRECTIONS[motion_choice] is not None:
            raw["belt_motion_direction"] = DIRECTIONS[motion_choice]
        if use_calibration:
            raw["calibration_image_points"] = parse_points(img_pts_text, "Image points")
            raw["calibration_world_points"] = parse_points(wld_pts_text, "World points")
        else:
            raw["calibration_image_points"] = raw["calibration_world_points"] = None
        raw["speed_unit"] = speed_unit
        raw["annotated_video_enabled"], raw["csv_logging_enabled"] = save_video, log_csv
        config = build_config(raw, PROJECT_ROOT)
        detector = load_detector(str(config.model_path), config.device)
        detector.confidence, detector.iou, detector.imgsz = (
            config.confidence_threshold, config.iou_threshold, config.imgsz)
        detector.allowed_class_ids = list(config.allowed_class_ids) if config.allowed_class_ids else None
    except (ConfigError, ValueError, DetectorError, CalibrationError, ROIError) as exc:
        st.error(f"Cannot start:\n\n{exc}")
    else:
        if worker is not None:
            worker.stop()
        ss.worker = worker = PipelineWorker(config, detector, realtime)
        ss.csv_bytes = None
        worker.start()
        active = True
elif worker is not None:
    if pause:
        worker.send("pause")
    if resume:
        worker.send("resume")
    if restart:
        worker.send("restart")
        ss.csv_bytes = None
    if stop:
        worker.stop()
        ss.worker = worker = None
        active = False
    if export and worker is not None:
        worker.send("flush")
        time.sleep(0.3)
        path = worker.csv_path
        if path and path.is_file():
            ss.csv_bytes, ss.csv_name = path.read_bytes(), path.name
        else:
            st.warning("No CSV report exists yet (is 'Write CSV report' enabled?).")

if ss.csv_bytes:
    sb.download_button("Download CSV", ss.csv_bytes, file_name=ss.csv_name, mime="text/csv",
                       width="stretch")

# ----------------------------------------------------------------------------
# Main view
# ----------------------------------------------------------------------------
st.title("Conveyor Belt Monitor")


def line_chart(fig: go.Figure, title: str, y_title: str) -> go.Figure:
    fig.update_layout(title=title, margin=dict(l=10, r=10, t=40, b=10), height=300,
                      xaxis_title="Video time (s)", yaxis_title=y_title,
                      legend=dict(orientation="h", y=-0.3))
    return fig


def render_live() -> None:
    """Draws the latest snapshot. Called repeatedly by the fragment timer; never processes frames."""
    w: PipelineWorker | None = ss.worker
    snap: Snapshot = w.snapshot() if w is not None else Snapshot()
    if snap.status != ss.last_status:                  # status changed: re-run app so the timer updates
        ss.last_status = snap.status
        if snap.status in ("finished", "error", "idle"):
            st.rerun()
    if snap.status == "error":
        st.error(f"Processing failed: {snap.error}")

    m = st.columns(5)
    m[0].metric("Total objects passed", snap.total_count)
    m[1].metric("Currently tracked", snap.tracked_now)
    m[2].metric("Belt speed", "--" if snap.belt_value is None else
                (f"{snap.belt_value:.3f} m/s" if snap.unit == "m/s" else f"{snap.belt_value:.1f} px/s"))
    colour = STATUS_COLOURS.get(snap.belt_status, "#888")
    m[3].markdown(f"<div style='font-size:0.85rem;opacity:.7'>Belt status</div>"
                  f"<div style='font-size:1.6rem;font-weight:600;color:{colour}'>{snap.belt_status}</div>",
                  unsafe_allow_html=True)
    m[4].metric("Processing FPS", f"{snap.fps:.1f}")

    progress = (snap.frame_index + 1) / snap.total_frames if snap.total_frames > 0 else 0.0
    st.progress(min(max(progress, 0.0), 1.0),
                text=f"{snap.status.upper()}  |  frame {snap.frame_index}  |  video time {snap.timestamp:.2f} s")

    left, right = st.columns([3, 2])
    with left:
        if snap.frame_rgb is not None:
            st.image(snap.frame_rgb, channels="RGB", width="stretch")
        else:
            st.info("Choose a video in the sidebar and press Start." if snap.status == "idle"
                    else "Loading model and video...")
    with right:
        st.subheader("Tracked objects")
        if snap.object_rows:
            st.dataframe(pd.DataFrame(snap.object_rows), hide_index=True, width="stretch")
        else:
            st.caption("No objects currently tracked.")
        if snap.belt_status == "INSUFFICIENT DATA" and snap.belt_reason:
            st.caption(f"Belt measurement unavailable: {snap.belt_reason}")
        if snap.recent_events:
            st.subheader("Recent crossings")
            st.code("\n".join(snap.recent_events), language=None)
        if snap.csv_path:
            st.caption(f"CSV: {snap.csv_path}")
        if snap.video_path:
            st.caption(f"Annotated video: {snap.video_path}")

    c1, c2, c3 = st.columns(3)
    obj = pd.DataFrame(snap.object_history, columns=["t", "id", "v"])
    fig = go.Figure()
    for tid in list(obj["id"].unique())[-8:]:           # 8 most recent tracks keep the legend readable
        part = obj[obj["id"] == tid]
        fig.add_trace(go.Scatter(x=part["t"], y=part["v"], mode="lines", name=f"ID {tid}"))
    c1.plotly_chart(line_chart(fig, "Object speed", snap.unit), width="stretch")

    belt = pd.DataFrame(snap.belt_history, columns=["t", "v"])
    fig = go.Figure(go.Scatter(x=belt["t"], y=belt["v"], mode="lines", connectgaps=False,
                               name="Belt", line=dict(color="#2a6fdb")))
    c2.plotly_chart(line_chart(fig, "Belt speed (gaps = insufficient data)", snap.unit),
                    width="stretch")

    cnt = pd.DataFrame(snap.count_history, columns=["t", "n"])
    fig = go.Figure(go.Scatter(x=cnt["t"], y=cnt["n"], mode="lines", line_shape="hv", name="Count",
                               line=dict(color="#7a4fc9")))
    c3.plotly_chart(line_chart(fig, "Objects counted", "count"), width="stretch")


live = st.fragment(run_every=0.4 if active else None)(render_live)
live()
