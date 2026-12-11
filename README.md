# Conveyor Belt Monitoring System

A video-based prototype that measures three things on a conveyor, from real video frames:

1. **Object count** - unique objects crossing a virtual line.
2. **Individual object speed** - for every tracked object.
3. **Independent belt speed** - from optical flow inside a belt ROI, not from the objects.

Input is a prerecorded MP4/AVI (webcam and RTSP are supported by the code path but **not yet tested**). Detector: any Ultralytics YOLO weights; the shipped config uses a locally copied `yolov8x-oiv7.pt` (Open Images V7, has a `Box` class), and `yolo11n.pt` (COCO) works too. Tracker: ByteTrack. UI: Streamlit.


## 2. Problem statement

Counting and speed monitoring on conveyors is usually done with photo-eyes and encoders. A camera can provide the same signals without touching the line, but a camera sees *pixels*: speeds are in px/s unless the scene is calibrated, objects can be missed or mislabelled by the detector, and belt motion must be separated from object motion.

## 3. Objectives

| Objective | Method | Output unit |
|---|---|---|
| Object counting | YOLO + ByteTrack IDs, signed-distance line crossing with hysteresis, one count per ID | objects |
| Individual object speed | Rolling-window robust regression of box-centre positions vs source time | px/s (m/s only if calibrated) |
| Independent belt speed | Lucas-Kanade flow on features inside the belt ROI, objects masked out | px/s (m/s only if calibrated) |

## 4. Features

- Source-timestamped processing (`frame_index / fps`), so results do not depend on machine speed.
- Configurable model, device (auto CUDA/CPU), thresholds, class filter, line, ROI, calibration (`config.yaml`, validated with per-key error messages).
- Track states (active / lost / confirmed); a track is counted at most once.
- Belt status `MOVING` / `STOPPED` / `INSUFFICIENT DATA`; missing optical flow is never reported as zero.
- Optional planar-homography calibration for m/s.
- CSV report, optional annotated MP4, Streamlit dashboard with live table and charts.
- 85 pytest tests.

## 5. System architecture

```mermaid
flowchart LR
    V[Video input<br/>file / webcam / RTSP] --> CV[OpenCV VideoReader<br/>source timestamps]
    CV --> Y[YOLO11 detector]
    Y --> BT[ByteTrack<br/>persistent IDs]
    BT --> C[Line counting]
    BT --> OS[Object speed<br/>rolling regression]
    CV --> ROI[Belt ROI<br/>minus object boxes]
    BT -. object boxes to exclude .-> ROI
    ROI --> OF[Lucas-Kanade optical flow]
    OF --> BS[Belt speed + status]
    C --> OUT[Dashboard + CSV + annotated video]
    OS --> OUT
    BS --> OUT
```

The object pipeline and belt pipeline share only the frame and the object boxes (used for masking). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 6. Object detection pipeline

`src/detection/detector.py` loads YOLO weights and converts Ultralytics results to `Detection(bbox, confidence, class_id, class_name)`. Settings: `confidence_threshold`, `iou_threshold`, `imgsz`, `device`, `allowed_class_ids`. Empty frames return `[]`.

**Model classes and limitations.**

| Weights | Classes | Box/parcel class? | Notes |
|---|---|---|---|
| `models/yolov8x-oiv7.pt` (default in `config.yaml`) | Open Images V7, 601 classes | **Yes: `Box` = id 62** (also `Container` 130, `Suitcase` 503, `Luggage and bags` 318, `Plastic bag` 394) | Large (131 MB), about 17 FPS on an RTX 5050 Laptop GPU in one run. It also detects boxes in the background clutter. Stock Ultralytics pretrained weights, copied from another folder on the dev machine, not downloaded; check its licence (Ultralytics weights are AGPL-3.0) before commercial use. |
| `models/yolo11n.pt` | COCO, 80 classes | **No** | Auto-downloaded. On `videos/conveyor.mp4` it labelled parcels mostly `suitcase` (28) / `book` (73) and missed many; those are proxies, not parcel detection. Set `allowed_class_ids: [28, 73]` if you use it. |
| Your own `.pt` | whatever it was trained on | depends | Set `model_path` and `allowed_class_ids`. |

`Box` here means what Open Images annotators called a box; it was not trained for your parcels, and accuracy on your site is unmeasured. A PPE-trained RF-DETR found on the dev machine was not used (wrong classes, and the `rfdetr` package is not part of this project).

## 7. ByteTrack and persistent IDs

`src/detection/tracker.py` calls `model.track(frame, persist=True, tracker="bytetrack.yaml")`. ByteTrack associates detections to tracks frame to frame (Kalman prediction + IoU, including low-confidence boxes), so an object keeps its ID. On top, this project records per track: `hits`, `confirmed` (`hits >= min_track_hits`), state `ACTIVE`/`LOST` (kept for `max_lost_seconds`), and a short history. Detections without an ID are ignored, never given an invented one. ByteTrack runs on *all* classes; `allowed_class_ids` is applied afterwards.

## 8. Virtual line crossing

The line is defined by two points. For each active track the signed distance of the box centre to the line is computed. A crossing is committed only when the centre goes from beyond `-hysteresis` to beyond `+hysteresis` (jitter inside the band is ignored) **within the line segment**. Then:

- ID already counted -> ignored.
- Direction not allowed (`counting_direction`) -> ignored, and that ID is never counted later even if it jitters back.
- Track not yet confirmed -> held and counted once confirmed.
- Otherwise `total_count += 1`, ID added to `counted_ids`, timestamp recorded.

Direction: for a line drawn `p1 -> p2` with direction `(dx, dy)`, the *positive* side is where `(dy, -dx)` points (image y points down). For a vertical line drawn top to bottom, positive = left-to-right, negative = right-to-left. The dashboard draws an arrow showing the counted direction.

## 9. Individual object speed

Per track ID, `(timestamp, cx, cy)` of the box centre is stored for matched frames only. Over the last `speed_window_seconds`, a Theil-Sen (median of pairwise slopes, default) or OLS line is fitted to x(t) and y(t); speed is the vector magnitude, lightly smoothed (EMA, `speed_smoothing_alpha`). A speed is **valid** only if the track is confirmed and active, has `speed_min_samples` points spanning at least half the window, and has no gap longer than `speed_stale_seconds`. Otherwise it is reported as unavailable (blank in CSV, `--` on screen), never as 0 or an extrapolation.

## 10. Belt ROI and Lucas-Kanade optical flow

`belt_roi` is a polygon (or `rect`). Each frame, a mask = ROI minus padded boxes of every detected object (including classes you do not count). `cv2.goodFeaturesToTrack` finds corners in the mask and `cv2.calcOpticalFlowPyrLK` tracks them to the next frame. Points are rejected for: LK failure or high error, failed forward-backward check, landing outside the mask, displacement above `max_displacement_px`, or being a statistical outlier (MAD) around the median vector. The measurement is the median displacement along `belt_motion_direction`. Features are re-detected when too few survive or every `reinit_interval_frames`.

## 11. Independent belt speed

`speed = displacement / (t_now - t_prev)` using source timestamps, then the median over `belt_smoothing_window_seconds`. Classification:

| Status | Meaning |
|---|---|
| `MOVING` | smoothed \|speed\| >= `stopped_threshold` (px/s) |
| `STOPPED` | valid observations with \|speed\| < `stopped_threshold` for `stopped_persistence_seconds` |
| `INSUFFICIENT DATA` | no valid flow in the smoothing window (too few features, low texture, bad timestamps), or a stop not yet persisted at start-up. **No speed is shown.** |

Speed is signed along `belt_motion_direction`; a negative value means the belt moves opposite to the configured vector. A belt with no visible texture or reference points cannot be measured reliably; expect `INSUFFICIENT DATA`.

## 12. Pixel-to-world calibration and homography

Pixels are not metres. With no calibration only px/s is available; the program never assumes a ratio and refuses `speed_unit: m/s` without calibration. Provide >= 4 image points (pixels) and the same points on the conveyor plane (metres), in the same order around the quadrilateral. `cv2.findHomography` maps pixels to plane coordinates; positions are transformed *before* fitting velocity, so perspective is handled. Invalid input (fewer than 4 points, duplicates, collinear, NaN, mismatched counts, crossing order, inconsistent plane) raises an error.

**Limitation:** a homography is exact only for points on the calibrated plane. A box centre is above the belt, so it is displaced by parallax and object m/s values are approximate. Belt features lie on the belt plane, so belt m/s is the more trustworthy figure. Calibration accuracy depends on how accurately you measure the reference points. Not verified against a real calibrated scene.

## 13. Technology stack

Python 3.10+, OpenCV, Ultralytics (YOLO11n, ByteTrack), NumPy, SciPy (Theil-Sen), Pandas, PyYAML, Plotly, Streamlit, pytest. Developed on Python 3.12.3, Ultralytics 8.4.105, OpenCV 5.0.0, NumPy 2.5.1, SciPy 1.18.1, Streamlit 1.68.0, torch 2.13.0+cu130 (Linux). Other versions are untested.

## 14. Folder structure

```
.
├── app.py               Streamlit dashboard (rendering only)
├── main.py              Command-line pipeline
├── config.yaml          All parameters
├── requirements.txt  .gitignore  .env
├── models/              Model weights (git-ignored)
├── videos/              Input videos (+ README.md)
├── outputs/
│   ├── annotated/       Annotated MP4s
│   ├── reports/         CSV reports
│   └── logs/            Log files
├── src/
│   ├── config_loader.py        Load + validate config
│   ├── pipeline.py             Per-frame processing core (CLI + dashboard)
│   ├── worker.py               Background thread for the dashboard
│   ├── video/video_reader.py   Frames + source timestamps, pause/restart
│   ├── detection/detector.py   YOLO wrapper
│   ├── detection/tracker.py    ByteTrack + track bookkeeping
│   ├── counting/object_counter.py
│   ├── speed/object_speed.py  velocity_estimator.py  belt_speed.py
│   ├── belt/roi_manager.py  optical_flow.py
│   ├── calibration/homography.py
│   ├── visualization/annotator.py   Overlays + video writer
│   └── reporting/csv_logger.py
├── utils/logger.py  metrics.py
├── tests/               pytest suite
└── docs/                ARCHITECTURE.md, IMPLEMENTATION.md, TESTING.md
```

`pipeline.py` and `worker.py` are additions to the requested layout: both CLI and dashboard need one shared processing loop, and the dashboard needs it off the Streamlit thread.

## 15. Prerequisites

Python 3.10+, `pip`, ~2 GB disk for PyTorch, optional NVIDIA GPU with a matching CUDA PyTorch build. Internet is needed once to install packages and (optionally) download `yolo11n.pt`.

## 16. Python environment setup

```bash
git clone <your-repo-url> conveyor-monitoring-system   # or just cd into the project folder
cd conveyor-monitoring-system
python -m venv .venv
```

Linux/macOS:
```bash
source .venv/bin/activate
```

Windows (PowerShell / cmd):
```bat
.venv\Scripts\activate
```

## 17. Dependency installation

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU, install a CUDA build of PyTorch first (see pytorch.org), then the line above. Check: `python -c "import torch; print(torch.cuda.is_available())"`. `device: auto` uses CUDA when available, otherwise CPU.

*Note from development:* on the dev machine the venv was created with `--system-site-packages` to reuse an existing CUDA PyTorch; a clean venv with the commands above is the documented path.

## 18. Model weights

- **Default:** `model_path: models/yolo11n.pt`. If the file is missing and the name is an official Ultralytics weight (`yolo11n.pt`, ...), it is downloaded into `models/` automatically on first run.
- **Offline:** download `yolo11n.pt` yourself and place it in `models/`.
- **Other weights (e.g. a box detector):** copy your `.pt` to `models/` and set `model_path: models/my_boxes.pt`, then set `allowed_class_ids` to your class IDs (or `null`). Class names are read from the weights. A custom `.pt` must be an Ultralytics YOLO model. Roboflow Universe hosted models are usually inference-API-only; to use one here you need downloadable YOLO weights (for example from a dataset you export and fine-tune yourself) and must check its licence.

## 19. Input videos

Put videos in `videos/` (see [videos/README.md](videos/README.md)). Default: `videos/conveyor.mp4`.

## 20. Configuring config.yaml

Every option is documented inline in [config.yaml](config.yaml). Relative paths resolve against the config file's folder. Unknown keys and bad values stop the program with a list of problems, e.g. `'confidence_threshold' must be <= 1 (got 1.5)`. Excerpt:

```yaml
model_path: models/yolov8x-oiv7.pt
device: auto
confidence_threshold: 0.35
allowed_class_ids: [62]              # 'Box' in yolov8x-oiv7.pt - see section 6
video_path: videos/conveyor.mp4
counting_line: {p1: [0.5, 0.15], p2: [0.5, 0.95], normalized: true}
counting_direction: negative         # any | positive | negative
belt_roi:
  polygon: [[0.02, 0.33], [0.97, 0.50], [0.97, 0.80], [0.02, 0.45]]
  normalized: true
belt_motion_direction: [-1.0, -0.15]
stopped_threshold: 5.0               # px/s
speed_unit: px/s
annotated_video_enabled: false
csv_logging_enabled: true
```

The line, ROI and direction in the shipped config were set by eye for `videos/conveyor.mp4`; **re-do them for any other camera view.**

## 21. Running the command-line pipeline

```bash
python main.py --video videos/conveyor.mp4
python main.py --video videos/conveyor.mp4 --save-video          # also writes annotated MP4
python main.py --video videos/conveyor.mp4 --max-frames 300 --device cpu --conf 0.4
python main.py --video videos/conveyor.mp4 --show                # live window, q to quit
python main.py --help
```

Exit code 0 on success, 2 on configuration, video, model or ROI errors.

## 22. Launching the dashboard

```bash
streamlit run app.py
```

Open the printed URL. Choose a video, adjust settings, press **Start**. Processing runs in a background thread; the page refreshes only a display fragment, so frames are never processed twice by reruns. Sidebar: video, model path, device, confidence, class filter (from the model's class names), counting line, direction, belt ROI, travel direction, calibration, speed unit, output options, Start / Pause / Resume / Restart / Stop, Export CSV. Main area: five top metrics, annotated frame, tracked-object table, three charts (object speed, belt speed with gaps for insufficient data, count).

## 23. Configuring the counting line

Edit `counting_line` (normalised 0-1, or pixels with `normalized: false`) and `counting_direction`; or use the dashboard sliders. Place the line across the belt where objects are separated and fully visible. `counting_hysteresis_px` widens the dead-band against jitter.

## 24. Configuring the belt ROI

Edit `belt_roi.polygon` (3+ points) or `rect: [x1, y1, x2, y2]`, and `belt_motion_direction`. Rules: cover belt surface only (not rails, frame or on-screen text), ideally a stretch with visible texture and as few objects as possible. The green overlay shows the ROI; yellow vectors show tracked features (magnified by `flow_vector_scale`).

## 25. Configuring physical calibration

```yaml
calibration_image_points: [[212, 410], [1068, 405], [1190, 690], [95, 702]]   # pixels (example values)
calibration_world_points: [[0.0, 0.0], [1.2, 0.0], [1.2, 0.8], [0.0, 0.8]]    # metres on the belt plane
speed_unit: m/s
```
Use four markers you can measure on the belt plane. The example numbers above are placeholders, not a calibration of any shipped video.

## 26. Exporting CSV

Written automatically to `outputs/reports/<video>_<timestamp>_measurements.csv` when `csv_logging_enabled: true`. In the dashboard press **Export CSV** to flush it and get a download button. One row per tracked object per frame (one blank-object row if none). Columns: `video_timestamp_s, frame_index, track_id, object_class, object_confidence, object_speed_px_s, object_speed_m_s, object_direction, object_speed_valid, belt_speed_px_s, belt_speed_m_s, belt_status, belt_confidence, object_count, counting_events`. Missing measurements are blank, not 0.

## 27. Saving annotated video

CLI `--save-video`, or `annotated_video_enabled: true`, or the dashboard checkbox. Output: `outputs/annotated/<video>_<timestamp>_annotated.mp4` (mp4v codec).

## 28. Testing

```bash
pytest -v
```
Expected: `85 passed` (about 1-2 s, no GPU/model needed). See [docs/TESTING.md](docs/TESTING.md).

## 29. Evaluation metrics

`utils/metrics.py` provides `counting_error(predicted, ground_truth)` (absolute/relative error vs a manual count) and `speed_error(samples, reference)` (bias, MAE, MAPE vs a known speed), plus the processing-FPS meter. You must supply the ground truth (manual count, encoder or tachometer reading). **No accuracy figures are claimed for this project.**

## 30. Known limitations

- The detector decides what is counted. With COCO weights there is no box class and many parcels are missed; with `yolov8x-oiv7.pt` most parcels are detected but misses, false `Box` detections and box-like background clutter remain possible. Counts are unverified against a manual count.
- IDs can switch or be lost under full occlusion (an object hidden behind another for longer than `max_lost_seconds`, or leaving and re-entering view). An ID switch can double count or miss an object.
- Undetected objects inside the belt ROI contaminate belt-speed estimates (their features move at their own apparent speed, and tall objects have parallax). Only detected objects are masked.
- Belt speed needs visible texture; static clutter inside the ROI biases it towards zero.
- Object speed uses the box centre; box jitter, size changes and partial visibility add noise.
- m/s is only as good as the calibration, and approximate for objects above the belt plane.
- Camera must be fixed; camera motion is not compensated.
- Webcam/RTSP use a wall clock (not a source clock) and are untested. Annotated video is `mp4v` and may not play in browsers.
- Perspective makes belt px/s differ across the ROI (near side faster); the median is reported.

## 31. Troubleshooting

| Symptom | Fix |
|---|---|
| `Video file not found` | Check `video_path` / `--video`; paths are relative to the config folder. |
| `first frame could not be decoded` | Corrupted file or unsupported codec; re-encode with `ffmpeg -i in.mp4 -c:v libx264 out.mp4`. |
| `Model weights not found` | Place the `.pt` in `models/` or fix `model_path`. |
| Weights download fails | Download `yolo11n.pt` manually into `models/`. |
| `Device 'cuda' requested but CUDA is not available` | Falls back to CPU; install a CUDA PyTorch or set `device: cpu`. |
| Count stays 0 | Wrong `counting_direction`/line, `allowed_class_ids` excludes what the model calls your objects, or confidence too high. Try `counting_direction: any` and `allowed_class_ids: null`. |
| Belt `INSUFFICIENT DATA` | ROI has too little texture, is covered by objects, or `min_valid_features` is too high. Move the ROI. |
| Belt speed unstable | Objects inside ROI are undetected; narrow the ROI to a cleaner belt section. |
| `'speed_unit' ... requires calibration` | Provide both calibration point lists or use `px/s`. |
| Dashboard shows no videos | Put a video in `videos/`. |

## 32. Future improvements

Fine-tuned box detector; camera-motion compensation; bottom-centre (contact point) speed anchoring; automatic belt-direction estimation; re-identification to reduce ID switches; live-source testing; per-object-height correction for calibration.

## 33. Example dashboard outputs

Measured on the supplied `videos/conveyor.mp4` (1920x1080, 607 frames, 29.97 FPS), `config.yaml` as shipped (`yolov8x-oiv7.pt`, class `Box`), CUDA GPU (RTX 5050 Laptop), one run:

- Processing speed about 17 FPS (this machine; not a benchmark).
- Count: 9 objects, all `negative` (right-to-left). **Unverified against a manual count**; in a visual check of 9 sampled annotated frames nearly all parcels on the belt had a `Box` detection, but I did not count the true number of parcels crossing.
- Belt speed: `MOVING` in 606 of 607 frames; median about 200 px/s, 10th-90th percentile 103-271 px/s. Optical-flow features mostly landed on bare belt, but the large spread means the instantaneous value is noisy (perspective across the ROI, parcels outside the mask, belt features limited between parcels). **Unverified; do not trust it as a measurement yet.**
- Object speed: median about 140 px/s over valid samples from 25 tracks. This includes static background `Box` detections, which pull the median down; unverified.
- For comparison, the same clip with `yolo11n.pt` and `allowed_class_ids: [28, 73]` gave count 6 and a belt median of about 156 px/s with a similar spread.

Synthetic smoke test (a generated clip, not a real conveyor: textured belt moving at exactly 150 px/s for 5 s then stopped, with a COCO `bus` image riding on it): belt speed 150.00 px/s while moving, `STOPPED` after the persistence time, count 1, object speed 147-152 px/s while moving. This checks the mechanics only.

## 34. Workflow for a new developer

1. Create the venv and install ([16](#16-python-environment-setup), [17](#17-dependency-installation)); run `pytest -v`.
2. Put a clip in `videos/`; run `python main.py --video videos/<clip>.mp4 --save-video --max-frames 200`.
3. Look at the annotated video: is the line across the belt, the ROI on belt only, the direction arrow right?
4. Adjust `config.yaml` (line, ROI, direction, classes); re-run.
5. Try the dashboard (`streamlit run app.py`).
6. For physical units, measure four markers and add calibration.
7. Compare against a manual count / known speed with `utils/metrics.py` before trusting any number.
8. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) before changing algorithms.
