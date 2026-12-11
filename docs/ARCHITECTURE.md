# Architecture

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `config_loader.py` | Load `config.yaml`, merge defaults, validate, typed `AppConfig` | `calibration.homography` (to validate calibration) |
| `video/video_reader.py` | Decode frames, source timestamps, pause/resume/restart, errors | OpenCV |
| `detection/detector.py` | Load YOLO weights, device selection, parse results | Ultralytics |
| `detection/tracker.py` | ByteTrack via `model.track(persist=True)`; active/lost/confirmed bookkeeping | detector |
| `counting/object_counter.py` | Line crossing, hysteresis, once-per-ID counting | tracker types |
| `speed/velocity_estimator.py` | Theil-Sen / OLS velocity fit | NumPy, SciPy |
| `speed/object_speed.py` | Per-ID position windows -> speed, validity | tracker types, velocity_estimator, homography |
| `belt/roi_manager.py` | ROI polygon, object-exclusion masks | OpenCV |
| `belt/optical_flow.py` | Feature detection + LK tracking, outlier rejection | roi_manager, homography, config types |
| `speed/belt_speed.py` | Flow displacement -> px/s, smoothing, status | optical_flow result type |
| `calibration/homography.py` | Plane homography, validation, physical velocity | velocity_estimator |
| `visualization/annotator.py` | Overlays, video writer | measurement types |
| `reporting/csv_logger.py` | Streaming CSV | measurement types |
| `pipeline.py` | Orchestrates one frame through everything | all of the above |
| `worker.py` | Runs the pipeline in a thread, publishes snapshots | pipeline |
| `main.py` / `app.py` | CLI / Streamlit front ends | pipeline / worker |

## Data flow (per frame, once)

```
VideoReader.read() -> Frame(index, timestamp = index/fps, image)
  ├─ ByteTrackTracker.update(image)           (YOLO + ByteTrack, all classes)
  │     -> TrackingResult(active, lost, other_boxes)
  │     ├─ ObjectCounter.update(active)       -> CrossingEvents, total_count
  │     └─ ObjectSpeedEstimator.update(active)-> {id: ObjectSpeed}
  └─ BeltOpticalFlow.update(image, boxes = active + lost + other_boxes)
        -> FlowResult -> BeltSpeedEstimator.update(flow, timestamp) -> BeltMeasurement
Annotator.draw -> AnnotatedVideoWriter ; CsvReportLogger.log_frame ; FrameResult
```

## Object pipeline vs belt pipeline

They are independent. The object pipeline never reads belt measurements; the belt pipeline never reads object *speeds* or counts. The only coupling is one-way: object **boxes** are passed to the belt pipeline to be masked out. Every detection is masked, including classes outside `allowed_class_ids`, which only decide what is counted and speed-measured.

## Dashboard threading

`app.py` only renders. `PipelineWorker` owns a `MonitoringPipeline` in a daemon thread and processes each frame once. The UI sends commands (`pause`, `resume`, `restart`, `flush`, `stop`) through a queue and polls `snapshot()` from an `st.fragment(run_every=0.4)`, so Streamlit reruns never re-process frames. The detector is cached with `st.cache_resource` so Restart/Start does not reload weights. The worker exits after 15 minutes idle.

## Dependencies

Runtime: numpy, scipy, opencv, ultralytics (torch), pyyaml, pandas, plotly, streamlit. Test: pytest. `ultralytics` is imported lazily so unit tests run without a model.
