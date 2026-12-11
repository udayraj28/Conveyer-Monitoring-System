# Implementation notes

## Timestamps
File input: `t = frame_index / fps` (fps from the container; invalid fps is an error). Wall-clock time is never used for files, so speeds are independent of processing speed or frame drops caused by slow inference (every frame is processed, none skipped). Live sources (webcam/RTSP, untested) use a monotonic clock from `open()`.

## Detection and tracking
`model.track(frame, persist=True, tracker=...)` is called with `classes=None`; classes outside `allowed_class_ids` are split off afterwards into `other_boxes` for belt masking. `ByteTrackTracker.reset()` resets the existing ByteTrack instances in place. (An earlier version dropped `model.predictor`, which made Ultralytics register its callbacks twice and run the tracker twice per frame after a restart; counts fell from 6 to 3 on the test video. Fixed and re-checked: 6, 6, 6 after two restarts and with a reused detector.)

Track bookkeeping: `hits` counts matched frames; `confirmed = hits >= min_track_hits`; unmatched tracks become `LOST` and are removed after `max_lost_seconds`. ByteTrack itself only returns matched tracks.

## Counting
Signed distance `sd = (p - p1) . n`, `n = (dy, -dx)/|d|`. Per track the *committed side* only changes when `|sd| > hysteresis`. A side change is a crossing; it must happen with the projection onto the line within `[-2%, 102%]` of the segment. First wrong-direction crossing puts the ID in a rejected set. Crossings by unconfirmed tracks are held and counted on confirmation (using the crossing time). Per-track state is pruned after 60 s unseen; `counted_ids` is kept.

## Object speed
Window of `(t, cx, cy)` for ACTIVE frames. Gap > `speed_stale_seconds` clears the window. Estimation needs confirmed track, `speed_min_samples`, time span >= 50% of the window. `fit_velocity` fits x(t), y(t) with Theil-Sen (`scipy.stats.theilslopes`) or OLS. Velocity components are EMA-smoothed with `alpha`. Direction label: dominant axis (right/left/down/up) or `stationary` below `stopped_threshold`. With calibration, window points are transformed to the plane and fitted again (`speed_m_s`).

## Belt optical flow
Per frame pair: mask -> (previous points tracked with pyramidal LK) -> keep if status ok, error < `max_lk_error`, forward-backward error < `fb_max_error_px`, endpoint inside mask, |d| <= `max_displacement_px` -> MAD outlier rejection around the median vector, tolerance `max(k * 1.4826 * MAD, outlier_min_tolerance_px)` -> require >= `min_valid_features` inliers and inlier ratio >= `min_inlier_ratio`. Result: median of `d . direction`. Confidence = inlier_ratio * min(1, inliers / (2 * min_valid_features)). Re-detection when survivors < `reinit_min_points` or every `reinit_interval_frames`; a fresh set replaces survivors only if it is at least as large. Blank ROI -> `low_texture_no_features`.

## Belt speed and status
`speed = displacement / dt`, `dt` from source timestamps (rejects dt <= 0 or > 1 s). Median over `belt_smoothing_window_seconds`. If the window holds no valid sample -> `INSUFFICIENT DATA`, speed `None`. `|speed| >= stopped_threshold` -> `MOVING`; below it, the time spent continuously below is tracked and `STOPPED` is reported after `stopped_persistence_seconds`; until then the previous status is kept (at start-up: `INSUFFICIENT DATA`). The threshold is always in px/s, regardless of display unit. The median window lags real changes by up to about half its length.

## Calibration
`Homography` validates (>= 4 pairs, finite, no duplicates, no collinear triples for 4 points, convex consistent ordering for 4 points, no points across the horizon, reprojection RMSE <= 5% of world extent for > 4 points), then `cv2.findHomography(method=0)`. For the belt, per-feature displacement is computed in world coordinates and projected on the local world direction of the belt at the ROI centroid.

## Design decisions
- One shared `MonitoringPipeline` for CLI and UI, so behaviour is identical.
- Missing data is represented as `None`/blank/`INSUFFICIENT DATA`, never zero.
- Config validation collects all errors; unknown keys are errors (typos).
- Plotly (not matplotlib) for interactive charts; matplotlib is not required.
- Theil-Sen default for resilience to box jitter.

## Observed on real video (not generalisable)
See README section 33. The default model was switched from COCO `yolo11n.pt` to `yolov8x-oiv7.pt` (class `Box`) after COCO missed most parcels. In particular: the class filter originally also decided what was masked from the belt; this was a bug and was changed after inspection of annotated frames showed belt features landing on undetected parcels.
