# Testing

Run: `pytest -v` (85 tests, about 1-2 s, no GPU or model weights needed).

**Scope:** unit tests use synthetic coordinates, generated images and generated videos. They verify the logic, **not** accuracy on real conveyor footage. Real-video behaviour was only checked manually (README section 33) and is unverified against ground truth.

| Area | Test (file) | What it checks |
|---|---|---|
| Unique counting | `test_counter.py::test_crossing_increments_count_once`, `test_two_different_tracks_both_counted` | One crossing = +1; two IDs = 2 |
| Duplicate prevention | `test_same_track_id_is_never_counted_twice`, `test_jitter_inside_hysteresis_band_is_ignored` | Re-crossing does not recount; dead-band ignores jitter |
| Direction | `test_opposite_direction_not_counted_when_filtered`, `test_wrong_direction_then_jitter_back_is_still_not_counted`, `test_direction_negative_counts_right_to_left_only` | Filtered directions never count |
| Other counting | confirmation hold, lost tracks, segment ends, reset, bad arguments, tracker confirmed/lost/removed, other-class boxes | See file |
| Object speed | `test_object_speed.py` | Known velocity recovered (Theil-Sen and OLS), direction labels, outlier resistance, too few samples -> invalid, unconfirmed/lost -> invalid, stale gap discarded, stationary, smoothing, m/s with calibration, no m/s without |
| Belt speed | `test_belt_speed.py::test_speed_from_known_displacement`, `..._source_timestamps...`, `..._metric_speed...` | 3 px per 1/30 s = 90 px/s; uses timestamps |
| Stopped belt | `test_zero_movement_with_valid_observations_is_stopped`, `test_stop_needs_persistence...` | STOPPED only with valid zero motion persisting |
| Insufficient optical flow | `test_missing_optical_flow_is_insufficient_data_never_zero`, `test_moving_belt_then_flow_lost...`, `test_optical_flow_blank_belt_is_invalid` | No flow -> INSUFFICIENT DATA, speed `None` |
| Optical flow | known 2 px shift recovered; excluded fast object ignored; ROI validation | Synthetic texture |
| Calibration | `test_calibration.py` | Exact conversion, round trip, perspective map recovered, physical velocity, invalid inputs rejected |
| Configuration | `test_config.py` | Each invalid value names its key; all errors reported together; m/s without calibration rejected; RTSP URL; missing/malformed file |
| Video end / invalid video | `test_video_reader.py` | All frames with timestamps `i/fps`, then `None` and state `ENDED`; pause/resume/restart; missing file, directory, corrupt file, truncated file |

## Manual checks performed (not automated)
- Synthetic clip generated with a known belt speed (150 px/s, then stopped): belt 150.00 px/s, STOPPED after persistence, count 1.
- Real `videos/conveyor.mp4` through `main.py`, annotated video inspected visually; Streamlit started and the dashboard script exercised with Streamlit's `AppTest`; worker pause/resume/restart/flush exercised.
- Restart determinism: 6 / 6 / 6 counts across runs and restarts after the tracker-reset fix.

## Not tested
Webcam and RTSP input, Windows/macOS, CPU-only inference timing, calibration against a real measured scene, browser rendering of the dashboard, counting/speed accuracy against ground truth.
