"""Counting logic on synthetic track coordinates (does not validate real-video accuracy)."""
from __future__ import annotations

from collections import deque

import pytest

from src.counting.object_counter import ObjectCounter
from src.detection.tracker import ByteTrackTracker, TrackedObject, TrackState
from src.detection.detector import Detection

# Vertical line at x=100 drawn top -> bottom: positive direction = left -> right.
LINE = ((100.0, 0.0), (100.0, 200.0))


def make_track(tid: int, x: float, y: float = 100.0, confirmed: bool = True,
               state: TrackState = TrackState.ACTIVE) -> TrackedObject:
    return TrackedObject(tid, (x - 10, y - 10, x + 10, y + 10), 0.9, 0, "thing", state,
                         hits=10 if confirmed else 1, confirmed=confirmed, first_seen_t=0.0,
                         last_seen_t=0.0, last_seen_frame=0, history=deque(maxlen=10))


def run_path(counter: ObjectCounter, tid: int, xs: list[float], dt: float = 0.1, **kw):
    events = []
    for i, x in enumerate(xs):
        events += counter.update([make_track(tid, x, **kw)], i * dt, i)
    return events


def test_crossing_increments_count_once():
    c = ObjectCounter(*LINE, direction="any", hysteresis_px=5)
    run_path(c, 1, [60, 80, 95, 105, 120, 140])
    assert c.total_count == 1 and c.counted_ids == {1}
    assert c.recent_events[-1].direction == "positive"


def test_opposite_direction_not_counted_when_filtered():
    c = ObjectCounter(*LINE, direction="positive", hysteresis_px=5)
    events = run_path(c, 2, [140, 120, 105, 95, 80, 60])   # right -> left = negative
    assert c.total_count == 0
    assert [e.reason for e in events] == ["wrong_direction"]


def test_wrong_direction_then_jitter_back_is_still_not_counted():
    c = ObjectCounter(*LINE, direction="positive", hysteresis_px=5)
    run_path(c, 3, [140, 110, 90, 70, 90, 110, 130])  # leaves negatively, then comes back
    assert c.total_count == 0


def test_same_track_id_is_never_counted_twice():
    c = ObjectCounter(*LINE, direction="any", hysteresis_px=5)
    run_path(c, 4, [60, 90, 110, 140, 110, 90, 60, 90, 110, 140])  # crosses several times
    assert c.total_count == 1
    assert sum(e.counted for e in c.recent_events) == 1


def test_two_different_tracks_both_counted():
    c = ObjectCounter(*LINE, direction="any", hysteresis_px=5)
    run_path(c, 5, [60, 90, 110, 140])
    run_path(c, 6, [60, 90, 110, 140])
    assert c.total_count == 2


def test_jitter_inside_hysteresis_band_is_ignored():
    c = ObjectCounter(*LINE, direction="any", hysteresis_px=10)
    run_path(c, 7, [80, 95, 105, 96, 104, 97, 85])  # never leaves +-10 px band except back where it began
    assert c.total_count == 0


def test_direction_negative_counts_right_to_left_only():
    c = ObjectCounter(*LINE, direction="negative", hysteresis_px=5)
    run_path(c, 8, [140, 110, 90, 60])
    run_path(c, 9, [60, 90, 110, 140])
    assert c.counted_ids == {8}


def test_crossing_outside_segment_is_ignored():
    c = ObjectCounter((100, 50), (100, 150), direction="any", hysteresis_px=5)
    run_path(c, 10, [60, 90, 110, 140], y=10.0)   # passes the infinite line far above the segment
    assert c.total_count == 0


def test_unconfirmed_track_counted_only_after_confirmation():
    c = ObjectCounter(*LINE, direction="any", hysteresis_px=5)
    for i, x in enumerate([60, 90, 110, 140]):
        c.update([make_track(11, x, confirmed=False)], i * 0.1, i)
    assert c.total_count == 0
    c.update([make_track(11, 150, confirmed=True)], 0.5, 5)
    assert c.total_count == 1


def test_lost_tracks_do_not_move_the_counter():
    c = ObjectCounter(*LINE, direction="any", hysteresis_px=5)
    c.update([make_track(12, 60)], 0.0, 0)
    c.update([make_track(12, 140, state=TrackState.LOST)], 0.1, 1)
    assert c.total_count == 0


def test_reset_clears_state():
    c = ObjectCounter(*LINE, hysteresis_px=5)
    run_path(c, 13, [60, 90, 110, 140])
    c.reset()
    assert c.total_count == 0 and not c.counted_ids and not c.recent_events


def test_invalid_arguments():
    with pytest.raises(ValueError):
        ObjectCounter((1, 1), (1, 1))
    with pytest.raises(ValueError):
        ObjectCounter(*LINE, direction="sideways")


def test_tracker_bookkeeping_confirmed_lost_removed():
    tr = ByteTrackTracker(None, min_hits=3, max_lost_seconds=0.5)
    det = lambda x: Detection((x, 0, x + 10, 10), 0.8, 0, "thing", track_id=1)
    r = tr.ingest([det(0)], 0.0, 0)
    assert not r.active[0].confirmed
    tr.ingest([det(1)], 0.1, 1)
    r = tr.ingest([det(2)], 0.2, 2)
    assert r.active[0].confirmed
    r = tr.ingest([], 0.3, 3)                      # missed detection: lost, not removed
    assert not r.active and r.lost[0].track_id == 1 and r.lost[0].confirmed
    r = tr.ingest([det(4)], 0.4, 4)                # re-associated with the SAME id
    assert r.active[0].track_id == 1 and r.active[0].hits == 4
    tr.ingest([], 0.5, 5)
    r = tr.ingest([], 1.2, 6)
    assert r.removed_ids == [1] and not r.lost
    # detections without a track id are ignored, never given an invented id
    assert not tr.ingest([Detection((0, 0, 1, 1), 0.9, 0, "thing")], 1.3, 7).active


def test_other_class_boxes_are_passed_through_for_belt_masking():
    tr = ByteTrackTracker(None, min_hits=1)
    r = tr.ingest([Detection((0, 0, 10, 10), 0.9, 28, "suitcase", track_id=1)], 0.0, 0,
                  other_boxes=[(50, 50, 80, 80)])
    assert len(r.active) == 1 and r.other_boxes == [(50, 50, 80, 80)]
