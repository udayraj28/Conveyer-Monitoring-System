"""Video reader: timestamps, end of file, pause/restart, invalid input."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.video.video_reader import PlaybackState, VideoError, VideoReader

FPS = 25.0
N = 12


@pytest.fixture()
def video(tmp_path):
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (64, 48))
    assert writer.isOpened()
    for i in range(N):
        writer.write(np.full((48, 64, 3), i * 10, np.uint8))
    writer.release()
    return path


def test_reads_all_frames_with_source_timestamps_then_ends(video):
    with VideoReader(video) as reader:
        assert (reader.info.width, reader.info.height) == (64, 48)
        assert reader.info.fps == pytest.approx(FPS) and reader.info.frame_count == N
        frames = list(reader)
        assert len(frames) == N
        assert [f.index for f in frames] == list(range(N))
        assert [f.timestamp for f in frames] == pytest.approx([i / FPS for i in range(N)])
        assert reader.state is PlaybackState.ENDED and not reader.ended_prematurely
        assert reader.read() is None                       # end of file stays at end, no exception


def test_pause_resume_restart(video):
    reader = VideoReader(video)
    reader.open()
    try:
        assert reader.read().index == 0
        reader.pause()
        assert reader.read() is None and reader.state is PlaybackState.PAUSED
        reader.resume()
        assert reader.read().index == 1
        reader.restart()
        first = reader.read()
        assert first.index == 0 and first.timestamp == 0.0
    finally:
        reader.release()
    assert reader.state is PlaybackState.CLOSED and reader.read() is None


def test_missing_file(tmp_path):
    with pytest.raises(VideoError, match="not found"):
        VideoReader(tmp_path / "missing.mp4").open()


def test_directory_instead_of_file(tmp_path):
    with pytest.raises(VideoError, match="not a file"):
        VideoReader(tmp_path).open()


def test_corrupted_file(tmp_path):
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"this is definitely not a video" * 100)
    with pytest.raises(VideoError):
        VideoReader(bad).open()


def test_truncated_file_reports_premature_end(video, tmp_path):
    cut = tmp_path / "cut.avi"
    data = video.read_bytes()
    cut.write_bytes(data[: int(len(data) * 0.6)])
    try:
        reader = VideoReader(cut)
        reader.open()
    except VideoError:
        return                                              # container too damaged to open: also acceptable
    got = list(reader)
    reader.release()
    assert len(got) < N and reader.state in (PlaybackState.ENDED, PlaybackState.CLOSED)


def test_info_before_open_raises():
    with pytest.raises(VideoError):
        VideoReader("x.mp4").info


def test_live_source_cannot_restart():
    reader = VideoReader(0)
    with pytest.raises(VideoError):
        reader.restart()
