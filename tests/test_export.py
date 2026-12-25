"""Tests for the burned-in video export: path escaping + real FFmpeg burn.

The burn test builds a tiny test video with FFmpeg and burns a real .srt
into it, then checks the output with ffprobe. Needs ffmpeg/ffprobe on PATH
(they are a requirement of the app itself).
"""

import json
import subprocess
from pathlib import Path

import pytest

from app.processing import (
    burn_subtitles,
    escape_subtitles_path,
    probe_duration,
)


def test_escape_subtitles_path_windows():
    # Drive-letter colon is escaped; backslashes become forward slashes.
    assert escape_subtitles_path(
        r"C:\Users\yeykh\movie-subtitle-studio\data\outputs\abc123.srt"
    ) == "C\\:/Users/yeykh/movie-subtitle-studio/data/outputs/abc123.srt"


def test_escape_subtitles_path_windows_path_with_spaces():
    assert escape_subtitles_path(
        r"D:\My Movies\Studio Files\job 1.srt"
    ) == "D\\:/My Movies/Studio Files/job 1.srt"


def test_escape_subtitles_path_posix_unchanged():
    assert escape_subtitles_path("/home/jeff/studio/abc123.srt") == (
        "/home/jeff/studio/abc123.srt"
    )


def test_escape_subtitles_path_quote_and_comma():
    assert escape_subtitles_path("/tmp/o'clock, part 1.srt") == (
        r"/tmp/o\'clock\, part 1.srt"
    )


def test_burn_rejects_bad_resolution(tmp_path):
    with pytest.raises(ValueError, match="resolution"):
        burn_subtitles(tmp_path / "in.mp4", tmp_path / "in.srt",
                       tmp_path / "out.mp4", resolution="4k")


def test_burn_rejects_missing_files(tmp_path):
    srt = tmp_path / "sub.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi.\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not found"):
        burn_subtitles(tmp_path / "missing.mp4", srt, tmp_path / "out.mp4")


def _make_source_video(path: Path, width=1280, height=720, seconds=3) -> Path:
    """A deliberately chunky source: 720p test pattern, high quality."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i",
        f"testsrc2=size={width}x{height}:rate=15:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
        "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-500:]
    return path


def _write_srt(path: Path) -> Path:
    path.write_text(
        "1\n00:00:00,000 --> 00:00:01,500\nHello from the test.\n"
        "\n"
        "2\n00:00:01,500 --> 00:00:03,000\nSecond line here.\n",
        encoding="utf-8",
    )
    return path


def _probe(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-500:]
    return json.loads(proc.stdout)


@pytest.fixture()
def clip(tmp_path):
    """A 3s 720p source video + srt, in a directory with a space in its name."""
    work = tmp_path / "dir with spaces"
    src = _make_source_video(work / "source video.mp4")
    srt = _write_srt(work / "subs.srt")
    return src, srt, work


def test_probe_duration(clip):
    src, _srt, _work = clip
    assert abs(probe_duration(src) - 3.0) < 0.2


def test_burn_480p_smaller_and_valid(clip):
    src, srt, work = clip
    out = work / "export_480p.mp4"
    progress = []
    burn_subtitles(src, srt, out, resolution="480p",
                   progress_cb=lambda f, s: progress.append(f))
    assert out.exists()
    assert progress and progress[-1] == 1.0
    assert out.stat().st_size < src.stat().st_size
    info = _probe(out)
    stream = info["streams"][0]
    assert stream["codec_name"] == "h264"
    assert stream["width"] == 854 and stream["height"] == 480
    assert abs(float(info["format"]["duration"]) - 3.0) < 0.5


def test_burn_720p_resolution(clip):
    src, srt, work = clip
    out = work / "export_720p.mp4"
    burn_subtitles(src, srt, out, resolution="720p")
    info = _probe(out)
    stream = info["streams"][0]
    assert stream["width"] == 1280 and stream["height"] == 720
    assert abs(float(info["format"]["duration"]) - 3.0) < 0.5


def test_burn_original_keeps_resolution(clip):
    src, srt, work = clip
    out = work / "export_original.mp4"
    burn_subtitles(src, srt, out, resolution="original")
    info = _probe(out)
    stream = info["streams"][0]
    assert stream["width"] == 1280 and stream["height"] == 720
    # Compressed (crf 28) even at the original size.
    assert out.stat().st_size < src.stat().st_size
