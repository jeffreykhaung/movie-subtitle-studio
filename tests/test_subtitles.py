"""Tests for SRT/VTT formatting and timestamp math."""

from app.subtitles import (
    format_timestamp,
    format_timestamp_vtt,
    normalise_segments,
    segments_to_srt,
    segments_to_vtt,
)


def test_format_timestamp_zero():
    assert format_timestamp(0) == "00:00:00,000"


def test_format_timestamp_minutes():
    assert format_timestamp(61.5) == "00:01:01,500"


def test_format_timestamp_hours():
    assert format_timestamp(3661.234) == "01:01:01,234"


def test_format_timestamp_rounding_carries():
    # 59.9995s rounds up to exactly 1 minute.
    assert format_timestamp(59.9995) == "00:01:00,000"


def test_format_timestamp_negative_clamped():
    assert format_timestamp(-2.5) == "00:00:00,000"


def test_format_timestamp_vtt_uses_dot():
    assert format_timestamp_vtt(61.5) == "00:01:01.500"


def test_segments_to_srt_basic():
    segs = [
        {"start": 0.0, "end": 2.5, "text": "Hello world."},
        {"start": 3.0, "end": 5.25, "text": "Second line."},
    ]
    expected = (
        "1\n00:00:00,000 --> 00:00:02,500\nHello world.\n"
        "\n"
        "2\n00:00:03,000 --> 00:00:05,250\nSecond line.\n"
    )
    assert segments_to_srt(segs) == expected


def test_segments_to_srt_skips_empty_text():
    segs = [
        {"start": 0.0, "end": 1.0, "text": "  "},
        {"start": 1.0, "end": 2.0, "text": "Kept."},
    ]
    out = segments_to_srt(segs)
    assert out.startswith("1\n00:00:01,000 --> 00:00:02,000\nKept.\n")
    assert "00:00:00,000" not in out


def test_segments_to_vtt_header_and_format():
    segs = [{"start": 0.5, "end": 1.75, "text": "Hello."}]
    out = segments_to_vtt(segs)
    assert out.startswith("WEBVTT\n\n")
    assert "00:00:00.500 --> 00:00:01.750\nHello." in out


def test_segments_to_vtt_empty():
    assert segments_to_vtt([]) == "WEBVTT\n"


def test_normalise_segments_clamps_and_fixes_span():
    raw = [
        {"start": -1.0, "end": 2.0, "text": "  padded  "},
        {"start": 5.0, "end": 5.0, "text": "zero span"},
        {"start": 7.0, "end": 8.0, "text": "   "},
    ]
    out = normalise_segments(raw)
    assert out == [
        {"start": 0.0, "end": 2.0, "text": "padded"},
        {"start": 5.0, "end": 5.1, "text": "zero span"},
    ]


def test_normalise_segments_rounds():
    out = normalise_segments([{"start": 1.23456, "end": 2.34567, "text": "x"}])
    assert out == [{"start": 1.235, "end": 2.346, "text": "x"}]
