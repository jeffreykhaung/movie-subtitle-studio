"""Subtitle formatting: SRT / WebVTT generation and timestamp math."""

from __future__ import annotations


def format_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp: HH:MM:SS,mmm.

    Rounds to the nearest millisecond and carries overflow correctly,
    e.g. 59.9995 -> 00:01:00,000.
    """
    total_ms = int(round(float(seconds) * 1000))
    if total_ms < 0:
        total_ms = 0
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    """Format seconds as a WebVTT timestamp: HH:MM:SS.mmm."""
    return format_timestamp(seconds).replace(",", ".")


def segments_to_srt(segments: list[dict]) -> str:
    """Render a list of {start, end, text} dicts as an SRT document.

    Indices are sequential over the emitted blocks, so empty-text
    segments are skipped without leaving gaps in the numbering.
    """
    blocks: list[str] = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        blocks.append(
            f"{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}\n"
            f"{text}\n"
        )
    return "\n".join(
        f"{i}\n{block}" for i, block in enumerate(blocks, start=1)
    )


def segments_to_vtt(segments: list[dict]) -> str:
    """Render a list of {start, end, text} dicts as a WebVTT document."""
    lines = ["WEBVTT", ""]
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        lines.append(
            f"{format_timestamp_vtt(seg['start'])} --> {format_timestamp_vtt(seg['end'])}"
        )
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def normalise_segments(raw: list[dict]) -> list[dict]:
    """Coerce raw segment dicts to clean {start, end, text} floats/strings.

    Drops empty-text segments, clamps negative starts to 0, and ensures
    end > start (minimum 0.1s span) so players never choke on bad timing.
    """
    out: list[dict] = []
    for seg in raw:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = max(0.0, float(seg.get("start", 0.0)))
        end = float(seg.get("end", start))
        if end <= start:
            end = start + 0.1
        out.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    return out
