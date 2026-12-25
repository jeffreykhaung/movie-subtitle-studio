"""Audio extraction (FFmpeg) + transcription/translation (faster-whisper).

Runs on CPU with int8 compute so it works on a plain Windows PC with no GPU.

Note: we decode the WAV ourselves and hand faster-whisper a float32
numpy array instead of a file path. faster-whisper 1.1.1 decodes file
paths with ``av.open(..., metadata_errors="ignore")``, which newer PyAV
releases no longer accept — passing an array avoids that entirely.
"""

from __future__ import annotations

import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np

_MODEL_CACHE: dict[str, object] = {}
_MODEL_LOCK = threading.Lock()

# Whisper model sizes offered in the UI. tiny ~75MB, base ~150MB, small ~500MB,
# medium ~1.5GB, large ~3GB.
MODEL_SIZES = ("tiny", "base", "small", "medium", "large")

# Export resolutions offered in the UI for burned-in video downloads.
EXPORT_RESOLUTIONS = ("480p", "720p", "original")


def extract_audio(input_path: Path, output_path: Path) -> Path:
    """Extract the audio track to 16 kHz mono WAV with FFmpeg.

    Works for both video files (audio track is taken, video discarded) and
    audio-only files (converted). Raises RuntimeError if FFmpeg fails.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",            # drop video
        "-ac",
        "1",              # mono
        "-ar",
        "16000",          # 16 kHz, what Whisper expects
        "-f",
        "wav",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-5:]
        raise RuntimeError(
            "FFmpeg failed to extract audio: " + " | ".join(tail)
        )
    return output_path


def load_audio_array(wav_path: Path) -> np.ndarray:
    """Load a 16 kHz mono WAV (as produced by extract_audio) as float32 samples."""
    with wave.open(str(wav_path), "rb") as w:
        n_channels = w.getnchannels()
        rate = w.getframerate()
        width = w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if rate != 16000:
        raise RuntimeError(f"Expected 16 kHz audio, got {rate} Hz.")
    if width != 2:
        raise RuntimeError(f"Expected 16-bit audio, got {width * 8}-bit.")
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32)


def _load_model(model_size: str):
    """Load (and cache) a faster-whisper model. Thread-safe."""
    from faster_whisper import WhisperModel

    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(model_size)
        if model is None:
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            _MODEL_CACHE[model_size] = model
        return model


def transcribe_file(
    audio_path: Path,
    model_size: str = "base",
    progress_cb=None,
) -> tuple[list[dict], str, float]:
    """Transcribe + translate an audio file to English.

    Uses Whisper's ``translate`` task: it auto-detects the source language
    and outputs English text, with word-level timing grouped into segments.

    Returns (segments, detected_language, duration_seconds), where each
    segment is {"start": float, "end": float, "text": str}.

    ``progress_cb`` is called as progress_cb(fraction, stage) with fraction
    in [0, 1] while segments stream in.
    """
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Unknown model size: {model_size!r}")

    model = _load_model(model_size)
    if progress_cb is not None:
        progress_cb(0.05, "transcribing")

    # Pass raw samples, not a path: faster-whisper's built-in file decoding
    # (av.open with metadata_errors=...) breaks on newer PyAV releases.
    audio = load_audio_array(audio_path)
    segments_iter, info = model.transcribe(
        audio,
        task="translate",
        beam_size=5,
        vad_filter=True,
    )
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    language = getattr(info, "language", "unknown") or "unknown"

    segments: list[dict] = []
    for seg in segments_iter:
        segments.append(
            {"start": round(float(seg.start), 3), "end": round(float(seg.end), 3), "text": seg.text.strip()}
        )
        if progress_cb is not None and duration > 0:
            progress_cb(
                min(0.99, max(0.0, float(seg.end) / duration)), "transcribing"
            )

    if progress_cb is not None:
        progress_cb(1.0, "transcribing")
    return segments, language, duration


def escape_subtitles_path(path) -> str:
    """Escape a file path for FFmpeg's ``subtitles`` filter.

    Filter arguments are split on unescaped ``:`` and ``,``, so a Windows
    path such as ``C:\\Users\\...\\file.srt`` must have its drive-letter
    colon escaped and its backslashes converted to forward slashes
    (``C\\:/Users/.../file.srt``). Single quotes are escaped too, so the
    path stays intact inside the filter's quoted filename.
    """
    p = str(path).replace("\\", "/")
    p = p.replace("'", r"\'")
    p = p.replace(":", r"\:")
    p = p.replace(",", r"\,")
    return p


def probe_duration(path: Path) -> float:
    """Return a media file's duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        raise RuntimeError("ffprobe failed: " + " | ".join(tail))
    try:
        return float(proc.stdout.strip())
    except ValueError:
        raise RuntimeError(f"ffprobe returned no duration for {path}") from None


def burn_subtitles(
    input_path: Path,
    srt_path: Path,
    output_path: Path,
    resolution: str = "720p",
    progress_cb=None,
    duration: float | None = None,
) -> Path:
    """Burn subtitles into a video and compress it to a smaller .mp4.

    The original video's subtitles are rendered onto the picture
    (hardsubs, via FFmpeg's ``subtitles`` filter), the video is scaled to
    the requested resolution and re-encoded H.264 (crf 28, fast preset),
    and the audio is re-encoded to AAC 128k so any source container works.

    ``progress_cb`` is called as progress_cb(fraction, stage) with fraction
    in [0, 1] while FFmpeg runs. ``duration`` (seconds) is used as the
    progress denominator; when omitted it is probed from the input file.
    """
    if resolution not in EXPORT_RESOLUTIONS:
        raise ValueError(f"Unknown export resolution: {resolution!r}")
    input_path = Path(input_path)
    srt_path = Path(srt_path)
    output_path = Path(output_path)
    if not input_path.exists():
        raise RuntimeError(f"Video file not found: {input_path}")
    if not srt_path.exists():
        raise RuntimeError(f"Subtitle file not found: {srt_path}")
    if duration is None or duration <= 0:
        duration = probe_duration(input_path)

    filters = []
    if resolution == "480p":
        filters.append("scale=-2:480")
    elif resolution == "720p":
        filters.append("scale=-2:720")
    # "original" keeps the source resolution: no scale filter.
    filters.append(f"subtitles='{escape_subtitles_path(srt_path)}'")

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-vf",
        ",".join(filters),
        "-c:v",
        "libx264",
        "-crf",
        "28",
        "-preset",
        "fast",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_path),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stderr_lines: list[str] = []

    def _drain_stderr() -> None:
        try:
            for line in proc.stderr:
                stderr_lines.append(line)
        except Exception:
            pass

    drain_thread = threading.Thread(target=_drain_stderr, daemon=True)
    drain_thread.start()
    started = time.monotonic()
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line.startswith("out_time_ms="):
                try:
                    ms = int(line.split("=", 1)[1])
                except ValueError:
                    continue
                if progress_cb is not None and duration > 0:
                    progress_cb(
                        min(0.99, max(0.0, ms / 1000.0 / duration)),
                        "burning subtitles",
                    )
            if time.monotonic() - started > 6 * 3600:
                proc.kill()
                raise RuntimeError("Video export timed out after 6 hours.")
        proc.wait()
        drain_thread.join(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
    if proc.returncode != 0:
        tail = "".join(stderr_lines).strip().splitlines()[-5:]
        raise RuntimeError("FFmpeg failed to export video: " + " | ".join(tail))
    if progress_cb is not None:
        progress_cb(1.0, "burning subtitles")
    return output_path
