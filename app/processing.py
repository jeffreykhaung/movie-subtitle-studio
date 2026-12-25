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
import wave
from pathlib import Path

import numpy as np

_MODEL_CACHE: dict[str, object] = {}
_MODEL_LOCK = threading.Lock()

# Whisper model sizes offered in the UI. tiny ~75MB, base ~150MB, small ~500MB,
# medium ~1.5GB, large ~3GB.
MODEL_SIZES = ("tiny", "base", "small", "medium", "large")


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
