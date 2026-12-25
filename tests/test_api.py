"""API tests: upload / status / download, with transcription mocked.

The real Whisper run is covered by the manual end-to-end check (see README);
here we stub out the heavy work so the suite stays fast and offline.
"""

import io
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main

FAKE_SEGMENTS = [
    {"start": 0.0, "end": 2.5, "text": "Hello world."},
    {"start": 3.0, "end": 5.0, "text": "Second line here."},
]


@pytest.fixture(autouse=True)
def _isolate_data(tmp_path, monkeypatch):
    """Point uploads/outputs at a temp dir so tests never touch real data."""
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path / "outputs")
    main.jobs.clear()
    yield
    main.jobs.clear()


@pytest.fixture(autouse=True)
def _stub_processing(monkeypatch):
    """Replace FFmpeg extraction + Whisper with instant fakes."""

    def fake_extract(input_path: Path, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"fake wav")
        return output_path

    def fake_transcribe(audio_path, model_size="base", progress_cb=None):
        if progress_cb is not None:
            progress_cb(1.0, "transcribing")
        return list(FAKE_SEGMENTS), "my", 5.0

    monkeypatch.setattr(main, "extract_audio", fake_extract)
    monkeypatch.setattr(main, "transcribe_file", fake_transcribe)


@pytest.fixture()
def client():
    return TestClient(main.app)


def _tiny_wav_bytes() -> bytes:
    # A minimal valid WAV header + a few silent samples; content is never
    # decoded in these tests because transcription is stubbed.
    import struct

    data = b"\x00\x00" * 8000
    header = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)
        + b"data"
        + struct.pack("<I", len(data))
    )
    return header + data


def _wait_done(client, job_id, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in ("done", "error"):
            return body
        time.sleep(0.1)
    raise AssertionError("job did not finish in time")


def test_index_page_loads(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "Movie Subtitle Studio" in res.text
    assert "Download .srt" in res.text


def test_upload_rejects_bad_extension(client):
    res = client.post(
        "/api/jobs",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
        data={"model_size": "base"},
    )
    assert res.status_code == 400


def test_upload_rejects_bad_model(client):
    res = client.post(
        "/api/jobs",
        files={"file": ("a.mp3", io.BytesIO(_tiny_wav_bytes()), "audio/mpeg")},
        data={"model_size": "huge"},
    )
    assert res.status_code == 400


def test_upload_status_and_srt_download(client):
    res = client.post(
        "/api/jobs",
        files={"file": ("clip.mp3", io.BytesIO(_tiny_wav_bytes()), "audio/mpeg")},
        data={"model_size": "tiny"},
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]

    body = _wait_done(client, job_id)
    assert body["status"] == "done"
    assert body["detected_language"] == "my"
    assert body["segment_count"] == 2
    assert body["segments"][0]["text"] == "Hello world."

    srt = client.get(f"/api/jobs/{job_id}/srt")
    assert srt.status_code == 200
    assert "00:00:00,000 --> 00:00:02,500" in srt.text
    assert "Hello world." in srt.text
    assert "Second line here." in srt.text

    vtt = client.get(f"/api/jobs/{job_id}/vtt")
    assert vtt.status_code == 200
    assert vtt.text.startswith("WEBVTT")
    assert "00:00:03.000 --> 00:00:05.000" in vtt.text


def test_edit_segments_updates_downloads(client):
    res = client.post(
        "/api/jobs",
        files={"file": ("clip.mp3", io.BytesIO(_tiny_wav_bytes()), "audio/mpeg")},
        data={"model_size": "tiny"},
    )
    job_id = res.json()["job_id"]
    _wait_done(client, job_id)

    edited = [{"start": 0.0, "end": 2.5, "text": "Edited line."}]
    put = client.put(f"/api/jobs/{job_id}/segments", json={"segments": edited})
    assert put.status_code == 200
    assert put.json()["segment_count"] == 1

    srt = client.get(f"/api/jobs/{job_id}/srt")
    assert "Edited line." in srt.text
    assert "Hello world." not in srt.text


def test_unknown_job_404(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/srt").status_code == 404
    assert client.delete("/api/jobs/nope").status_code == 404


def test_delete_job(client):
    res = client.post(
        "/api/jobs",
        files={"file": ("clip.mp3", io.BytesIO(_tiny_wav_bytes()), "audio/mpeg")},
        data={"model_size": "tiny"},
    )
    job_id = res.json()["job_id"]
    _wait_done(client, job_id)
    assert client.delete(f"/api/jobs/{job_id}").status_code == 200
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
