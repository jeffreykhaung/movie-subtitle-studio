"""Movie Subtitle Studio — FastAPI backend.

Upload a movie (or audio file) from any device on the same network, the PC
transcribes it and translates the speech to English subtitles, and the
browser shows a synced player plus an editable subtitle list.

Run:  uvicorn app.main:app --host 0.0.0.0 --port 8000
Then open http://<PC-LAN-IP>:8000 from the phone.
"""

from __future__ import annotations

import mimetypes
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.processing import (
    EXPORT_RESOLUTIONS,
    MODEL_SIZES,
    burn_subtitles,
    extract_audio,
    transcribe_file,
)
from app.subtitles import normalise_segments, segments_to_srt, segments_to_vtt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
STATIC_DIR = Path(__file__).resolve().parent / "static"

ALLOWED_EXTENSIONS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v",  # video
    ".mp3", ".wav", ".m4a", ".ogg", ".flac",          # audio
}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"}
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB

app = FastAPI(title="Movie Subtitle Studio")

# In-memory job registry. Jobs survive only while the server runs.
jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _job_view(job: dict) -> dict:
    return {
        "job_id": job["job_id"],
        "filename": job["filename"],
        "media_type": job["media_type"],
        "model_size": job["model_size"],
        "status": job["status"],          # queued | processing | done | error
        "stage": job["stage"],            # extracting audio | loading model | transcribing | done
        "progress": job["progress"],      # 0..100
        "detected_language": job.get("detected_language"),
        "duration": job.get("duration"),
        "segment_count": len(job.get("segments", [])),
        "error": job.get("error"),
        "export": job.get("export"),
    }


def _write_subtitle_files(job: dict) -> None:
    segments = job["segments"]
    (OUTPUT_DIR / f"{job['job_id']}.srt").write_text(
        segments_to_srt(segments), encoding="utf-8"
    )
    (OUTPUT_DIR / f"{job['job_id']}.vtt").write_text(
        segments_to_vtt(segments), encoding="utf-8"
    )


def process_job(job_id: str, input_path: Path, model_size: str) -> None:
    """Background worker: extract audio, transcribe/translate, write subtitles."""
    job = jobs[job_id]

    def set_progress(fraction: float, stage: str, base: float, span: float) -> None:
        with _jobs_lock:
            job["progress"] = round(base + fraction * span, 1)
            job["stage"] = stage

    try:
        with _jobs_lock:
            job["status"] = "processing"
            job["stage"] = "extracting audio"
            job["progress"] = 2.0

        wav_path = OUTPUT_DIR / f"{job_id}.wav"
        extract_audio(input_path, wav_path)
        set_progress(1.0, "extracting audio", 5.0, 10.0)

        def on_transcribe(fraction: float, stage: str) -> None:
            set_progress(fraction, "transcribing", 15.0, 80.0)

        segments, language, duration = transcribe_file(
            wav_path, model_size=model_size, progress_cb=on_transcribe
        )
        segments = normalise_segments(segments)

        with _jobs_lock:
            job["segments"] = segments
            job["detected_language"] = language
            job["duration"] = duration
            job["status"] = "done"
            job["stage"] = "done"
            job["progress"] = 100.0
        _write_subtitle_files(job)
    except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
        import traceback

        traceback.print_exc()
        with _jobs_lock:
            job["status"] = "error"
            job["stage"] = "error"
            job["error"] = str(exc)


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    model_size: str = Form("base"),
) -> JSONResponse:
    if model_size not in MODEL_SIZES:
        raise HTTPException(
            status_code=400,
            detail=f"model_size must be one of: {', '.join(MODEL_SIZES)}",
        )
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type {ext!r}. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    job_id = uuid.uuid4().hex[:12]
    stored_name = f"{job_id}{ext}"
    input_path = UPLOAD_DIR / stored_name

    size = 0
    with input_path.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                input_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File too large (max 2 GB).")
            out.write(chunk)

    job = {
        "job_id": job_id,
        "filename": file.filename,
        "stored_name": stored_name,
        "media_type": "video" if ext in VIDEO_EXTENSIONS else "audio",
        "model_size": model_size,
        "status": "queued",
        "stage": "queued",
        "progress": 0.0,
        "detected_language": None,
        "duration": None,
        "segments": [],
        "error": None,
        "export": None,  # burned-in video export state, if requested
    }
    with _jobs_lock:
        jobs[job_id] = job

    thread = threading.Thread(
        target=process_job, args=(job_id, input_path, model_size), daemon=True
    )
    thread.start()
    return JSONResponse(status_code=202, content=_job_view(job))


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    with _jobs_lock:
        return [_job_view(j) for j in jobs.values()]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {**_job_view(job), "segments": job.get("segments", [])}


@app.get("/api/jobs/{job_id}/media")
def get_media(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    path = UPLOAD_DIR / job["stored_name"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Media file not found.")
    media_type, _ = mimetypes.guess_type(job["filename"])
    return FileResponse(path, media_type=media_type or "application/octet-stream")


@app.get("/api/jobs/{job_id}/srt")
def download_srt(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    path = OUTPUT_DIR / f"{job_id}.srt"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Subtitles not ready yet.")
    return FileResponse(
        path,
        media_type="application/x-subrip",
        filename=f"{Path(job['filename']).stem}.en.srt",
    )


@app.get("/api/jobs/{job_id}/vtt")
def download_vtt(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    path = OUTPUT_DIR / f"{job_id}.vtt"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Subtitles not ready yet.")
    return FileResponse(
        path,
        media_type="text/vtt",
        filename=f"{Path(job['filename']).stem}.en.vtt",
    )


@app.put("/api/jobs/{job_id}/segments")
def update_segments(job_id: str, payload: dict):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    raw = payload.get("segments")
    if not isinstance(raw, list):
        raise HTTPException(status_code=400, detail="segments must be a list.")
    try:
        segments = normalise_segments(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid segments: {exc}") from exc
    with _jobs_lock:
        job["segments"] = segments
    _write_subtitle_files(job)
    return {"job_id": job_id, "segment_count": len(segments)}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job = jobs.pop(job_id, None)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    (UPLOAD_DIR / job["stored_name"]).unlink(missing_ok=True)
    for suffix in (".srt", ".vtt", ".wav"):
        (OUTPUT_DIR / f"{job_id}{suffix}").unlink(missing_ok=True)
    for export_file in OUTPUT_DIR.glob(f"{job_id}_export_*.mp4"):
        export_file.unlink(missing_ok=True)
    return {"deleted": job_id}


def _run_export(job_id: str, resolution: str) -> None:
    """Background worker: burn subtitles into the video and compress it."""
    job = jobs[job_id]
    export = job["export"]
    try:
        with _jobs_lock:
            export["status"] = "processing"
            export["stage"] = "burning subtitles"
            export["progress"] = 2.0
        srt_path = OUTPUT_DIR / f"{job_id}.srt"
        if not srt_path.exists():
            raise RuntimeError("Subtitles are not ready yet.")
        output_path = OUTPUT_DIR / f"{job_id}_export_{resolution}.mp4"
        input_path = UPLOAD_DIR / job["stored_name"]

        def on_export(fraction: float, stage: str) -> None:
            with _jobs_lock:
                export["progress"] = round(fraction * 100, 1)
                export["stage"] = stage

        burn_subtitles(
            input_path,
            srt_path,
            output_path,
            resolution=resolution,
            progress_cb=on_export,
            duration=job.get("duration"),
        )
        with _jobs_lock:
            export["status"] = "done"
            export["stage"] = "done"
            export["progress"] = 100.0
            export["filename"] = output_path.name
    except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
        import traceback

        traceback.print_exc()
        with _jobs_lock:
            export["status"] = "error"
            export["stage"] = "error"
            export["error"] = str(exc)


@app.post("/api/jobs/{job_id}/export")
def request_export(job_id: str, payload: dict | None = None) -> JSONResponse:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["media_type"] != "video":
        raise HTTPException(
            status_code=400,
            detail="Only video jobs can be exported with subtitles burned in.",
        )
    if job["status"] != "done":
        raise HTTPException(
            status_code=409, detail="Subtitles are not ready yet."
        )
    resolution = (payload or {}).get("resolution", "720p")
    if resolution not in EXPORT_RESOLUTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"resolution must be one of: {', '.join(EXPORT_RESOLUTIONS)}",
        )
    with _jobs_lock:
        existing = job.get("export")
        if existing and existing["status"] in ("queued", "processing"):
            return JSONResponse(status_code=202, content=existing)
        if (
            existing
            and existing["status"] == "done"
            and existing["resolution"] == resolution
        ):
            return JSONResponse(status_code=200, content=existing)
        export = {
            "job_id": job_id,
            "resolution": resolution,
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "error": None,
            "filename": None,
        }
        job["export"] = export
    thread = threading.Thread(
        target=_run_export, args=(job_id, resolution), daemon=True
    )
    thread.start()
    return JSONResponse(status_code=202, content=export)


@app.get("/api/jobs/{job_id}/export")
def get_export(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    export = job.get("export")
    if export is None:
        raise HTTPException(status_code=404, detail="No export for this job yet.")
    return export


@app.get("/api/jobs/{job_id}/export/download")
def download_export(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    export = job.get("export")
    if export is None or export["status"] != "done" or not export.get("filename"):
        raise HTTPException(status_code=404, detail="Export is not ready yet.")
    path = OUTPUT_DIR / export["filename"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Export file not found.")
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=f"{Path(job['filename']).stem}.en-subs-{export['resolution']}.mp4",
    )


# --- Web UI (served last so /api/* routes win) ---
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
