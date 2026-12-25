# Movie Subtitle Studio

Upload a movie (or an audio file) from your phone or PC, and your PC
transcribes the speech and translates it to **English subtitles** — with
timestamps, a synced video player, editable subtitle text, and `.srt` /
`.vtt` downloads.

The web UI runs on your PC. Your phone just opens the page in its browser
on the same Wi-Fi — the PC does all the heavy work.

## How it works

1. You upload a video (`mp4`, `mkv`, `webm`, `mov`, `avi`) or audio file
   (`mp3`, `wav`, `m4a`, `ogg`, `flac`).
2. FFmpeg extracts the audio track (16 kHz mono WAV).
3. [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes
   it with Whisper's **translate** task: it auto-detects the source
   language (Burmese, Thai, Korean, anything Whisper knows) and outputs
   English text with timestamps.
4. You watch the video with subtitles overlaid in sync, edit any line,
   and download the `.srt` (or `.vtt`). For video jobs you can also
   download a compressed copy of the video with the English subtitles
   burned into the picture (480p, 720p, or original size).
5. The **Recent jobs** list has a **Delete** button on each job to remove
   it and its files from the PC.

No cloud service, no API key, no account. Everything runs locally.

## Setup on your Windows PC

### 1. Install Python 3.12

- Download the installer from https://www.python.org/downloads/
- During install, tick **"Add python.exe to PATH"**, then finish.
- Check it worked: open PowerShell and run `python --version`
  (should say `Python 3.12.x`).

### 2. Install FFmpeg

- Easiest way: `winget install Gyan.FFmpeg`
- Or download a build from https://www.gyan.dev/ffmpeg/builds/ and add
  its `bin` folder to PATH.
- Check it worked: `ffmpeg -version` in a new PowerShell window.

### 3. Get the code

```powershell
git clone https://github.com/jeffreykhaung/movie-subtitle-studio.git
cd movie-subtitle-studio
```

### 4. Create a virtual environment and install the requirements

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 5. Start the server

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

You should see `Application startup complete` and
`Uvicorn running on http://0.0.0.0:8000`.

> The first run downloads the Whisper model (base is about **150 MB**,
> tiny ~75 MB, small ~500 MB, medium ~1.5 GB, large ~3 GB). It is cached after that, so later runs
> start fast. Keep the PowerShell window open while you use the app.

## Open it from your phone

1. The phone and the PC must be on the **same Wi-Fi**.
2. On the PC, find its LAN address: in PowerShell run `ipconfig` and look
   for **IPv4 Address** under your Wi-Fi adapter, e.g. `192.168.1.23`.
3. On the phone's browser, open `http://192.168.1.23:8000`
   (use your PC's address, not this example).
4. Upload a movie from the phone. The PC transcribes it; progress shows
   live on the phone.

### Away from home (optional): Tailscale

Install [Tailscale](https://tailscale.com/) on both the PC and the phone
and sign in with the same account. Then open
`http://<PC-Tailscale-IP>:8000` (find the PC's Tailscale IP in the
Tailscale app, it starts with `100.`). This works from anywhere, not
just home Wi-Fi.

### Windows Firewall

If the phone cannot reach the PC, Windows Firewall may be blocking
port 8000. Allow it once (run PowerShell **as Administrator**):

```powershell
New-NetFirewallRule -DisplayName "Movie Subtitle Studio" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow
```

## Choosing a model

| Model  | Download | Speed (CPU) | Quality |
|--------|----------|-------------|---------|
| tiny   | ~75 MB   | fastest     | rough, short lines |
| base   | ~150 MB  | balanced    | good (default) |
| small  | ~500 MB  | slower      | better |
| medium | ~1.5 GB  | much slower | very good |
| large  | ~3 GB    | slowest     | best |

Pick the model in the web UI before uploading. Long movies take a
while on CPU — roughly 0.5–2× the movie length depending on the model
and your CPU. Progress (percent + stage) shows while it works.

Very short clips (a few seconds) can give noisy results — Whisper has
almost no context to work with. Full scenes and movies are much more
accurate.

## Troubleshooting

- **Phone cannot reach the PC:** both must be on the same Wi-Fi, and
  Windows Firewall must allow port 8000 (see the rule above). Also
  check the PC's IPv4 address again with `ipconfig` — it changes when
  the network changes.
- **Model download stalls or times out on first run:** close the
  server and restart it with XET downloads disabled, then try again:
  ```powershell
  $env:HF_HUB_DISABLE_XET=1; uvicorn app.main:app --host 0.0.0.0 --port 8000
  ```
- **Job shows an error:** the error text appears under the progress
  bar. Common cause: a file FFmpeg cannot read (try converting it
  first) or a corrupt download of the model (delete the model folder
  under `%USERPROFILE%\.cache\huggingface` and let it re-download).
- **Subtitles are in the wrong language or gibberish:** Whisper
  auto-detects the source language. Short or noisy audio is sometimes
  misdetected — try the `small` model, or trim silence off the start
  of the file.

## API

| Method | Path | What it does |
|--------|------|--------------|
| `POST` | `/api/jobs` | Upload a file (`file` + `model_size` form fields) — returns a job |
| `GET` | `/api/jobs` | List jobs |
| `GET` | `/api/jobs/{id}` | Job status, progress, segments |
| `GET` | `/api/jobs/{id}/media` | The uploaded video/audio (for the player) |
| `GET` | `/api/jobs/{id}/srt` | Download the `.srt` file |
| `GET` | `/api/jobs/{id}/vtt` | Download the `.vtt` file |
| `PUT` | `/api/jobs/{id}/segments` | Save edited subtitles (JSON `{"segments": [...]}`) |
| `POST` | `/api/jobs/{id}/export` | Start a burned-in video export (JSON `{"resolution": "480p" \| "720p" \| "original"}`, default `720p`) — video jobs only |
| `GET` | `/api/jobs/{id}/export` | Export status and progress |
| `GET` | `/api/jobs/{id}/export/download` | Download the finished `.mp4` with subtitles burned in |
| `DELETE` | `/api/jobs/{id}` | Delete a job and its files (including exports) |

Jobs live in memory while the server runs; uploaded files and subtitles
are stored under `data/` (ignored by git).

## Tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q
```

## Video export (subtitles burned in)

On a finished **video** job, pick a size (480p, 720p, or original) and
tap **Download video (720p, subtitles)**. The PC burns the current
English subtitles into the picture with FFmpeg and compresses the video
(H.264, crf 28, fast preset, AAC audio), so the file is smaller than the
original and plays with subtitles anywhere — no subtitle file needed.
Progress shows live; the button is disabled while the export runs, and
tapping it again once it is ready downloads the `.mp4`. Audio-only jobs
have no video to burn, so the export row stays hidden for them.

Covers SRT/VTT formatting and timestamp math, the API endpoints
(upload / status / download / delete / export) with a mocked
transcriber, and the real FFmpeg burn (path escaping, resolution,
compression, duration) on a tiny generated test video.

## Project layout

```
movie-subtitle-studio/
  app/
    main.py          FastAPI server: upload, jobs, downloads, serves the UI
    processing.py    FFmpeg audio extraction + faster-whisper translation
    subtitles.py     SRT / WebVTT formatting and timestamp math
    static/
      index.html     The whole web UI (single page, no build step)
  tests/
    test_subtitles.py
    test_api.py
  requirements.txt
  README.md
```
