from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path
from threading import Thread
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
SADTALKER_DIR = Path(os.getenv("SADTALKER_DIR", "/opt/SadTalker")).resolve()
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(BASE_DIR / "outputs"))).resolve()
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads"))).resolve()
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024

for folder in (OUTPUT_DIR, UPLOAD_DIR):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="URUMURI AI VIDEO ENGINE",
    version="0.1.0",
    description="Independent Phase 1 talking-avatar video API.",
)

JOBS: dict[str, dict[str, Any]] = {}


def _save_upload(upload: UploadFile, destination: Path, allowed: set[str]) -> None:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file extension: {suffix}")
    total = 0
    with destination.open("wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_BYTES:
                out.close()
                destination.unlink(missing_ok=True)
                raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB limit")
            out.write(chunk)
    if total == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(400, "Empty upload")


def _run_job(job_id: str, image_path: Path, audio_path: Path) -> None:
    job_dir = OUTPUT_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        inference = SADTALKER_DIR / "inference.py"
        if not inference.is_file():
            raise FileNotFoundError(
                f"SadTalker inference.py not found under {SADTALKER_DIR}"
            )

        command = [
            "python", str(inference),
            "--source_image", str(image_path),
            "--driven_audio", str(audio_path),
            "--result_dir", str(job_dir),
            "--still",
        ]
        result = subprocess.run(
            command,
            cwd=str(SADTALKER_DIR),
            capture_output=True,
            text=True,
            timeout=60 * 60,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout)[-5000:])

        videos = list(job_dir.rglob("*.mp4"))
        if not videos:
            raise RuntimeError("Inference finished but no MP4 file was produced.")

        JOBS[job_id] = {
            "status": "completed",
            "video": str(videos[0]),
        }
    except Exception as exc:
        JOBS[job_id] = {"status": "failed", "error": str(exc)[:5000]}
    finally:
        image_path.unlink(missing_ok=True)
        audio_path.unlink(missing_ok=True)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "project": "URUMURI AI VIDEO ENGINE",
        "version": app.version,
        "sadtalker_configured": (SADTALKER_DIR / "inference.py").is_file(),
        "output_directory_ready": OUTPUT_DIR.exists(),
    }


@app.post("/generate", status_code=202)
async def generate(
    image: UploadFile = File(..., description="Authorized portrait image: jpg/png"),
    audio: UploadFile = File(..., description="Audio file: wav/mp3"),
):
    if not (SADTALKER_DIR / "inference.py").is_file():
        raise HTTPException(
            503,
            "SadTalker is not installed/configured. Set SADTALKER_DIR first.",
        )

    job_id = uuid.uuid4().hex
    image_path = UPLOAD_DIR / f"{job_id}_image{Path(image.filename or '').suffix.lower()}"
    audio_path = UPLOAD_DIR / f"{job_id}_audio{Path(audio.filename or '').suffix.lower()}"

    try:
        _save_upload(image, image_path, {".jpg", ".jpeg", ".png"})
        _save_upload(audio, audio_path, {".wav", ".mp3", ".m4a"})
    except Exception:
        image_path.unlink(missing_ok=True)
        audio_path.unlink(missing_ok=True)
        raise

    JOBS[job_id] = {"status": "queued"}
    Thread(
        target=_run_job,
        args=(job_id, image_path, audio_path),
        daemon=True,
    ).start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return JSONResponse({"job_id": job_id, **job})
    
