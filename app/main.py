from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import List
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import JOBS_DIR, MAX_BATCH_BYTES, MAX_FILES, UPLOAD_CHUNK_SIZE
from .jobs import (
    build_job_response,
    get_file_paths,
    get_file_record,
    init_job,
    process_job,
    read_status,
)

app = FastAPI(title="OCR Marker Service", version="1.0.0")


class BatchTooLarge(Exception):
    pass


def _sanitize_filename(name: str, fallback: str) -> str:
    if not name:
        return fallback
    safe_name = Path(name).name
    return safe_name or fallback


def _cleanup_job_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _start_background_job(job_id: str) -> None:
    thread = threading.Thread(target=process_job, args=(job_id,), daemon=True)
    thread.start()


async def _save_upload_file(
    upload: UploadFile, dest_path: Path, total_bytes: int
) -> int:
    size = 0
    try:
        with dest_path.open("wb") as f:
            while True:
                chunk = await upload.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                total_bytes += len(chunk)
                if total_bytes > MAX_BATCH_BYTES:
                    raise BatchTooLarge
                f.write(chunk)
    finally:
        await upload.close()
    return size


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/jobs")
async def create_job(files: List[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    if len(files) > MAX_FILES:
        raise HTTPException(
            status_code=400, detail=f"Too many files (max {MAX_FILES})"
        )

    job_id = uuid4().hex
    job_path = JOBS_DIR / job_id
    input_dir = job_path / "input"
    output_dir = job_path / "output"

    input_dir.mkdir(parents=True, exist_ok=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []
    total_bytes = 0

    try:
        for idx, upload in enumerate(files, start=1):
            original_name = _sanitize_filename(upload.filename, f"file_{idx}.pdf")
            if not original_name.lower().endswith(".pdf"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Only PDF files are allowed: {original_name}",
                )

            file_id = uuid4().hex
            input_relpath = f"input/{file_id}.pdf"
            output_relpath = f"output/{file_id}.txt"
            input_path = job_path / input_relpath

            size = await _save_upload_file(upload, input_path, total_bytes)
            total_bytes += size

            saved_files.append(
                {
                    "file_id": file_id,
                    "filename": original_name,
                    "input_relpath": input_relpath,
                    "output_relpath": output_relpath,
                    "size_bytes": size,
                }
            )

        if total_bytes > MAX_BATCH_BYTES:
            raise BatchTooLarge

    except BatchTooLarge:
        _cleanup_job_dir(job_path)
        raise HTTPException(
            status_code=413,
            detail=f"Batch too large (max {MAX_BATCH_BYTES} bytes)",
        )
    except HTTPException:
        _cleanup_job_dir(job_path)
        raise
    except Exception as exc:
        _cleanup_job_dir(job_path)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    init_job(job_id, saved_files)
    _start_background_job(job_id)

    return {"job_id": job_id, "status_url": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict:
    status = read_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return build_job_response(status)


@app.get("/jobs/{job_id}/files/{file_id}")
async def get_job_file(job_id: str, file_id: str):
    status = read_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Job not found")

    entry = get_file_record(status, file_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="File not found")

    if entry["status"] != "done":
        raise HTTPException(
            status_code=409, detail=f"File not ready: {entry['status']}"
        )

    _, output_path = get_file_paths(job_id, entry)
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Result file missing")

    download_name = entry["filename"]
    if download_name.lower().endswith(".pdf"):
        download_name = download_name[: -len(".pdf")] + ".txt"
    else:
        download_name = download_name + ".txt"

    return FileResponse(
        output_path,
        media_type="text/plain",
        filename=download_name,
    )
