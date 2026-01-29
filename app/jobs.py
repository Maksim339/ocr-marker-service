from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import JOBS_DIR
from .ocr import pdf_to_text

STATUS_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def status_path(job_id: str) -> Path:
    return job_dir(job_id) / "status.json"


def write_status(job_id: str, status: Dict[str, Any]) -> None:
    path = status_path(job_id)
    tmp_path = path.with_suffix(".tmp")
    data = json.dumps(status, ensure_ascii=False, indent=2)
    tmp_path.write_text(data, encoding="utf-8")
    tmp_path.replace(path)


def read_status(job_id: str) -> Optional[Dict[str, Any]]:
    path = status_path(job_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def init_job(job_id: str, files: List[Dict[str, Any]]) -> Dict[str, Any]:
    status: Dict[str, Any] = {
        "job_id": job_id,
        "created_at": _now_iso(),
        "completed_at": None,
        "status": "processing",
        "total_files": len(files),
        "files": [],
    }

    for entry in files:
        status["files"].append(
            {
                "file_id": entry["file_id"],
                "filename": entry["filename"],
                "input_relpath": entry["input_relpath"],
                "output_relpath": entry["output_relpath"],
                "size_bytes": entry["size_bytes"],
                "status": "pending",
                "error": None,
                "started_at": None,
                "completed_at": None,
            }
        )

    with STATUS_LOCK:
        write_status(job_id, status)
    return status


def _compute_job_status(files: List[Dict[str, Any]]) -> str:
    statuses = [f["status"] for f in files]
    if any(s in {"pending", "processing"} for s in statuses):
        return "processing"
    if all(s == "done" for s in statuses):
        return "completed"
    if all(s == "error" for s in statuses):
        return "failed"
    return "partial"


def update_file_status(
    job_id: str,
    file_id: str,
    new_status: str,
    error: Optional[str] = None,
) -> None:
    with STATUS_LOCK:
        status = read_status(job_id)
        if status is None:
            return
        for entry in status["files"]:
            if entry["file_id"] == file_id:
                entry["status"] = new_status
                entry["error"] = error
                if new_status == "processing":
                    entry["started_at"] = _now_iso()
                if new_status in {"done", "error"}:
                    entry["completed_at"] = _now_iso()
                break
        status["status"] = _compute_job_status(status["files"])
        if status["status"] in {"completed", "failed", "partial"}:
            status["completed_at"] = _now_iso()
        write_status(job_id, status)


def process_pdf_task(input_path: str, output_path: str) -> Optional[str]:
    try:
        text = pdf_to_text(input_path)
        Path(output_path).write_text(text, encoding="utf-8")
        return None
    except Exception as exc:  # pragma: no cover - error surfaced in status
        return f"{type(exc).__name__}: {exc}"


def process_job(job_id: str) -> None:
    status = read_status(job_id)
    if status is None:
        return

    files = status["files"]
    if not files:
        return

    if len(files) == 1:
        entry = files[0]
        update_file_status(job_id, entry["file_id"], "processing")
        input_path = str(job_dir(job_id) / entry["input_relpath"])
        output_path = str(job_dir(job_id) / entry["output_relpath"])
        error = process_pdf_task(input_path, output_path)
        if error:
            update_file_status(job_id, entry["file_id"], "error", error)
        else:
            update_file_status(job_id, entry["file_id"], "done")
        return

    max_workers = min(os.cpu_count() or 1, len(files))
    futures: Dict[Any, str] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for entry in files:
            update_file_status(job_id, entry["file_id"], "processing")
            input_path = str(job_dir(job_id) / entry["input_relpath"])
            output_path = str(job_dir(job_id) / entry["output_relpath"])
            future = executor.submit(process_pdf_task, input_path, output_path)
            futures[future] = entry["file_id"]

        for future in as_completed(futures):
            file_id = futures[future]
            try:
                error = future.result()
            except Exception as exc:  # pragma: no cover - ProcessPool errors
                error = f"{type(exc).__name__}: {exc}"
            if error:
                update_file_status(job_id, file_id, "error", error)
            else:
                update_file_status(job_id, file_id, "done")


def build_job_response(status: Dict[str, Any]) -> Dict[str, Any]:
    job_id = status["job_id"]
    response: Dict[str, Any] = {
        "job_id": job_id,
        "status": status["status"],
        "created_at": status["created_at"],
        "completed_at": status.get("completed_at"),
        "total_files": status["total_files"],
        "files": [],
    }

    for entry in status["files"]:
        file_info: Dict[str, Any] = {
            "file_id": entry["file_id"],
            "filename": entry["filename"],
            "status": entry["status"],
            "error": entry["error"],
        }
        if entry["status"] == "done":
            file_info["result_url"] = f"/jobs/{job_id}/files/{entry['file_id']}"
        response["files"].append(file_info)

    return response


def get_file_record(status: Dict[str, Any], file_id: str) -> Optional[Dict[str, Any]]:
    for entry in status["files"]:
        if entry["file_id"] == file_id:
            return entry
    return None


def get_file_paths(job_id: str, entry: Dict[str, Any]) -> Tuple[Path, Path]:
    base = job_dir(job_id)
    input_path = base / entry["input_relpath"]
    output_path = base / entry["output_relpath"]
    return input_path, output_path
