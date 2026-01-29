import os
import time
import unicodedata
from pathlib import Path

import requests

SERVICE_URL = os.environ.get("SERVICE_URL", "http://localhost:8000")
TIMEOUT_SECONDS = int(os.environ.get("OCR_TEST_TIMEOUT", "1200"))
POLL_INTERVAL = float(os.environ.get("OCR_TEST_POLL_INTERVAL", "2"))
TARGET_PDF_NAME = "Посадочный талон.pdf"


def _normalize(name: str) -> str:
    return unicodedata.normalize("NFC", name)


def _find_pdf() -> Path:
    root = Path(__file__).resolve().parents[1]
    target_norm = _normalize(TARGET_PDF_NAME)
    pdfs = list(root.glob("*.pdf"))
    for path in pdfs:
        if _normalize(path.name) == target_norm:
            return path
    if len(pdfs) == 1:
        return pdfs[0]
    raise FileNotFoundError(
        f"Could not locate {TARGET_PDF_NAME}. PDFs found: {[p.name for p in pdfs]}"
    )


def test_ocr_batch_job():
    pdf_path = _find_pdf()

    with pdf_path.open("rb") as fh:
        files = [("files", (pdf_path.name, fh, "application/pdf"))]
        response = requests.post(f"{SERVICE_URL}/jobs", files=files, timeout=60)

    assert response.status_code == 200, response.text
    payload = response.json()
    job_id = payload.get("job_id")
    assert job_id

    deadline = time.time() + TIMEOUT_SECONDS
    file_id = None
    status = None
    file_status = None
    while time.time() < deadline:
        status_resp = requests.get(f"{SERVICE_URL}/jobs/{job_id}", timeout=30)
        assert status_resp.status_code == 200, status_resp.text
        data = status_resp.json()
        status = data.get("status")
        files_info = data.get("files") or []
        assert files_info
        file_id = files_info[0].get("file_id")
        file_status = files_info[0].get("status")

        if file_status == "done":
            break
        if file_status == "error":
            raise AssertionError(files_info[0].get("error"))
        time.sleep(POLL_INTERVAL)

    assert file_id, "Missing file_id in job status"
    assert status in {"completed", "partial", "failed", "processing"}
    if file_status != "done":
        raise AssertionError("Timed out waiting for OCR result")

    result = requests.get(
        f"{SERVICE_URL}/jobs/{job_id}/files/{file_id}", timeout=60
    )
    assert result.status_code == 200, result.text
    assert result.text.strip(), "OCR result is empty"
