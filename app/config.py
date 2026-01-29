from __future__ import annotations

import os
from pathlib import Path

JOBS_DIR = Path(os.environ.get("JOBS_DIR", "/data/jobs")).resolve()
MAX_FILES = int(os.environ.get("MAX_FILES", "10"))
MAX_BATCH_BYTES = int(
    os.environ.get("MAX_BATCH_BYTES", str(100 * 1024 * 1024))
)
UPLOAD_CHUNK_SIZE = int(os.environ.get("UPLOAD_CHUNK_SIZE", str(1024 * 1024)))
OCR_LANGUAGES = os.environ.get("OCR_LANGUAGES", "ru")

JOBS_DIR.mkdir(parents=True, exist_ok=True)
