from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict

OCR_CPU_THREADS = int(os.environ.get("OCR_CPU_THREADS", "0"))
if OCR_CPU_THREADS > 0:
    os.environ.setdefault("OMP_NUM_THREADS", str(OCR_CPU_THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(OCR_CPU_THREADS))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(OCR_CPU_THREADS))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(OCR_CPU_THREADS))
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(OCR_CPU_THREADS))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.config.parser import ConfigParser
from marker.output import text_from_rendered

from .config import OCR_LANGUAGES

if OCR_CPU_THREADS > 0:
    try:
        import torch

        torch.set_num_threads(OCR_CPU_THREADS)
        torch.set_num_interop_threads(max(1, min(2, OCR_CPU_THREADS)))
    except Exception:
        pass


@lru_cache(maxsize=1)
def get_marker_converter() -> PdfConverter:
    config: Dict[str, Any] = {
        "output_format": "markdown",
        "force_ocr": True,
        "strip_existing_ocr": True,
        "languages": OCR_LANGUAGES,
        "paginate_output": False,
        "use_llm": False,
    }

    config_parser = ConfigParser(config)

    try:
        llm_service = config_parser.get_llm_service()
    except AttributeError:
        llm_service = None

    return PdfConverter(
        config=config_parser.generate_config_dict(),
        artifact_dict=create_model_dict(),
        processor_list=config_parser.get_processors(),
        renderer=config_parser.get_renderer(),
        llm_service=llm_service,
    )


def pdf_to_text(pdf_path: str) -> str:
    converter = get_marker_converter()
    rendered = converter(pdf_path)
    text, _, _ = text_from_rendered(rendered)
    return text or ""
