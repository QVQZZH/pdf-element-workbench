from __future__ import annotations

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "PDF 智能要素提取与高亮工作台"
    storage_dir: Path = Path("/tmp/pdf_element_workbench")
    static_dir: str = ""
    session_ttl_seconds: int = 3600

    # Default OpenAI-compatible LLM settings (overridable from left workbench)
    default_engine_mode: str = "openai"
    default_llm_base_url: str = "http://127.0.0.1:8003/v1"
    default_llm_api_key: str = "EMPTY"
    default_llm_model: str = "Qwen3-8B"

    # Optional OpenAI-compatible Embedding & Reranker endpoints
    default_embedding_base_url: str = ""
    default_embedding_api_key: str = "EMPTY"
    default_embedding_model: str = "Qwen3-Embedding-0.6B"

    default_reranker_url: str = ""
    default_reranker_api_key: str = "EMPTY"
    default_reranker_model: str = "Qwen3-Reranker-0.6B"

    # Optional external high-speed GPU OCR HTTP endpoint (falls back to local RapidOCR)
    default_ocr_service_url: str = ""

    # Complex scanned table fallback: "auto" | "vl" | "mineru" | "spatial"
    default_complex_table_mode: str = "auto"
    default_vl_base_url: str = ""
    default_vl_api_key: str = "EMPTY"
    default_vl_model: str = "PaddleOCR-VL-1.8"
    default_mineru_url: str = ""

    # Chinese font paths for PyMuPDF summary cover generation
    cjk_font_candidates: list[str] = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ]


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)


def find_cjk_font() -> str | None:
    env_font = os.environ.get("CJK_FONT_PATH")
    if env_font and Path(env_font).exists():
        return env_font
    for candidate in settings.cjk_font_candidates:
        if Path(candidate).exists():
            return candidate
    return None
