from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "PDF 智能要素提取与高亮工作台"
    storage_dir: Path = Path("/tmp/pdf_element_workbench")
    static_dir: str = ""
    session_ttl_seconds: int = 3600

    default_engine_mode: str = "openai"
    default_llm_base_url: str = "http://127.0.0.1:8003/v1"
    default_llm_api_key: str = "EMPTY"
    default_llm_model: str = "Qwen3-8B"
    default_embedding_base_url: str = ""
    default_embedding_api_key: str = "EMPTY"
    default_embedding_model: str = "Qwen3-Embedding-0.6B"
    default_reranker_url: str = ""
    default_reranker_api_key: str = "EMPTY"
    default_reranker_model: str = "Qwen3-Reranker-0.6B"
    default_ocr_service_url: str = ""
    default_complex_table_mode: str = "auto"
    default_vl_base_url: str = ""
    default_vl_api_key: str = "EMPTY"
    default_vl_model: str = "PaddleOCR-VL-1.8"
    default_mineru_url: str = ""


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)
