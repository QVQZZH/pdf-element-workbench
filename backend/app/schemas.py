from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


BBox = tuple[float, float, float, float]  # [x0, y0, x1, y1] in PDF points (top-left origin)


class TextLine(BaseModel):
    line_id: str  # e.g. "P31-L09"
    page_no: int  # 1-indexed original PDF page number
    text: str
    bbox: BBox
    char_boxes: list[BBox] = Field(default_factory=list)
    confidence: float = 1.0


class ParsedPage(BaseModel):
    page_no: int
    width: float
    height: float
    source: Literal["unparsed", "digital", "ocr", "hybrid"] = "unparsed"
    needs_ocr: bool = False
    raw_text: str = ""
    compact_text: str = ""
    is_blank_template: bool = False
    is_summary_page: bool = False
    data_density: float = 0.0
    avg_confidence: float = 1.0
    is_complex_table: bool = False
    refined_markdown: str | None = None
    lines_loaded: bool = False
    lines: list[TextLine] = Field(default_factory=list)


class TocEntry(BaseModel):
    title: str
    page_no: int
    level: int = 1


class DocumentStats(BaseModel):
    total_pages: int
    parse_mode: Literal["lazy_unparsed", "indexed"] = "lazy_unparsed"
    digital_pages: int = 0
    ocr_pages: int = 0
    ocr_processed_pages: int = 0
    complex_table_pages: int = 0
    upload_elapsed_ms: int = 0
    parse_elapsed_ms: int = 0
    detected_doc_type: str = ""


class UploadDocumentResponse(BaseModel):
    doc_id: str
    filename: str
    stats: DocumentStats
    toc: list[TocEntry] = Field(default_factory=list)
    page_sizes: list[tuple[float, float]] = Field(default_factory=list)


class ModelConfig(BaseModel):
    # "openai" for real OpenAI-compatible LLM (vLLM/Qwen/Ollama/DashScope/DeepSeek),
    # "local_demo" for zero-LLM fast heuristic mode
    engine_mode: Literal["openai", "local_demo"] = "openai"

    llm_base_url: str = "http://127.0.0.1:8003/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "Qwen3-8B"
    temperature: float = 0.0
    max_tokens: int = 2500
    disable_thinking: bool = True

    # Optional semantic embedding endpoint (OpenAI-compatible /embeddings)
    embedding_base_url: str = ""
    embedding_api_key: str = "EMPTY"
    embedding_model: str = "Qwen3-Embedding-0.6B"

    # Optional reranker endpoint (TEI / Jina / vLLM /rerank)
    reranker_url: str = ""
    reranker_api_key: str = "EMPTY"
    reranker_model: str = "Qwen3-Reranker-0.6B"

    # Optional external GPU OCR service URL
    ocr_service_url: str = ""

    # Complex scanned table fallback strategy
    complex_table_mode: Literal["auto", "vl", "mineru", "spatial"] = "auto"
    vl_base_url: str = ""
    vl_api_key: str = "EMPTY"
    vl_model: str = "PaddleOCR-VL-1.8"
    mineru_url: str = ""


class FieldInput(BaseModel):
    field_id: str
    name: str
    hint: str = ""
    color: str = "#F59E0B"


class SuggestFieldsRequest(BaseModel):
    model_config_override: ModelConfig = Field(default_factory=ModelConfig)


class SuggestFieldsResponse(BaseModel):
    doc_type: str
    summary: str
    suggested_fields: list[FieldInput] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    value: str
    normalized_value: str | None = None
    page_no: int | None = None
    line_ids: list[str] = Field(default_factory=list)
    exact_quote: str = ""
    bboxes: list[BBox] = Field(default_factory=list)
    reason: str = ""
    confidence: float = 0.0
    verification_status: Literal["verified", "warning", "unverified"] = "unverified"
    verification_note: str = ""


class FieldExtractionResult(BaseModel):
    field_id: str
    field_name: str
    hint: str = ""
    color: str = "#F59E0B"
    status: Literal["found", "not_found", "error"] = "not_found"
    not_found_reason: str = ""
    primary: EvidenceItem | None = None
    alternatives: list[EvidenceItem] = Field(default_factory=list)
    candidate_pages: list[int] = Field(default_factory=list)
    refined_complex_pages: list[int] = Field(default_factory=list)
    elapsed_ms: int = 0
    error_message: str | None = None


class ExtractRequest(BaseModel):
    fields: list[FieldInput]
    model_config_override: ModelConfig = Field(default_factory=ModelConfig)
    top_k_chunks: int = 6
    incremental: bool = False


class PatchFieldRequest(BaseModel):
    value: str | None = None
    page_no: int | None = None
    exact_quote: str | None = None
    bboxes: list[BBox] | None = None
    promote_alternative_index: int | None = None
    color: str | None = None


class ExportPdfRequest(BaseModel):
    title: str = "关键要素提取摘要"
    include_cover_page: bool = True
    include_highlights: bool = True
    include_labels: bool = True
    fields: list[FieldExtractionResult] | None = None


class TestConnectionRequest(BaseModel):
    base_url: str
    api_key: str = "EMPTY"
    model: str = ""


class TestConnectionResponse(BaseModel):
    ok: bool
    latency_ms: int
    message: str
    available_models: list[str] = Field(default_factory=list)


class FieldTemplate(BaseModel):
    template_id: str
    name: str
    description: str
    fields: list[FieldInput]
