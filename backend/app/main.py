from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from urllib.parse import quote

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse

from app.config import settings
from app.schemas import (
    ExportPdfRequest,
    ExtractRequest,
    FieldExtractionResult,
    FieldTemplate,
    ModelConfig,
    PatchFieldRequest,
    SuggestFieldsRequest,
    SuggestFieldsResponse,
    TestConnectionRequest,
    TestConnectionResponse,
    UploadDocumentResponse,
)
from app.services.extractor import run_extraction_stream
from app.services.parser import register_uploaded_pdf_lazy
from app.services.pdf_exporter import export_annotated_pdf
from app.services.retriever import suggest_fields_for_document
from app.services.store import document_store
from app.utils.chinese_amount import verify_amount_consistency

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title=settings.app_name, version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
async def health() -> dict:
    return {"status": "ok", "app": settings.app_name}


@app.get("/api/v1/config/defaults", response_model=ModelConfig)
async def get_default_model_config() -> ModelConfig:
    mode = settings.default_engine_mode if settings.default_engine_mode in ("openai", "local_demo") else "openai"
    return ModelConfig(
        engine_mode=mode,  # type: ignore[arg-type]
        llm_base_url=settings.default_llm_base_url,
        llm_api_key=settings.default_llm_api_key,
        llm_model=settings.default_llm_model,
        embedding_base_url=settings.default_embedding_base_url,
        embedding_api_key=settings.default_embedding_api_key,
        embedding_model=settings.default_embedding_model,
        reranker_url=settings.default_reranker_url,
        reranker_api_key=settings.default_reranker_api_key,
        reranker_model=settings.default_reranker_model,
        ocr_service_url=settings.default_ocr_service_url,
        complex_table_mode=settings.default_complex_table_mode,  # type: ignore[arg-type]
        vl_base_url=settings.default_vl_base_url,
        vl_api_key=settings.default_vl_api_key,
        vl_model=settings.default_vl_model,
        mineru_url=settings.default_mineru_url,
    )


@app.post("/api/v1/models/test-connection", response_model=TestConnectionResponse)
async def test_model_connection(req: TestConnectionRequest) -> TestConnectionResponse:
    """Verify any OpenAI-compatible model endpoint directly from the left workbench settings."""
    t0 = time.perf_counter()
    base = req.base_url.strip().rstrip("/")
    if not base:
        return TestConnectionResponse(ok=False, latency_ms=0, message="请填写 API Base URL")

    headers = {"Content-Type": "application/json"}
    if req.api_key:
        headers["Authorization"] = f"Bearer {req.api_key.strip()}"

    models_url = base if base.endswith("/models") else f"{base}/models"
    chat_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    is_dashscope = "dashscope" in base.lower()

    timeout = httpx.Timeout(30.0, connect=15.0)
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            # When the user already specified a model name, verify via a minimal chat ping first
            # (faster and verifies both auth AND exact model ID on DashScope/DeepSeek/vLLM)
            if req.model.strip():
                model_name = req.model.strip()
                payload: dict = {
                    "model": model_name,
                    "max_tokens": 8,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": "回复OK"}],
                }
                if is_dashscope:
                    payload["enable_thinking"] = False
                else:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}

                ping = await client.post(chat_url, headers=headers, json=payload)
                if ping.status_code == 400:
                    payload.pop("enable_thinking", None)
                    payload.pop("chat_template_kwargs", None)
                    ping = await client.post(chat_url, headers=headers, json=payload)

                latency = int((time.perf_counter() - t0) * 1000)
                if ping.status_code == 200:
                    return TestConnectionResponse(
                        ok=True,
                        latency_ms=latency,
                        message=f"连接成功！模型 {model_name} 响应正常",
                        available_models=[model_name],
                    )
                err_body = ping.text[:220].replace("\n", " ")
                return TestConnectionResponse(
                    ok=False,
                    latency_ms=latency,
                    message=f"接口返回 HTTP {ping.status_code}：{err_body}",
                )

            # No model name provided: query /models list
            resp = await client.get(models_url, headers=headers)
            latency = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                data = resp.json()
                model_ids = [
                    str(m.get("id"))
                    for m in (data.get("data") or [])
                    if isinstance(m, dict) and m.get("id")
                ]
                msg = f"连接成功，发现 {len(model_ids)} 个可用模型" if model_ids else "连接成功（/models 返回正常）"
                return TestConnectionResponse(
                    ok=True,
                    latency_ms=latency,
                    message=msg,
                    available_models=model_ids[:30],
                )
            return TestConnectionResponse(
                ok=False,
                latency_ms=latency,
                message=f"/models 返回 HTTP {resp.status_code}：{resp.text[:180]}",
            )
    except httpx.TimeoutException as exc:
        latency = int((time.perf_counter() - t0) * 1000)
        return TestConnectionResponse(
            ok=False,
            latency_ms=latency,
            message=f"请求超时 ({type(exc).__name__})：海外服务器连接该 API 超过 30 秒无响应，请检查 URL 或尝试国际节点",
        )
    except Exception as exc:
        latency = int((time.perf_counter() - t0) * 1000)
        detail = str(exc).strip() or repr(exc)
        return TestConnectionResponse(
            ok=False,
            latency_ms=latency,
            message=f"无法连接服务 ({type(exc).__name__})：{detail}",
        )


@app.get("/api/v1/templates", response_model=list[FieldTemplate])
async def list_templates() -> list[FieldTemplate]:
    return document_store.list_templates()


@app.post("/api/v1/templates", response_model=FieldTemplate)
async def save_template(tpl: FieldTemplate) -> FieldTemplate:
    return document_store.save_template(tpl)


@app.post("/api/v1/documents/upload", response_model=UploadDocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    ocr_service_url: str = Form(default=""),
) -> UploadDocumentResponse:
    """
    Zero-compute lazy upload (< 20ms):
    Only saves the PDF and reads lightweight page dimensions & embedded bookmarks.
    No OCR or full-text char-box parsing runs until the user triggers extraction or AI field discovery!
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="目前仅支持上传 PDF 文件（.pdf）")

    doc_id = document_store.create_doc_id()
    pdf_path = settings.storage_dir / f"{doc_id}.pdf"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传的 PDF 文件为空")
    pdf_path.write_bytes(content)

    try:
        cached = register_uploaded_pdf_lazy(
            doc_id=doc_id,
            filename=file.filename,
            pdf_path=pdf_path,
        )
    except Exception as exc:
        if pdf_path.exists():
            pdf_path.unlink(missing_ok=True)
        logger.exception("Failed to read PDF header %s", file.filename)
        raise HTTPException(status_code=422, detail=f"PDF 文件读取失败：{exc}") from exc

    document_store.save(cached)
    return UploadDocumentResponse(
        doc_id=cached.doc_id,
        filename=cached.filename,
        stats=cached.stats,
        toc=cached.toc,
        page_sizes=[(p.width, p.height) for p in cached.pages],
    )


@app.post("/api/v1/documents/load-sample", response_model=UploadDocumentResponse)
async def load_sample_document() -> UploadDocumentResponse:
    """Generate and register a realistic multi-page Chinese commercial contract + scanned page with zero-compute lazy mode."""
    from scripts.generate_sample_pdf import generate_sample_contract_pdf

    doc_id = document_store.create_doc_id()
    pdf_path = settings.storage_dir / f"{doc_id}.pdf"
    generate_sample_contract_pdf(pdf_path)

    cached = register_uploaded_pdf_lazy(
        doc_id=doc_id,
        filename="示例_智慧园区信息化系统采购与实施合同（含多金额与扫描报价页）.pdf",
        pdf_path=pdf_path,
    )
    document_store.save(cached)
    return UploadDocumentResponse(
        doc_id=cached.doc_id,
        filename=cached.filename,
        stats=cached.stats,
        toc=cached.toc,
        page_sizes=[(p.width, p.height) for p in cached.pages],
    )


@app.post("/api/v1/documents/{doc_id}/suggest-fields", response_model=SuggestFieldsResponse)
async def suggest_document_fields_api(
    doc_id: str,
    req: SuggestFieldsRequest,
) -> SuggestFieldsResponse:
    """Zero-shot AI document type identification & tailored extraction field recommendation."""
    doc = document_store.get(doc_id)
    if not doc or not doc.pdf_path.exists():
        raise HTTPException(status_code=404, detail="文档不存在或会话已过期，请重新上传")
    return await suggest_fields_for_document(doc, req.model_config_override)


@app.get("/api/v1/documents/{doc_id}/file")
async def get_document_file(doc_id: str) -> FileResponse:
    doc = document_store.get(doc_id)
    if not doc or not doc.pdf_path.exists():
        raise HTTPException(status_code=404, detail="文档不存在或会话已过期，请重新上传")
    return FileResponse(
        path=doc.pdf_path,
        media_type="application/pdf",
        filename=doc.filename,
    )


@app.get("/api/v1/documents/{doc_id}/extractions", response_model=list[FieldExtractionResult])
async def get_document_extractions(doc_id: str) -> list[FieldExtractionResult]:
    doc = document_store.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在或会话已过期")
    return list(doc.extractions.values())


@app.post("/api/v1/documents/{doc_id}/extract")
async def extract_fields_sse(doc_id: str, req: ExtractRequest) -> StreamingResponse:
    doc = document_store.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在或会话已过期，请重新上传")
    if not req.fields:
        raise HTTPException(status_code=400, detail="请至少填写一个提取字段")

    async def event_generator():
        async for evt in run_extraction_stream(
            doc=doc,
            fields=req.fields,
            model_cfg=req.model_config_override,
            top_k_chunks=req.top_k_chunks,
            incremental=req.incremental,
        ):
            event_name = evt["event"]
            payload = json.dumps(evt["data"], ensure_ascii=False)
            yield f"event: {event_name}\ndata: {payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.patch("/api/v1/documents/{doc_id}/fields/{field_id}", response_model=FieldExtractionResult)
async def patch_field_result(
    doc_id: str,
    field_id: str,
    req: PatchFieldRequest,
) -> FieldExtractionResult:
    doc = document_store.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    existing = doc.extractions.get(field_id)
    if not existing:
        raise HTTPException(status_code=404, detail="字段结果不存在")

    if req.color is not None:
        existing.color = req.color

    # Promote an alternative candidate to primary
    if req.promote_alternative_index is not None:
        idx = req.promote_alternative_index
        if 0 <= idx < len(existing.alternatives):
            chosen = existing.alternatives.pop(idx)
            if existing.primary is not None:
                existing.alternatives.insert(0, existing.primary)
            existing.primary = chosen
            existing.status = "found"

    # Manual value edit or manual bounding-box binding from right PDF pane
    if req.value is not None or req.page_no is not None or req.bboxes is not None:
        if existing.primary is None:
            from app.schemas import EvidenceItem

            existing.primary = EvidenceItem(value=req.value or "", page_no=req.page_no)
        if req.value is not None:
            existing.primary.value = req.value.strip()
            existing.primary.verification_status = "verified"
            existing.primary.verification_note = "已人工确认"
            if any(k in existing.field_name for k in ("金额", "价", "保证金", "预算", "限价")):
                st, note = verify_amount_consistency(existing.primary.value, existing.primary.exact_quote)
                if note:
                    existing.primary.verification_status = st  # type: ignore[assignment]
                    existing.primary.verification_note = f"{note}（人工编辑）"
        if req.page_no is not None:
            existing.primary.page_no = req.page_no
        if req.exact_quote is not None:
            existing.primary.exact_quote = req.exact_quote
        if req.bboxes is not None:
            existing.primary.bboxes = req.bboxes
            existing.primary.verification_status = "verified"
            existing.primary.verification_note = "已手动框选绑定原文坐标"
        existing.status = "found" if existing.primary.value else "not_found"

    doc.extractions[field_id] = existing
    return existing


@app.post("/api/v1/documents/{doc_id}/export-pdf")
async def export_document_pdf(doc_id: str, req: ExportPdfRequest) -> Response:
    doc = document_store.get(doc_id)
    if not doc or not doc.pdf_path.exists():
        raise HTTPException(status_code=404, detail="文档不存在或会话已过期")

    pdf_bytes = export_annotated_pdf(doc, req)
    stem = Path(doc.filename).stem
    out_name = f"{stem}_要素标注版.pdf"
    encoded_name = quote(out_name)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{encoded_name}",
            "Cache-Control": "no-store",
        },
    )


def _mount_frontend_spa() -> None:
    """Serve built Vue 3 SPA directly from FastAPI when running in single-container mode (e.g. HF Spaces)."""
    from fastapi.staticfiles import StaticFiles

    candidates: list[Path] = []
    if settings.static_dir:
        candidates.append(Path(settings.static_dir))
    candidates.append(Path(__file__).resolve().parents[1] / "static")
    candidates.append(Path("/app/static"))
    candidates.append(Path(__file__).resolve().parents[2] / "frontend" / "dist")

    dist_dir = next((p for p in candidates if p.is_dir() and (p / "index.html").is_file()), None)
    if not dist_dir:
        return

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    index_html = dist_dir / "index.html"

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(dist_dir.resolve())):
            return FileResponse(path=candidate)
        return FileResponse(path=index_html)


_mount_frontend_spa()
