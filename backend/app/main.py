from __future__ import annotations
import json, logging, time
from pathlib import Path
from urllib.parse import quote
import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse

from app.config import settings
from app.schemas import (
    EvidenceItem, ExportPdfRequest, ExtractRequest, FieldExtractionResult, FieldTemplate,
    ModelConfig, PatchFieldRequest, SuggestFieldsRequest, SuggestFieldsResponse,
    TestConnectionRequest, TestConnectionResponse, UploadDocumentResponse,
)
from app.services.extractor import run_extraction_stream
from app.services.parser import register_uploaded_pdf_lazy
from app.services.pdf_exporter import export_annotated_pdf
from app.services.retriever import build_openai_payload, format_conn_error, strip_compat_params, suggest_fields_for_document
from app.services.store import document_store
from app.utils.chinese_amount import verify_amount_consistency

logging.basicConfig(level=logging.INFO)
app = FastAPI(title=settings.app_name, version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


def apply_field_patch(existing: FieldExtractionResult, req: PatchFieldRequest) -> FieldExtractionResult:
    if req.color is not None:
        existing.color = req.color
    if req.promote_alternative_index is not None and 0 <= req.promote_alternative_index < len(existing.alternatives):
        chosen = existing.alternatives.pop(req.promote_alternative_index)
        if existing.primary is not None:
            existing.alternatives.insert(0, existing.primary)
        existing.primary = chosen
        existing.status = "found" if chosen.value else "not_found"

    if req.value is not None or req.page_no is not None or req.bboxes is not None:
        if existing.primary is None:
            existing.primary = EvidenceItem(value=req.value or "", page_no=req.page_no)
        if req.value is not None:
            existing.primary.value = req.value.strip()
            existing.primary.verification_status, existing.primary.verification_note = "verified", "已人工确认"
            if any(k in existing.field_name for k in ("金额", "价", "保证金", "预算", "限价")):
                st, note = verify_amount_consistency(existing.primary.value, existing.primary.exact_quote)
                if note:
                    existing.primary.verification_status, existing.primary.verification_note = st, f"{note}（人工编辑）"  # type: ignore[assignment]
        if req.page_no is not None:
            existing.primary.page_no = req.page_no
        if req.exact_quote is not None:
            existing.primary.exact_quote = req.exact_quote
        if req.bboxes is not None:
            existing.primary.bboxes = req.bboxes
            existing.primary.verification_status, existing.primary.verification_note = "verified", "已手动框选绑定原文坐标"
        existing.status = "found" if existing.primary.value else "not_found"
    return existing


def _require_doc(doc_id: str, check_file: bool = False):
    doc = document_store.get(doc_id)
    if not doc or (check_file and not doc.pdf_path.exists()):
        raise HTTPException(status_code=404, detail="文档不存在或会话已过期，请重新上传")
    return doc


def _to_upload_resp(cached) -> UploadDocumentResponse:
    document_store.save(cached)
    return UploadDocumentResponse(doc_id=cached.doc_id, filename=cached.filename, stats=cached.stats, toc=cached.toc, page_sizes=[(p.width, p.height) for p in cached.pages])


@app.get("/api/v1/health")
async def health() -> dict:
    return {"status": "ok", "app": settings.app_name}


@app.get("/api/v1/config/defaults", response_model=ModelConfig)
async def get_default_model_config() -> ModelConfig:
    mode = settings.default_engine_mode if settings.default_engine_mode in ("openai", "local_demo") else "openai"
    return ModelConfig(engine_mode=mode, **{k.removeprefix("default_"): v for k, v in settings.model_dump().items() if k.startswith("default_") and k != "default_engine_mode"})  # type: ignore[arg-type]


@app.post("/api/v1/models/test-connection", response_model=TestConnectionResponse)
async def test_model_connection(req: TestConnectionRequest) -> TestConnectionResponse:
    t0 = time.perf_counter()
    base = req.base_url.strip().rstrip("/")
    if not base:
        return TestConnectionResponse(ok=False, latency_ms=0, message="请填写 API Base URL")
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {req.api_key.strip()}"} if req.api_key else {})}
    chat_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    models_url = base if base.endswith("/models") else f"{base}/models"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=15.0), follow_redirects=True) as client:
            if mname := req.model.strip():
                payload = build_openai_payload(chat_url, mname, [{"role": "user", "content": "回复OK"}], max_tokens=8, temperature=0, json_mode=False)
                ping = await client.post(chat_url, headers=headers, json=payload)
                if ping.status_code == 400:
                    ping = await client.post(chat_url, headers=headers, json=strip_compat_params(payload))
                lat = int((time.perf_counter() - t0) * 1000)
                if ping.status_code == 200:
                    return TestConnectionResponse(ok=True, latency_ms=lat, message=f"连接成功！模型 {mname} 响应正常", available_models=[mname])
                return TestConnectionResponse(ok=False, latency_ms=lat, message=f"接口返回 HTTP {ping.status_code}：{ping.text[:220].replace(chr(10), ' ')}")
            resp = await client.get(models_url, headers=headers)
            lat = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                mids = [str(m["id"]) for m in (resp.json().get("data") or []) if isinstance(m, dict) and m.get("id")]
                return TestConnectionResponse(ok=True, latency_ms=lat, message=f"连接成功，发现 {len(mids)} 个可用模型" if mids else "连接成功", available_models=mids[:30])
            return TestConnectionResponse(ok=False, latency_ms=lat, message=f"/models 返回 HTTP {resp.status_code}：{resp.text[:180]}")
    except Exception as exc:
        return TestConnectionResponse(ok=False, latency_ms=int((time.perf_counter() - t0) * 1000), message=format_conn_error(exc))


@app.get("/api/v1/templates", response_model=list[FieldTemplate])
async def list_templates() -> list[FieldTemplate]:
    return document_store.list_templates()


@app.post("/api/v1/templates", response_model=FieldTemplate)
async def save_template(tpl: FieldTemplate) -> FieldTemplate:
    return document_store.save_template(tpl)


@app.post("/api/v1/documents/upload", response_model=UploadDocumentResponse)
async def upload_document(file: UploadFile = File(...), ocr_service_url: str = Form(default="")) -> UploadDocumentResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="目前仅支持上传 PDF 文件（.pdf）")
    if not (content := await file.read()):
        raise HTTPException(status_code=400, detail="上传的 PDF 文件为空")
    doc_id = document_store.create_doc_id()
    pdf_path = settings.storage_dir / f"{doc_id}.pdf"
    pdf_path.write_bytes(content)
    try:
        return _to_upload_resp(register_uploaded_pdf_lazy(doc_id=doc_id, filename=file.filename, pdf_path=pdf_path))
    except Exception as exc:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"PDF 文件读取失败：{exc}") from exc


@app.post("/api/v1/documents/load-sample", response_model=UploadDocumentResponse)
async def load_sample_document() -> UploadDocumentResponse:
    from scripts.generate_sample_pdf import generate_sample_contract_pdf

    doc_id = document_store.create_doc_id()
    return _to_upload_resp(register_uploaded_pdf_lazy(doc_id, "示例_智慧园区信息化系统采购与实施合同（含多金额与扫描报价页）.pdf", generate_sample_contract_pdf(settings.storage_dir / f"{doc_id}.pdf")))


@app.post("/api/v1/documents/{doc_id}/suggest-fields", response_model=SuggestFieldsResponse)
async def suggest_document_fields_api(doc_id: str, req: SuggestFieldsRequest) -> SuggestFieldsResponse:
    return await suggest_fields_for_document(_require_doc(doc_id, True), req.model_config_override)


@app.get("/api/v1/documents/{doc_id}/file")
async def get_document_file(doc_id: str) -> FileResponse:
    doc = _require_doc(doc_id, True)
    return FileResponse(path=doc.pdf_path, media_type="application/pdf", filename=doc.filename)


@app.get("/api/v1/documents/{doc_id}/extractions", response_model=list[FieldExtractionResult])
async def get_document_extractions(doc_id: str) -> list[FieldExtractionResult]:
    return list(_require_doc(doc_id).extractions.values())


@app.post("/api/v1/documents/{doc_id}/extract")
async def extract_fields_sse(doc_id: str, req: ExtractRequest) -> StreamingResponse:
    doc = _require_doc(doc_id)
    if not req.fields:
        raise HTTPException(status_code=400, detail="请至少填写一个提取字段")

    async def gen():
        async for evt in run_extraction_stream(doc, req.fields, req.model_config_override, req.top_k_chunks, req.incremental):
            yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'], ensure_ascii=False)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"})


@app.patch("/api/v1/documents/{doc_id}/fields/{field_id}", response_model=FieldExtractionResult)
async def patch_field_result(doc_id: str, field_id: str, req: PatchFieldRequest) -> FieldExtractionResult:
    doc = _require_doc(doc_id)
    if not (existing := doc.extractions.get(field_id)):
        raise HTTPException(status_code=404, detail="字段结果不存在")
    doc.extractions[field_id] = apply_field_patch(existing, req)
    return doc.extractions[field_id]


@app.post("/api/v1/documents/{doc_id}/export-pdf")
async def export_document_pdf(doc_id: str, req: ExportPdfRequest) -> Response:
    doc = _require_doc(doc_id, True)
    return Response(content=export_annotated_pdf(doc, req), media_type="application/pdf", headers={"Content-Disposition": f"inline; filename*=UTF-8''{quote(Path(doc.filename).stem + '_要素标注版.pdf')}", "Cache-Control": "no-store"})


def _mount_frontend_spa() -> None:
    from fastapi.staticfiles import StaticFiles

    cands = [*([Path(settings.static_dir)] if settings.static_dir else []), Path(__file__).resolve().parents[1] / "static", Path("/app/static"), Path(__file__).resolve().parents[2] / "frontend" / "dist"]
    if not (dist_dir := next((p for p in cands if p.is_dir() and (p / "index.html").is_file()), None)):
        return
    for sub in ("assets", "cmaps"):
        if (dist_dir / sub).is_dir():
            app.mount(f"/{sub}", StaticFiles(directory=str(dist_dir / sub)), name=sub)
    idx_html = dist_dir / "index.html"

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        cand = (dist_dir / full_path).resolve()
        return FileResponse(path=cand) if (full_path and cand.is_file() and str(cand).startswith(str(dist_dir.resolve()))) else FileResponse(path=idx_html)


_mount_frontend_spa()
