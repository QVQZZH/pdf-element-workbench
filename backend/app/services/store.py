from __future__ import annotations
import time, uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
from app.config import settings
from app.schemas import DocumentStats, FieldExtractionResult, FieldInput, FieldTemplate, ParsedPage, TocEntry


@dataclass
class TextChunk:
    chunk_id: str; page_no: int; secondary_page_no: int | None; text: str; compact_text: str
    section_title: str = ""; is_blank_template: bool = False; is_summary_zone: bool = False; data_density: float = 0.0


@dataclass
class DocumentProfile:
    doc_type_hint: str = ""; opening_preview: str = ""
    section_outline: list[str] = field(default_factory=list)
    golden_pages: list[int] = field(default_factory=list)
    template_pages: set[int] = field(default_factory=set)
    toc_page_offset: int = 0


@dataclass
class CachedDocument:
    doc_id: str; filename: str; pdf_path: Path; stats: DocumentStats; toc: list[TocEntry]; pages: list[ParsedPage]
    is_indexed: bool = False; profile: DocumentProfile = field(default_factory=DocumentProfile)
    chunks: list[TextChunk] = field(default_factory=list); bm25_index: Any = None
    chunk_embeddings: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    extractions: dict[str, FieldExtractionResult] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time); last_accessed: float = field(default_factory=time.time)


def _mk_tpl(tid: str, name: str, desc: str, specs: list[tuple[str, str, str, str]]) -> FieldTemplate:
    return FieldTemplate(template_id=tid, name=name, description=desc, fields=[FieldInput(field_id=i, name=n, hint=h, color=c) for i, n, h, c in specs])


DEFAULT_TEMPLATES: list[FieldTemplate] = [
    _mk_tpl("universal_zero_shot", "通用合同/招投标（0样本自适应）", "自动适配已签合同、招标文件、采购单、协议等任意文档，无需区分阶段", [
        ("f_project_name", "项目/合同名称", "", "#0284C7"),
        ("f_amount", "核心金额（合同总价/估算价/最高限价）", "自动识别签约总价、合同估算价、最高投标限价或采购预算，并注明金额性质", "#F59E0B"),
        ("f_party_a", "甲方/招标人/采购人", "发包方、采购人、招标人或委托方名称", "#2563EB"),
        ("f_party_b", "乙方/供应商/代理机构", "已签约提取乙方/承包人；未开标招标文件可提取招标代理机构并注明角色", "#0D9488"),
        ("f_deposit", "保证金（投标/履约/质保金）", "投标保证金、履约保证金或质量保证金金额/比例", "#EA580C"),
        ("f_address", "建设/交付/履约地点", "项目实施地点、建设地点或交货地址", "#7C3AED"),
        ("f_person", "联系人/项目负责人", "项目联系人、项目经理或授权代表姓名", "#059669"),
        ("f_period", "工期/服务期/保修期", "计划工期、交付期限、缺陷责任期或免费质保期", "#DC2626"),
    ]),
    _mk_tpl("commercial_contract", "已签商业合同要素", "适用于采购、服务、工程及销售合同的签约金额、甲乙方、付款与违约责任提取", [
        ("f_c_amount", "合同总金额", "含税总价或签约总金额", "#F59E0B"),
        ("f_c_party_a", "甲方公司名称", "采购方/发包方/委托方完整名称", "#2563EB"),
        ("f_c_party_b", "乙方公司名称", "供应方/承包方/受托方完整名称", "#0D9488"),
        ("f_c_address", "交付/履约地址", "项目实施地点或交货地址", "#7C3AED"),
        ("f_c_person", "项目负责人/联系人姓名", "甲方或乙方指定的项目经理、授权代表或联系人", "#059669"),
        ("f_c_warranty", "质保期/服务期限", "免费质保年限、保修期或合同履行期限", "#DC2626"),
    ]),
    _mk_tpl("bidding_document", "政企招标文件专项", "适用于施工/货物/服务公开招标或磋商文件，重点提取限价、估算价、保证金、工期与资格要求", [
        ("f_b_limit", "最高投标限价/合同估算价", "最高投标限价、拦标价、控制价或合同估算价/预算金额", "#F59E0B"),
        ("f_b_deposit", "投标保证金", "实际应缴纳的投标保证金金额", "#EA580C"),
        ("f_b_buyer", "招标人/采购人名称", "项目业主或招标单位全称", "#2563EB"),
        ("f_b_agency", "招标代理机构", "采购/招标代理公司全称", "#0D9488"),
        ("f_b_deadline", "投标截止/开标时间", "递交投标文件截止时间或开标日期", "#0284C7"),
        ("f_b_duration", "计划工期/交货期", "计划施工工期或服务履行期限", "#DC2626"),
        ("f_b_addr", "建设地点/实施地点", "项目建设地点或交付地址", "#7C3AED"),
        ("f_b_qual", "投标人资质要求", "企业施工/服务资质等级及项目经理资格要求", "#059669"),
    ]),
]


class DocumentStore:
    def __init__(self) -> None:
        self._docs: dict[str, CachedDocument] = {}; self._templates: list[FieldTemplate] = list(DEFAULT_TEMPLATES)

    def create_doc_id(self) -> str:
        return f"doc_{uuid.uuid4().hex[:10]}"

    def save(self, doc: CachedDocument) -> None:
        now = time.time()
        for k in [k for k, d in self._docs.items() if now - d.last_accessed > settings.session_ttl_seconds]:
            if (old := self._docs.pop(k, None)) and old.pdf_path.exists():
                old.pdf_path.unlink(missing_ok=True)
        self._docs[doc.doc_id] = doc

    def get(self, doc_id: str) -> CachedDocument | None:
        if doc := self._docs.get(doc_id):
            doc.last_accessed = time.time()
        return doc

    def list_templates(self) -> list[FieldTemplate]:
        return list(self._templates)

    def save_template(self, tpl: FieldTemplate) -> FieldTemplate:
        for idx, ex in enumerate(self._templates):
            if ex.template_id == tpl.template_id:
                self._templates[idx] = tpl; return tpl
        self._templates.append(tpl); return tpl


document_store = DocumentStore()
