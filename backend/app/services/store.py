from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.config import settings
from app.schemas import (
    DocumentStats,
    FieldExtractionResult,
    FieldInput,
    FieldTemplate,
    ParsedPage,
    TocEntry,
)


@dataclass
class TextChunk:
    chunk_id: str
    page_no: int
    secondary_page_no: int | None  # When cross-page stitched
    text: str
    compact_text: str  # De-spaced CJK text for high-recall tokenization
    section_title: str = ""
    is_blank_template: bool = False
    is_summary_zone: bool = False
    data_density: float = 0.0


@dataclass
class DocumentProfile:
    doc_type_hint: str = ""
    opening_preview: str = ""  # Compact preview of cover + opening summary pages
    section_outline: list[str] = field(default_factory=list)  # e.g. ["P5: 第一章 招标公告", ...]
    golden_pages: list[int] = field(default_factory=list)
    template_pages: set[int] = field(default_factory=set)


@dataclass
class CachedDocument:
    doc_id: str
    filename: str
    pdf_path: Path
    stats: DocumentStats
    toc: list[TocEntry]
    pages: list[ParsedPage]
    is_indexed: bool = False
    profile: DocumentProfile = field(default_factory=DocumentProfile)
    chunks: list[TextChunk] = field(default_factory=list)
    # Cached BM25 / token structures so subsequent incremental queries take < 5ms
    word_corpus: list[list[str]] = field(default_factory=list)
    char_ngram_corpus: list[list[str]] = field(default_factory=list)
    # In-memory dense embedding cache keyed by (embedding_base_url, embedding_model)
    chunk_embeddings: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    # Latest extraction results keyed by field_id
    extractions: dict[str, FieldExtractionResult] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)


DEFAULT_TEMPLATES: list[FieldTemplate] = [
    FieldTemplate(
        template_id="universal_zero_shot",
        name="通用合同/招投标（0样本自适应）",
        description="自动适配已签合同、招标文件、采购单、协议等任意文档，无需区分阶段",
        fields=[
            FieldInput(
                field_id="f_project_name",
                name="项目/合同名称",
                hint="",
                color="#0284C7",
            ),
            FieldInput(
                field_id="f_amount",
                name="核心金额（合同总价/估算价/最高限价）",
                hint="自动识别签约总价、合同估算价、最高投标限价或采购预算，并注明金额性质",
                color="#F59E0B",
            ),
            FieldInput(
                field_id="f_party_a",
                name="甲方/招标人/采购人",
                hint="发包方、采购人、招标人或委托方名称",
                color="#2563EB",
            ),
            FieldInput(
                field_id="f_party_b",
                name="乙方/供应商/代理机构",
                hint="已签约提取乙方/承包人；未开标招标文件可提取招标代理机构并注明角色",
                color="#0D9488",
            ),
            FieldInput(
                field_id="f_deposit",
                name="保证金（投标/履约/质保金）",
                hint="投标保证金、履约保证金或质量保证金金额/比例",
                color="#EA580C",
            ),
            FieldInput(
                field_id="f_address",
                name="建设/交付/履约地点",
                hint="项目实施地点、建设地点或交货地址",
                color="#7C3AED",
            ),
            FieldInput(
                field_id="f_person",
                name="联系人/项目负责人",
                hint="项目联系人、项目经理或授权代表姓名",
                color="#059669",
            ),
            FieldInput(
                field_id="f_period",
                name="工期/服务期/保修期",
                hint="计划工期、交付期限、缺陷责任期或免费质保期",
                color="#DC2626",
            ),
        ],
    ),
    FieldTemplate(
        template_id="commercial_contract",
        name="已签商业合同要素",
        description="适用于采购、服务、工程及销售合同的签约金额、甲乙方、付款与违约责任提取",
        fields=[
            FieldInput(
                field_id="f_c_amount",
                name="合同总金额",
                hint="含税总价或签约总金额",
                color="#F59E0B",
            ),
            FieldInput(
                field_id="f_c_party_a",
                name="甲方公司名称",
                hint="采购方/发包方/委托方完整名称",
                color="#2563EB",
            ),
            FieldInput(
                field_id="f_c_party_b",
                name="乙方公司名称",
                hint="供应方/承包方/受托方完整名称",
                color="#0D9488",
            ),
            FieldInput(
                field_id="f_c_address",
                name="交付/履约地址",
                hint="项目实施地点或交货地址",
                color="#7C3AED",
            ),
            FieldInput(
                field_id="f_c_person",
                name="项目负责人/联系人姓名",
                hint="甲方或乙方指定的项目经理、授权代表或联系人",
                color="#059669",
            ),
            FieldInput(
                field_id="f_c_warranty",
                name="质保期/服务期限",
                hint="免费质保年限、保修期或合同履行期限",
                color="#DC2626",
            ),
        ],
    ),
    FieldTemplate(
        template_id="bidding_document",
        name="政企招标文件专项",
        description="适用于施工/货物/服务公开招标或磋商文件，重点提取限价、估算价、保证金、工期与资格要求",
        fields=[
            FieldInput(
                field_id="f_b_limit",
                name="最高投标限价/合同估算价",
                hint="最高投标限价、拦标价、控制价或合同估算价/预算金额",
                color="#F59E0B",
            ),
            FieldInput(
                field_id="f_b_deposit",
                name="投标保证金",
                hint="实际应缴纳的投标保证金金额",
                color="#EA580C",
            ),
            FieldInput(
                field_id="f_b_buyer",
                name="招标人/采购人名称",
                hint="项目业主或招标单位全称",
                color="#2563EB",
            ),
            FieldInput(
                field_id="f_b_agency",
                name="招标代理机构",
                hint="采购/招标代理公司全称",
                color="#0D9488",
            ),
            FieldInput(
                field_id="f_b_deadline",
                name="投标截止/开标时间",
                hint="递交投标文件截止时间或开标日期",
                color="#0284C7",
            ),
            FieldInput(
                field_id="f_b_duration",
                name="计划工期/交货期",
                hint="计划施工工期或服务履行期限",
                color="#DC2626",
            ),
            FieldInput(
                field_id="f_b_addr",
                name="建设地点/实施地点",
                hint="项目建设地点或交付地址",
                color="#7C3AED",
            ),
            FieldInput(
                field_id="f_b_qual",
                name="投标人资质要求",
                hint="企业施工/服务资质等级及项目经理资格要求",
                color="#059669",
            ),
        ],
    ),
]


class DocumentStore:
    def __init__(self) -> None:
        self._docs: dict[str, CachedDocument] = {}
        self._templates: list[FieldTemplate] = list(DEFAULT_TEMPLATES)

    def create_doc_id(self) -> str:
        return f"doc_{uuid.uuid4().hex[:10]}"

    def save(self, doc: CachedDocument) -> None:
        self._cleanup_expired()
        self._docs[doc.doc_id] = doc

    def get(self, doc_id: str) -> CachedDocument | None:
        doc = self._docs.get(doc_id)
        if doc:
            doc.last_accessed = time.time()
        return doc

    def list_templates(self) -> list[FieldTemplate]:
        return list(self._templates)

    def save_template(self, tpl: FieldTemplate) -> FieldTemplate:
        for idx, existing in enumerate(self._templates):
            if existing.template_id == tpl.template_id:
                self._templates[idx] = tpl
                return tpl
        self._templates.append(tpl)
        return tpl

    def _cleanup_expired(self) -> None:
        now = time.time()
        expired = [
            doc_id
            for doc_id, doc in self._docs.items()
            if now - doc.last_accessed > settings.session_ttl_seconds
        ]
        for doc_id in expired:
            doc = self._docs.pop(doc_id, None)
            if doc and doc.pdf_path.exists():
                try:
                    doc.pdf_path.unlink()
                except OSError:
                    pass


document_store = DocumentStore()
