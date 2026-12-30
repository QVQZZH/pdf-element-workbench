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
    line_ids: list[str]
    text: str
    annotated_text: str  # With [P31-L09] line anchors
    section_title: str = ""


@dataclass
class CachedDocument:
    doc_id: str
    filename: str
    pdf_path: Path
    stats: DocumentStats
    toc: list[TocEntry]
    pages: list[ParsedPage]
    chunks: list[TextChunk] = field(default_factory=list)
    # In-memory dense embedding cache keyed by (embedding_base_url, embedding_model)
    chunk_embeddings: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    # Latest extraction results keyed by field_id
    extractions: dict[str, FieldExtractionResult] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)


DEFAULT_TEMPLATES: list[FieldTemplate] = [
    FieldTemplate(
        template_id="commercial_contract",
        name="商业合同核心要素",
        description="适用于采购、服务、工程及销售合同的金额、主体、履约期限与关键责任提取",
        fields=[
            FieldInput(
                field_id="f_amount",
                name="合同总金额",
                hint="含税总价或签约总金额，排除投标保证金、预算金额和分项单价",
                color="#F59E0B",
            ),
            FieldInput(
                field_id="f_party_a",
                name="甲方公司名称",
                hint="采购方/发包方/委托方完整企业名称",
                color="#2563EB",
            ),
            FieldInput(
                field_id="f_party_b",
                name="乙方公司名称",
                hint="供应方/承包方/受托方完整企业名称",
                color="#0D9488",
            ),
            FieldInput(
                field_id="f_address",
                name="交付/履约地址",
                hint="项目实施地点、交货地址或通信地址",
                color="#7C3AED",
            ),
            FieldInput(
                field_id="f_person",
                name="项目负责人/联系人姓名",
                hint="甲方或乙方指定的项目经理、授权代表或联系人姓名",
                color="#059669",
            ),
            FieldInput(
                field_id="f_warranty",
                name="质保期/服务期限",
                hint="免费质保年限、维保期或合同履行期限",
                color="#DC2626",
            ),
        ],
    ),
    FieldTemplate(
        template_id="bidding_document",
        name="政企招标文件核心要素",
        description="适用于公开招标/竞争性磋商文件，重点区分预算金额、最高限价、保证金与开标信息",
        fields=[
            FieldInput(
                field_id="f_budget",
                name="项目预算金额",
                hint="采购预算金额，注意与最高限价、保证金区分",
                color="#F59E0B",
            ),
            FieldInput(
                field_id="f_max_price",
                name="最高投标限价",
                hint="最高限价/拦标价/控制价",
                color="#EA580C",
            ),
            FieldInput(
                field_id="f_deposit",
                name="投标保证金",
                hint="投标保证金金额及缴纳要求",
                color="#D97706",
            ),
            FieldInput(
                field_id="f_buyer",
                name="采购人/招标人名称",
                hint="招标单位全称",
                color="#2563EB",
            ),
            FieldInput(
                field_id="f_agency",
                name="采购代理机构",
                hint="招标代理机构全称",
                color="#0D9488",
            ),
            FieldInput(
                field_id="f_bid_addr",
                name="开标地点",
                hint="递交投标文件及开标的具体地址",
                color="#7C3AED",
            ),
            FieldInput(
                field_id="f_contact",
                name="项目联系人姓名",
                hint="采购人或代理机构项目经办人姓名",
                color="#059669",
            ),
        ],
    ),
    FieldTemplate(
        template_id="lease_agreement",
        name="房屋/设备租赁协议",
        description="提取租金总额、押金、租期、出租方/承租方及物业地址",
        fields=[
            FieldInput(
                field_id="f_rent",
                name="租金总额/月租金",
                hint="不含押金和物业费的租金标准",
                color="#F59E0B",
            ),
            FieldInput(
                field_id="f_security_deposit",
                name="租赁押金",
                hint="履约保证金/押金金额",
                color="#EA580C",
            ),
            FieldInput(
                field_id="f_lessor",
                name="出租方名称",
                hint="甲方/出租人名称",
                color="#2563EB",
            ),
            FieldInput(
                field_id="f_lessee",
                name="承租方名称",
                hint="乙方/承租人名称",
                color="#0D9488",
            ),
            FieldInput(
                field_id="f_property_addr",
                name="租赁标的物地址",
                hint="房屋坐落地址或设备存放地",
                color="#7C3AED",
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
