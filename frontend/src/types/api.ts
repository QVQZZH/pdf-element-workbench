export type BBox = [number, number, number, number]

export interface TocEntry {
  title: string
  page_no: number
  level: number
}

export interface DocumentStats {
  total_pages: number
  parse_mode: 'lazy_unparsed' | 'indexed'
  digital_pages: number
  ocr_pages: number
  ocr_processed_pages: number
  complex_table_pages: number
  upload_elapsed_ms: number
  parse_elapsed_ms: number
  detected_doc_type: string
}

export interface UploadDocumentResponse {
  doc_id: string
  filename: string
  stats: DocumentStats
  toc: TocEntry[]
  page_sizes: [number, number][]
}

export interface ModelConfig {
  engine_mode: 'openai' | 'local_demo'
  llm_base_url: string
  llm_api_key: string
  llm_model: string
  temperature: number
  max_tokens: number
  disable_thinking: boolean

  embedding_base_url: string
  embedding_api_key: string
  embedding_model: string

  reranker_url: string
  reranker_api_key: string
  reranker_model: string

  ocr_service_url: string

  complex_table_mode: 'auto' | 'vl' | 'mineru' | 'spatial'
  vl_base_url: string
  vl_api_key: string
  vl_model: string
  mineru_url: string
}

export interface FieldInput {
  field_id: string
  name: string
  hint: string
  color: string
}

export interface SuggestFieldsResponse {
  doc_type: string
  summary: string
  suggested_fields: FieldInput[]
}

export interface EvidenceItem {
  value: string
  normalized_value?: string | null
  page_no?: number | null
  line_ids: string[]
  exact_quote: string
  bboxes: BBox[]
  reason: string
  confidence: number
  verification_status: 'verified' | 'warning' | 'unverified'
  verification_note: string
}

export interface FieldExtractionResult {
  field_id: string
  field_name: string
  hint: string
  color: string
  status: 'found' | 'not_found' | 'error'
  not_found_reason?: string
  primary: EvidenceItem | null
  alternatives: EvidenceItem[]
  candidate_pages: number[]
  refined_complex_pages: number[]
  elapsed_ms: number
  error_message?: string | null
}

export interface FieldTemplate {
  template_id: string
  name: string
  description: string
  fields: FieldInput[]
}

export interface TestConnectionResponse {
  ok: boolean
  latency_ms: number
  message: string
  available_models: string[]
}

export interface ProgressEventData {
  stage: string
  percent: number
  message: string
}

export interface JumpTarget {
  pageNo: number
  fieldId: string
  bboxes: BBox[]
  nonce: number
  isAlternative?: boolean
  altIndex?: number
}
