import type {
  BBox, DocumentStats, FieldExtractionResult, FieldInput, FieldTemplate,
  ModelConfig, ProgressEventData, SuggestFieldsResponse, TestConnectionResponse, TocEntry, UploadDocumentResponse,
} from '../types/api'

const API_BASE = '/api/v1'

async function apiReq<T>(path: string, init?: RequestInit, fallbackErr = '请求失败'): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, init)
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: `${fallbackErr} (${resp.status})` }))
    throw new Error(err.detail || `${fallbackErr} (${resp.status})`)
  }
  return resp.json()
}

const jsonInit = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const getDefaultModelConfig = () => apiReq<ModelConfig>('/config/defaults', undefined, '获取默认配置失败')
export const testModelConnection = (base_url: string, api_key: string, model: string) =>
  apiReq<TestConnectionResponse>('/models/test-connection', jsonInit('POST', { base_url, api_key, model }), '测试连接失败')
export const listTemplates = () => apiReq<FieldTemplate[]>('/templates', undefined, '加载模板失败')
export const saveTemplate = (tpl: FieldTemplate) => apiReq<FieldTemplate>('/templates', jsonInit('POST', tpl), '保存模板失败')
export const loadSampleDocument = () => apiReq<UploadDocumentResponse>('/documents/load-sample', { method: 'POST' }, '加载示例合同失败')
export const suggestDocumentFields = (docId: string, modelConfig: ModelConfig) =>
  apiReq<SuggestFieldsResponse>(`/documents/${docId}/suggest-fields`, jsonInit('POST', { model_config_override: modelConfig }), '智能识别字段失败')
export const getOriginalPdfUrl = (docId: string) => `${API_BASE}/documents/${docId}/file`

export async function uploadPdfDocument(file: File, ocrServiceUrl = ''): Promise<UploadDocumentResponse> {
  const form = new FormData()
  form.append('file', file)
  if (ocrServiceUrl.trim()) form.append('ocr_service_url', ocrServiceUrl.trim())
  return apiReq<UploadDocumentResponse>('/documents/upload', { method: 'POST', body: form }, '上传失败')
}

export interface StreamHandlers {
  onProgress: (data: ProgressEventData) => void
  onDocStats?: (payload: { stats: DocumentStats; toc: TocEntry[] }) => void
  onFieldResult: (result: FieldExtractionResult) => void
  onDone: (summary: { total_elapsed_ms: number; refined_complex_pages?: number[] }) => void
}

export async function extractFieldsStream(
  docId: string, fields: FieldInput[], modelConfig: ModelConfig, incremental: boolean, handlers: StreamHandlers, signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch(`${API_BASE}/documents/${docId}/extract`, {
    ...jsonInit('POST', { fields, model_config_override: modelConfig, top_k_chunks: 6, incremental }),
    signal,
  })
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: `抽取失败 (${resp.status})` }))
    throw new Error(err.detail || `抽取失败 (${resp.status})`)
  }
  if (!resp.body) throw new Error('浏览器不支持流式响应')

  const reader = resp.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buf = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    const parts = buf.split('\n\n')
    buf = parts.pop() || ''
    for (const blk of parts) {
      let evt = 'message', dataStr = ''
      for (const ln of blk.split('\n')) {
        if (ln.startsWith('event:')) evt = ln.slice(6).trim()
        else if (ln.startsWith('data:')) dataStr += ln.slice(5).trim()
      }
      if (!dataStr) continue
      const parsed = JSON.parse(dataStr)
      if (evt === 'progress') handlers.onProgress(parsed)
      else if (evt === 'doc_stats') handlers.onDocStats?.(parsed)
      else if (evt === 'field_result') handlers.onFieldResult(parsed)
      else if (evt === 'done') handlers.onDone(parsed)
    }
  }
}

export const patchFieldResult = (
  docId: string, fieldId: string,
  payload: { value?: string; page_no?: number; exact_quote?: string; bboxes?: BBox[]; promote_alternative_index?: number; color?: string },
) => apiReq<FieldExtractionResult>(`/documents/${docId}/fields/${fieldId}`, jsonInit('PATCH', payload), '更新字段失败')

export async function exportAnnotatedPdfBlob(docId: string, fields: FieldExtractionResult[], title = '关键要素提取摘要'): Promise<Blob> {
  const resp = await fetch(`${API_BASE}/documents/${docId}/export-pdf`, jsonInit('POST', { title, include_cover_page: true, include_highlights: true, include_labels: true, fields }))
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: `导出标注 PDF 失败 (${resp.status})` }))
    throw new Error(err.detail || '导出标注 PDF 失败')
  }
  return resp.blob()
}
