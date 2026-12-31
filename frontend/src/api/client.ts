import type {
  BBox,
  DocumentStats,
  FieldExtractionResult,
  FieldInput,
  FieldTemplate,
  ModelConfig,
  ProgressEventData,
  SuggestFieldsResponse,
  TestConnectionResponse,
  TocEntry,
  UploadDocumentResponse,
} from '../types/api'

const API_BASE = '/api/v1'

export async function getDefaultModelConfig(): Promise<ModelConfig> {
  const resp = await fetch(`${API_BASE}/config/defaults`)
  if (!resp.ok) throw new Error(`获取默认配置失败: ${resp.status}`)
  return resp.json()
}

export async function testModelConnection(
  base_url: string,
  api_key: string,
  model: string,
): Promise<TestConnectionResponse> {
  const resp = await fetch(`${API_BASE}/models/test-connection`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ base_url, api_key, model }),
  })
  if (!resp.ok) throw new Error(`测试连接请求失败: ${resp.status}`)
  return resp.json()
}

export async function listTemplates(): Promise<FieldTemplate[]> {
  const resp = await fetch(`${API_BASE}/templates`)
  if (!resp.ok) throw new Error(`加载模板失败: ${resp.status}`)
  return resp.json()
}

export async function saveTemplate(tpl: FieldTemplate): Promise<FieldTemplate> {
  const resp = await fetch(`${API_BASE}/templates`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(tpl),
  })
  if (!resp.ok) throw new Error(`保存模板失败: ${resp.status}`)
  return resp.json()
}

export async function uploadPdfDocument(
  file: File,
  ocrServiceUrl = '',
): Promise<UploadDocumentResponse> {
  const form = new FormData()
  form.append('file', file)
  if (ocrServiceUrl.trim()) {
    form.append('ocr_service_url', ocrServiceUrl.trim())
  }
  const resp = await fetch(`${API_BASE}/documents/upload`, {
    method: 'POST',
    body: form,
  })
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: `上传失败 (${resp.status})` }))
    throw new Error(err.detail || `上传失败 (${resp.status})`)
  }
  return resp.json()
}

export async function loadSampleDocument(): Promise<UploadDocumentResponse> {
  const resp = await fetch(`${API_BASE}/documents/load-sample`, { method: 'POST' })
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: `加载示例合同失败 (${resp.status})` }))
    throw new Error(err.detail || `加载示例合同失败`)
  }
  return resp.json()
}

export async function suggestDocumentFields(
  docId: string,
  modelConfig: ModelConfig,
): Promise<SuggestFieldsResponse> {
  const resp = await fetch(`${API_BASE}/documents/${docId}/suggest-fields`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_config_override: modelConfig }),
  })
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: `智能识别字段失败 (${resp.status})` }))
    throw new Error(err.detail || '智能识别字段失败')
  }
  return resp.json()
}

export function getOriginalPdfUrl(docId: string): string {
  return `${API_BASE}/documents/${docId}/file`
}

export interface StreamHandlers {
  onProgress: (data: ProgressEventData) => void
  onDocStats?: (payload: { stats: DocumentStats; toc: TocEntry[] }) => void
  onFieldResult: (result: FieldExtractionResult) => void
  onDone: (summary: { total_elapsed_ms: number; refined_complex_pages?: number[] }) => void
}

export async function extractFieldsStream(
  docId: string,
  fields: FieldInput[],
  modelConfig: ModelConfig,
  incremental: boolean,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch(`${API_BASE}/documents/${docId}/extract`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      fields,
      model_config_override: modelConfig,
      top_k_chunks: 6,
      incremental,
    }),
    signal,
  })
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: `抽取失败 (${resp.status})` }))
    throw new Error(err.detail || `抽取失败 (${resp.status})`)
  }
  if (!resp.body) throw new Error('浏览器不支持流式响应')

  const reader = resp.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    const parts = buffer.split('\n\n')
    buffer = parts.pop() || ''

    for (const rawBlock of parts) {
      let eventName = 'message'
      let dataStr = ''
      for (const line of rawBlock.split('\n')) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim()
        } else if (line.startsWith('data:')) {
          dataStr += line.slice(5).trim()
        }
      }
      if (!dataStr) continue
      const parsed = JSON.parse(dataStr)
      if (eventName === 'progress') {
        handlers.onProgress(parsed)
      } else if (eventName === 'doc_stats') {
        handlers.onDocStats?.(parsed)
      } else if (eventName === 'field_result') {
        handlers.onFieldResult(parsed)
      } else if (eventName === 'done') {
        handlers.onDone(parsed)
      }
    }
  }
}

export async function patchFieldResult(
  docId: string,
  fieldId: string,
  payload: {
    value?: string
    page_no?: number
    exact_quote?: string
    bboxes?: BBox[]
    promote_alternative_index?: number
    color?: string
  },
): Promise<FieldExtractionResult> {
  const resp = await fetch(`${API_BASE}/documents/${docId}/fields/${fieldId}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: `更新字段失败 (${resp.status})` }))
    throw new Error(err.detail || '更新字段失败')
  }
  return resp.json()
}

export async function exportAnnotatedPdfBlob(
  docId: string,
  fields: FieldExtractionResult[],
  title = '关键要素提取摘要',
): Promise<Blob> {
  const resp = await fetch(`${API_BASE}/documents/${docId}/export-pdf`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      title,
      include_cover_page: true,
      include_highlights: true,
      include_labels: true,
      fields,
    }),
  })
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: `导出标注 PDF 失败 (${resp.status})` }))
    throw new Error(err.detail || '导出标注 PDF 失败')
  }
  return resp.blob()
}
