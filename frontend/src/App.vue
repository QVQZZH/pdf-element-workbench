<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import {
  exportAnnotatedPdfBlob, extractFieldsStream, getDefaultModelConfig, getOriginalPdfUrl,
  listTemplates, loadSampleDocument, patchFieldResult, saveTemplate, suggestDocumentFields, uploadPdfDocument,
} from './api/client'
import LeftWorkbench from './components/LeftWorkbench.vue'
import ModelConfigModal from './components/ModelConfigModal.vue'
import RightPdfViewer from './components/RightPdfViewer.vue'
import TopBar from './components/TopBar.vue'
import type {
  BBox, EvidenceItem, FieldExtractionResult, FieldInput, FieldTemplate,
  JumpTarget, ModelConfig, ProgressEventData, UploadDocumentResponse,
} from './types/api'

const STORAGE_MODEL_KEY = 'pdf_workbench_model_config_v1'

const docInfo = ref<UploadDocumentResponse | null>(null)
const uploading = ref(false)
const suggestingFields = ref(false)
const docSummaryNote = ref('')
const viewMode = ref<'interactive' | 'exported'>('interactive')
const templates = ref<FieldTemplate[]>([])
const activeTemplateId = ref('universal_zero_shot')
const fields = ref<FieldInput[]>([])
const resultsMap = ref<Record<string, FieldExtractionResult>>({})
const extracting = ref(false)
const progress = ref<ProgressEventData | null>(null)
const lastElapsedMs = ref<number | null>(null)
const activeFieldId = ref<string | null>(null)
const jumpTarget = ref<JumpTarget | null>(null)
const drawingFieldId = ref<string | null>(null)
const modelModalOpen = ref(false)
const exporting = ref(false)
const exportedPdfUrl = ref<string | null>(null)
const toastMessage = ref('')
const leftWidth = ref(450)
const isDraggingSplit = ref(false)
let toastTimer: number | null = null

const modelConfig = ref<ModelConfig>({
  engine_mode: 'openai', llm_base_url: 'http://127.0.0.1:8003/v1', llm_api_key: 'EMPTY', llm_model: 'Qwen3-8B',
  temperature: 0, max_tokens: 2500, disable_thinking: true, embedding_base_url: '', embedding_api_key: 'EMPTY',
  embedding_model: 'Qwen3-Embedding-0.6B', reranker_url: '', reranker_api_key: 'EMPTY', reranker_model: 'Qwen3-Reranker-0.6B',
  ocr_service_url: '', complex_table_mode: 'auto', vl_base_url: '', vl_api_key: 'EMPTY', vl_model: 'PaddleOCR-VL-1.8', mineru_url: '',
})

const pdfUrl = computed(() => (docInfo.value ? getOriginalPdfUrl(docInfo.value.doc_id) : null))
const resultsList = computed(() => fields.value.map((f) => resultsMap.value[f.field_id]).filter((r): r is FieldExtractionResult => Boolean(r)))
const drawingFieldName = computed(() => fields.value.find((f) => f.field_id === drawingFieldId.value)?.name || '')

function showToast(msg: string) {
  toastMessage.value = msg
  if (toastTimer) window.clearTimeout(toastTimer)
  toastTimer = window.setTimeout(() => { toastMessage.value = '' }, 3400)
}

function revokeExportUrl() {
  if (exportedPdfUrl.value) {
    URL.revokeObjectURL(exportedPdfUrl.value)
    exportedPdfUrl.value = null
  }
}

function resetSessionForDoc() {
  resultsMap.value = {}
  lastElapsedMs.value = null
  docSummaryNote.value = ''
  viewMode.value = 'interactive'
  revokeExportUrl()
}

onMounted(async () => {
  try {
    const saved = localStorage.getItem(STORAGE_MODEL_KEY)
    modelConfig.value = saved ? { ...modelConfig.value, ...JSON.parse(saved) } : await getDefaultModelConfig()
  } catch { /* keep defaults */ }
  try {
    templates.value = await listTemplates()
    if (templates.value.length > 0) applyTemplate(templates.value[0])
  } catch (err) {
    showToast(err instanceof Error ? err.message : '加载默认模板失败')
  }
})

function applyTemplate(tpl: FieldTemplate) {
  activeTemplateId.value = tpl.template_id
  fields.value = tpl.fields.map((f) => ({ ...f }))
}

async function handleSaveCustomTemplate(name: string) {
  const valid = fields.value.filter((f) => f.name.trim())
  if (!valid.length) return
  try {
    const saved = await saveTemplate({ template_id: `custom_${Date.now().toString(36)}`, name, description: '用户工作台自定义模板', fields: valid })
    templates.value = [...templates.value, saved]
    activeTemplateId.value = saved.template_id
    showToast(`已保存自定义模板「${name}」`)
  } catch (err) { showToast(err instanceof Error ? err.message : '保存模板失败') }
}

function handleSaveModelConfig(cfg: ModelConfig) {
  modelConfig.value = cfg
  localStorage.setItem(STORAGE_MODEL_KEY, JSON.stringify(cfg))
  showToast(cfg.engine_mode === 'openai' ? `已启用 0 样本大模型模式：${cfg.llm_model}` : '已切换至本地快速试跑模式')
}

async function mountDoc(loader: () => Promise<UploadDocumentResponse>, msgFn: (info: UploadDocumentResponse) => string) {
  uploading.value = true
  resetSessionForDoc()
  try {
    const info = await loader()
    docInfo.value = info
    showToast(msgFn(info))
  } catch (err) { showToast(err instanceof Error ? err.message : '文档加载失败') }
  finally { uploading.value = false }
}

const handleUploadFile = (file: File) => mountDoc(
  () => uploadPdfDocument(file, modelConfig.value.ocr_service_url),
  (info) => `已秒级挂载（共 ${info.stats.total_pages} 页 · ${info.stats.upload_elapsed_ms}ms，零预解析浪费）`,
)
const handleLoadSample = () => mountDoc(loadSampleDocument, () => '已挂载 10 页示例合同（按需懒加载模式）')

async function handleAutoSuggestFields() {
  if (!docInfo.value) return
  suggestingFields.value = true
  try {
    const res = await suggestDocumentFields(docInfo.value.doc_id, modelConfig.value)
    if (res.suggested_fields.length > 0) {
      fields.value = res.suggested_fields
      activeTemplateId.value = ''
      resultsMap.value = {}
    }
    docInfo.value = { ...docInfo.value, stats: { ...docInfo.value.stats, parse_mode: 'indexed', detected_doc_type: res.doc_type } }
    docSummaryNote.value = `识别文种：【${res.doc_type}】${res.summary ? ' — ' + res.summary : ''}`
    showToast(`已自动适配「${res.doc_type}」的 ${res.suggested_fields.length} 个关键字段`)
  } catch (err) { showToast(err instanceof Error ? err.message : '智能识别字段失败') }
  finally { suggestingFields.value = false }
}

async function handleRunExtract(incremental: boolean) {
  if (!docInfo.value) return
  const validFields = fields.value.filter((f) => f.name.trim())
  if (!validFields.length) return showToast('请至少填写一个提取字段')

  extracting.value = true
  progress.value = { stage: 'init', percent: 5, message: '正在启动按需骨架扫描与 0 样本提取...' }
  if (!incremental) resultsMap.value = {}
  revokeExportUrl()

  try {
    await extractFieldsStream(docInfo.value.doc_id, validFields, modelConfig.value, incremental, {
      onProgress: (p) => { progress.value = p },
      onDocStats: (payload) => {
        if (docInfo.value) docInfo.value = { ...docInfo.value, stats: payload.stats, toc: payload.toc.length ? payload.toc : docInfo.value.toc }
      },
      onFieldResult: (res) => { resultsMap.value = { ...resultsMap.value, [res.field_id]: res } },
      onDone: (summary) => {
        lastElapsedMs.value = summary.total_elapsed_ms
        progress.value = { stage: 'done', percent: 100, message: '全部要素提取与坐标锚定完成' }
        const first = validFields.map((f) => resultsMap.value[f.field_id]).find((r) => r?.status === 'found' && r.primary?.page_no)
        if (first?.primary?.page_no) handleJumpEvidence({ fieldId: first.field_id, ev: first.primary })
      },
    })
    showToast('提取完成！点击任意 Pxx 标签即可在右侧定位高亮')
  } catch (err) { showToast(err instanceof Error ? err.message : '提取失败，请检查模型配置') }
  finally { extracting.value = false }
}

function handleJumpEvidence(p: { fieldId: string; ev: EvidenceItem; isAlt?: boolean; altIndex?: number }) {
  if (!p.ev.page_no) return
  viewMode.value = 'interactive'
  activeFieldId.value = p.fieldId
  jumpTarget.value = { pageNo: p.ev.page_no, fieldId: p.fieldId, bboxes: p.ev.bboxes, nonce: Date.now(), isAlternative: p.isAlt, altIndex: p.altIndex }
}

async function applyFieldPatch(fieldId: string, body: Parameters<typeof patchFieldResult>[2], okMsg: (u: FieldExtractionResult) => string) {
  if (!docInfo.value) return
  try {
    const updated = await patchFieldResult(docInfo.value.doc_id, fieldId, body)
    resultsMap.value = { ...resultsMap.value, [updated.field_id]: updated }
    revokeExportUrl()
    showToast(okMsg(updated))
    return updated
  } catch (err) { showToast(err instanceof Error ? err.message : '更新失败') }
}

async function handlePromoteAlternative(p: { fieldId: string; altIndex: number }) {
  const u = await applyFieldPatch(p.fieldId, { promote_alternative_index: p.altIndex }, (r) => `已切换为「${r.field_name}」最终结果`)
  if (u?.primary?.page_no) handleJumpEvidence({ fieldId: u.field_id, ev: u.primary })
}
const handleEditValue = (p: { fieldId: string; newValue: string }) => applyFieldPatch(p.fieldId, { value: p.newValue }, () => '已保存人工修正值')
async function handleManualBind(p: { fieldId: string; pageNo: number; bbox: BBox }) {
  await applyFieldPatch(p.fieldId, { page_no: p.pageNo, bboxes: [p.bbox] }, (r) => `已手动绑定「${r.field_name}」到 P${p.pageNo}`)
  drawingFieldId.value = null
}

function handleSelectFieldFromPdf(fieldId: string) {
  activeFieldId.value = fieldId
  document.getElementById(`result-card-${fieldId}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
}

async function ensureExportedPdf(): Promise<string | null> {
  if (!docInfo.value) return null
  exporting.value = true
  try {
    const blob = await exportAnnotatedPdfBlob(docInfo.value.doc_id, resultsList.value)
    revokeExportUrl()
    return (exportedPdfUrl.value = URL.createObjectURL(blob))
  } catch (err) {
    showToast(err instanceof Error ? err.message : '合成标注 PDF 失败')
    return null
  } finally { exporting.value = false }
}

async function handleSwitchViewMode(mode: 'interactive' | 'exported') {
  viewMode.value = mode
  if (mode === 'exported' && !exportedPdfUrl.value && docInfo.value) await ensureExportedPdf()
}

async function handleExportPdfDownload() {
  const url = exportedPdfUrl.value || (await ensureExportedPdf())
  if (!url || !docInfo.value) return
  Object.assign(document.createElement('a'), { href: url, download: `${docInfo.value.filename.replace(/\.pdf$/i, '')}_要素标注版.pdf` }).click()
  showToast('已开始下载带首页摘要与原页高亮的标注 PDF')
}

function handleExportJson() {
  if (!docInfo.value || !resultsList.value.length) return
  const blob = new Blob([JSON.stringify({ filename: docInfo.value.filename, stats: docInfo.value.stats, exported_at: new Date().toISOString(), fields: resultsList.value }, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  Object.assign(document.createElement('a'), { href: url, download: `${docInfo.value.filename.replace(/\.pdf$/i, '')}_要素提取结果.json` }).click()
  URL.revokeObjectURL(url)
}

function startSplitResize(evt: MouseEvent) {
  evt.preventDefault()
  isDraggingSplit.value = true
  const onMove = (e: MouseEvent) => { leftWidth.value = Math.max(360, Math.min(680, e.clientX)) }
  const onUp = () => {
    isDraggingSplit.value = false
    window.removeEventListener('mousemove', onMove)
    window.removeEventListener('mouseup', onUp)
  }
  window.addEventListener('mousemove', onMove)
  window.addEventListener('mouseup', onUp)
}

onBeforeUnmount(() => {
  revokeExportUrl()
  if (toastTimer) window.clearTimeout(toastTimer)
})
</script>

<template>
  <div class="app-shell">
    <TopBar :doc-info="docInfo" :model-config="modelConfig" :view-mode="viewMode" :has-results="resultsList.length > 0" :exporting="exporting"
      @update:view-mode="handleSwitchViewMode" @open-model-config="modelModalOpen = true" @export-pdf="handleExportPdfDownload" @export-json="handleExportJson" />
    <div class="workspace-split">
      <LeftWorkbench :style="{ width: `${leftWidth}px`, flexBasis: `${leftWidth}px`, flexShrink: 0 }"
        :doc-info="docInfo" :model-config="modelConfig" :uploading="uploading" :suggesting-fields="suggestingFields" :doc-summary-note="docSummaryNote"
        :templates="templates" :active-template-id="activeTemplateId" :fields="fields" :results-map="resultsMap" :extracting="extracting"
        :progress="progress" :last-elapsed-ms="lastElapsedMs" :active-field-id="activeFieldId" :drawing-field-id="drawingFieldId"
        @upload-file="handleUploadFile" @load-sample="handleLoadSample" @auto-suggest-fields="handleAutoSuggestFields" @open-model-config="modelModalOpen = true"
        @apply-template="applyTemplate" @save-custom-template="handleSaveCustomTemplate" @update:fields="fields = $event" @run-extract="handleRunExtract"
        @jump-evidence="handleJumpEvidence" @promote-alternative="handlePromoteAlternative" @edit-value="handleEditValue" @toggle-draw-mode="drawingFieldId = $event" />
      <div class="split-resizer" :class="{ dragging: isDraggingSplit }" title="拖拽调整左右分栏宽度" @mousedown="startSplitResize" />
      <RightPdfViewer :doc-info="docInfo" :pdf-url="pdfUrl" :view-mode="viewMode" :exported-pdf-url="exportedPdfUrl" :exporting="exporting"
        :results="resultsList" :jump-target="jumpTarget" :drawing-field-id="drawingFieldId" :drawing-field-name="drawingFieldName"
        @select-field="handleSelectFieldFromPdf" @manual-bind="handleManualBind" @cancel-draw="drawingFieldId = null"
        @refresh-export="ensureExportedPdf" @download-export="handleExportPdfDownload" @load-sample="handleLoadSample" />
    </div>
    <ModelConfigModal :open="modelModalOpen" :model-value="modelConfig" @close="modelModalOpen = false" @save="handleSaveModelConfig" />
    <div v-if="toastMessage" class="toast" role="status">{{ toastMessage }}</div>
  </div>
</template>
