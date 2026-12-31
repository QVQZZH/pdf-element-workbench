<script setup lang="ts">
import {
  AlertTriangle, CheckCircle2, ChevronDown, ChevronRight, ClipboardList, Crosshair,
  FileUp, Pencil, Play, Plus, Save, Settings2, Sparkles, Trash2, Wand2, X, Zap,
} from 'lucide-vue-next'
import { computed, ref } from 'vue'
import type {
  EvidenceItem, FieldExtractionResult, FieldInput, FieldTemplate,
  ModelConfig, ProgressEventData, UploadDocumentResponse,
} from '../types/api'

const PALETTE = ['#F59E0B', '#2563EB', '#0D9488', '#7C3AED', '#059669', '#DC2626', '#EA580C', '#0284C7']

const props = defineProps<{
  docInfo: UploadDocumentResponse | null
  modelConfig: ModelConfig
  uploading: boolean
  suggestingFields: boolean
  docSummaryNote: string
  templates: FieldTemplate[]
  activeTemplateId: string
  fields: FieldInput[]
  resultsMap: Record<string, FieldExtractionResult>
  extracting: boolean
  progress: ProgressEventData | null
  lastElapsedMs: number | null
  activeFieldId: string | null
  drawingFieldId: string | null
}>()

const emit = defineEmits<{
  (e: 'uploadFile', file: File): void
  (e: 'loadSample'): void
  (e: 'autoSuggestFields'): void
  (e: 'openModelConfig'): void
  (e: 'applyTemplate', tpl: FieldTemplate): void
  (e: 'saveCustomTemplate', name: string): void
  (e: 'update:fields', fields: FieldInput[]): void
  (e: 'runExtract', incremental: boolean): void
  (e: 'jumpEvidence', payload: { fieldId: string; ev: EvidenceItem; isAlt?: boolean; altIndex?: number }): void
  (e: 'promoteAlternative', payload: { fieldId: string; altIndex: number }): void
  (e: 'editValue', payload: { fieldId: string; newValue: string }): void
  (e: 'toggleDrawMode', fieldId: string | null): void
}>()

const fileInputRef = ref<HTMLInputElement | null>(null)
const dragOver = ref(false)
const showBatchPaste = ref(false)
const batchText = ref('')
const expandedAlts = ref<Record<string, boolean>>({})
const editingFieldId = ref<string | null>(null)
const editingValue = ref('')

const orderedResults = computed(() => props.fields.map((f) => props.resultsMap[f.field_id]).filter((r): r is FieldExtractionResult => Boolean(r)))
const foundCount = computed(() => orderedResults.value.filter((r) => r.status === 'found' && r.primary).length)
const hasPendingIncremental = computed(() => orderedResults.value.length > 0 && props.fields.some((f) => {
  const r = props.resultsMap[f.field_id]
  return !r || r.field_name !== f.name || r.hint !== f.hint
}))

function onFileSelected(evt: Event) {
  const input = evt.target as HTMLInputElement
  if (input.files?.[0]) { emit('uploadFile', input.files[0]); input.value = '' }
}
function onDrop(evt: DragEvent) {
  dragOver.value = false
  const f = evt.dataTransfer?.files?.[0]
  if (f && f.name.toLowerCase().endsWith('.pdf')) emit('uploadFile', f)
}
function addField() {
  emit('update:fields', [...props.fields, { field_id: `f_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`, name: '', hint: '', color: PALETTE[props.fields.length % PALETTE.length] }])
}
function mutateField(idx: number, fn: (f: FieldInput) => void) {
  const copy = props.fields.map((f) => ({ ...f }))
  fn(copy[idx])
  emit('update:fields', copy)
}
function removeField(idx: number) {
  emit('update:fields', props.fields.filter((_, i) => i !== idx))
}
function applyBatchPaste() {
  const lines = batchText.value.split(/\r?\n/).map((l) => l.trim()).filter(Boolean)
  const seen = new Set(props.fields.map((f) => f.name.trim()))
  const added: FieldInput[] = []
  lines.forEach((line, i) => {
    const [rawName, rawHint] = line.split(/[：:｜|]/, 2)
    const name = rawName.trim()
    if (name && !seen.has(name)) {
      seen.add(name)
      added.push({ field_id: `f_${Date.now().toString(36)}_${i}`, name, hint: rawHint?.trim() || '', color: PALETTE[(props.fields.length + added.length) % PALETTE.length] })
    }
  })
  if (added.length) emit('update:fields', [...props.fields.filter((f) => f.name.trim()), ...added])
  batchText.value = ''
  showBatchPaste.value = false
}
function promptSaveTemplate() {
  const name = window.prompt('请输入自定义模板名称：')?.trim()
  if (name) emit('saveCustomTemplate', name)
}
function startEdit(res: FieldExtractionResult) {
  editingFieldId.value = res.field_id
  editingValue.value = res.primary?.value || ''
}
function commitEdit(fieldId: string) {
  if (editingFieldId.value === fieldId) { emit('editValue', { fieldId, newValue: editingValue.value }); editingFieldId.value = null }
}
</script>

<template>
  <aside class="left-pane">
    <div class="workbench-scroll">
      <section class="section-card">
        <div class="upload-box" :class="{ dragover: dragOver }" @dragover.prevent="dragOver = true" @dragleave.prevent="dragOver = false" @drop.prevent="onDrop">
          <div class="upload-box-top">
            <div>
              <div style="font-weight: 700; font-size: 13px; color: var(--ink-primary)">
                {{ docInfo ? '文档已秒级挂载（按需懒加载解析）' : '上传多页 PDF 文档（秒级挂载，零预解析浪费）' }}
              </div>
              <div class="upload-hint">上传时不跑全量解析与 OCR；仅在点击提取时按需扫描骨架并定位候选页坐标</div>
            </div>
            <input ref="fileInputRef" type="file" accept=".pdf,application/pdf" style="display: none" @change="onFileSelected" />
          </div>

          <div class="upload-actions">
            <button id="btn-upload-pdf" type="button" class="btn btn-primary btn-sm" :disabled="uploading" @click="fileInputRef?.click()">
              <FileUp :size="14" /> {{ uploading ? '读取中...' : docInfo ? '更换 PDF' : '选择 PDF 文件' }}
            </button>
            <button id="btn-load-sample" type="button" class="btn btn-sm" :disabled="uploading" @click="emit('loadSample')">
              <Sparkles :size="13" /> 加载 10 页示例合同
            </button>
            <button v-if="docInfo" id="btn-auto-suggest-fields" type="button" class="btn btn-sm"
              style="border-color: var(--accent-border); background: var(--accent-soft); color: var(--accent); font-weight: 600"
              :disabled="suggestingFields || extracting" @click="emit('autoSuggestFields')">
              <Wand2 :size="13" /> {{ suggestingFields ? '识别文种中...' : 'AI 识别文种并推荐字段' }}
            </button>
          </div>

          <div v-if="docInfo" class="parse-stats-row tabular-nums">
            <span class="mini-tag">共 {{ docInfo.stats.total_pages }} 页</span>
            <span v-if="docInfo.stats.parse_mode === 'lazy_unparsed'" class="mini-tag ok">
              <Zap :size="11" /> 懒加载待命（0 算力消耗 · 挂载 {{ docInfo.stats.upload_elapsed_ms }}ms）
            </span>
            <template v-else>
              <span v-if="docInfo.stats.detected_doc_type" class="mini-tag ok">{{ docInfo.stats.detected_doc_type }}</span>
              <span class="mini-tag">数字页 {{ docInfo.stats.digital_pages }}</span>
              <span v-if="docInfo.stats.ocr_pages > 0" class="mini-tag warn">扫描页 {{ docInfo.stats.ocr_pages }}（按需识别 {{ docInfo.stats.ocr_processed_pages }}）</span>
              <span class="mini-tag">骨架耗时 {{ (docInfo.stats.parse_elapsed_ms / 1000).toFixed(2) }}s</span>
            </template>
          </div>
          <div v-if="docSummaryNote" style="font-size: 11.5px; color: #1e40af; background: #eff6ff; padding: 6px 9px; border-radius: 6px; border: 1px solid #bfdbfe">{{ docSummaryNote }}</div>
        </div>
      </section>

      <section class="section-card">
        <div class="section-header">
          <span class="section-title">提取字段配置（0 样本任意自定义字段）</span>
          <div style="display: flex; gap: 4px">
            <button id="btn-batch-paste" type="button" class="btn btn-ghost btn-sm" @click="showBatchPaste = !showBatchPaste"><ClipboardList :size="13" /> 批量添加</button>
            <button type="button" class="btn btn-ghost btn-sm" @click="promptSaveTemplate"><Save :size="13" /> 存模板</button>
          </div>
        </div>

        <div class="template-bar">
          <button v-for="tpl in templates" :key="tpl.template_id" type="button" class="template-chip" :class="{ active: activeTemplateId === tpl.template_id }" :title="tpl.description" @click="emit('applyTemplate', tpl)">
            {{ tpl.name }}
          </button>
        </div>

        <div v-if="showBatchPaste" class="batch-paste-box">
          <textarea v-model="batchText" rows="4" class="textarea-std" placeholder="每行一个任意自定义字段（可用冒号附带说明），例如：&#10;最高投标限价&#10;计划工期&#10;安全生产费用比例" />
          <div style="display: flex; justify-content: flex-end; gap: 6px">
            <button type="button" class="btn btn-sm" @click="showBatchPaste = false">取消</button>
            <button type="button" class="btn btn-primary btn-sm" @click="applyBatchPaste">添加到字段列表</button>
          </div>
        </div>

        <div class="field-list">
          <div v-for="(field, idx) in fields" :key="field.field_id" class="field-row">
            <button type="button" class="color-swatch-btn" :style="{ backgroundColor: field.color }" title="切换高亮色" @click="mutateField(idx, (f) => f.color = PALETTE[(PALETTE.indexOf(f.color) + 1) % PALETTE.length])" />
            <input :value="field.name" class="input-bare name-input" placeholder="任意字段名（如：最高投标限价）" @input="mutateField(idx, (f) => f.name = ($event.target as HTMLInputElement).value)" />
            <input :value="field.hint" class="input-bare hint-input" placeholder="说明（选填，0样本自适应）" @input="mutateField(idx, (f) => f.hint = ($event.target as HTMLInputElement).value)" />
            <button type="button" class="btn btn-ghost btn-icon" title="删除" @click="removeField(idx)"><Trash2 :size="13" /></button>
          </div>
        </div>

        <button id="btn-add-field" type="button" class="btn btn-subtle btn-sm" @click="addField"><Plus :size="13" /> 添加任意自定义字段</button>

        <div v-if="modelConfig.engine_mode === 'local_demo'" style="display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 7px 10px; border-radius: 6px; background: var(--warning-soft); border: 1px solid #fde68a; font-size: 11.5px; color: #92400e">
          <span>当前为「本地规则试跑」，复杂长文档建议开启大模型 0 样本模式</span>
          <button type="button" class="btn btn-sm" style="padding: 2px 8px; font-size: 11.5px; font-weight: 600" @click="emit('openModelConfig')"><Settings2 :size="12" /> 配置大模型</button>
        </div>

        <div class="extract-action-bar">
          <button id="btn-run-extract" type="button" class="btn btn-primary extract-main-btn" :disabled="!docInfo || extracting || !fields.some((f) => f.name.trim())" @click="emit('runExtract', false)">
            <Play :size="14" /> {{ extracting ? '正在按需扫描与 0 样本抽取...' : '开始按需解析与 0 样本提取' }}
          </button>
          <button v-if="hasPendingIncremental && !extracting" id="btn-run-incremental" type="button" class="btn btn-sm" @click="emit('runExtract', true)">增量提取新字段</button>
        </div>

        <div v-if="extracting && progress" class="progress-panel">
          <div class="progress-top"><span>{{ progress.message }}</span><span class="tabular-nums">{{ progress.percent }}%</span></div>
          <div class="progress-track"><div class="progress-fill" :style="{ width: `${progress.percent}%` }" /></div>
        </div>
      </section>

      <div class="section-divider" />

      <section class="section-card">
        <div class="section-header">
          <span class="section-title">提取结果与原文证据 <span v-if="orderedResults.length > 0" class="mini-tag tabular-nums">已定位 {{ foundCount }} / {{ orderedResults.length }}</span></span>
          <span v-if="lastElapsedMs !== null" class="upload-hint tabular-nums">总耗时 {{ (lastElapsedMs / 1000).toFixed(2) }}s</span>
        </div>

        <div v-if="orderedResults.length === 0" class="upload-hint" style="padding: 8px 2px">
          上传 PDF 后可填写任意字段或点击「AI 识别文种并推荐字段」，点击提取后按需扫描并在右侧高亮定位。
        </div>

        <div v-else class="result-list">
          <article v-for="res in orderedResults" :key="res.field_id" :id="`result-card-${res.field_id}`" class="result-card" :class="{ active: activeFieldId === res.field_id }">
            <div class="result-card-head">
              <div class="result-field-title">
                <span class="color-swatch-btn" :style="{ backgroundColor: res.color, cursor: 'default' }" />
                <span>{{ res.field_name }}</span>
                <span v-if="res.primary?.verification_status === 'verified'" class="mini-tag ok" :title="res.primary.verification_note"><CheckCircle2 :size="11" /> 已核验</span>
                <span v-else-if="res.primary?.verification_status === 'warning'" class="mini-tag warn" :title="res.primary.verification_note"><AlertTriangle :size="11" /> 需复核</span>
                <span v-else-if="res.status === 'error'" class="mini-tag err">失败</span>
              </div>
              <div class="result-head-actions">
                <button type="button" class="btn btn-ghost btn-icon" :style="drawingFieldId === res.field_id ? { background: '#eff6ff', color: '#1d4ed8' } : {}" title="在右侧 PDF 手动框选" @click="emit('toggleDrawMode', drawingFieldId === res.field_id ? null : res.field_id)"><Crosshair :size="13" /></button>
                <button v-if="res.primary?.page_no" type="button" class="page-jump-btn tabular-nums" @click="emit('jumpEvidence', { fieldId: res.field_id, ev: res.primary })">P{{ res.primary.page_no }} ↗</button>
              </div>
            </div>

            <div v-if="editingFieldId === res.field_id" style="display: flex; gap: 6px">
              <input v-model="editingValue" class="input-std" @keyup.enter="commitEdit(res.field_id)" @keyup.esc="editingFieldId = null" />
              <button type="button" class="btn btn-primary btn-sm" @click="commitEdit(res.field_id)">保存</button>
              <button type="button" class="btn btn-sm" @click="editingFieldId = null"><X :size="12" /></button>
            </div>
            <div v-else class="result-value-row">
              <div class="result-value" :class="{ empty: !res.primary }" title="双击可人工修正" @dblclick="startEdit(res)" @click="res.primary && emit('jumpEvidence', { fieldId: res.field_id, ev: res.primary })">
                {{ res.status === 'error' ? res.error_message || '调用异常' : res.primary?.value || res.not_found_reason || '未在原文中检出该要素' }}
              </div>
              <button type="button" class="btn btn-ghost btn-icon" title="编辑提取值" @click="startEdit(res)"><Pencil :size="12" /></button>
            </div>

            <div v-if="res.primary?.exact_quote" class="result-quote">证据：“{{ res.primary.exact_quote }}”</div>
            <div v-if="res.primary" class="result-meta-line">
              <span>{{ res.primary.reason || res.primary.verification_note }}</span>
              <span v-if="res.refined_complex_pages.length > 0" class="mini-tag">复杂表精析 P{{ res.refined_complex_pages.join(',P') }}</span>
            </div>

            <div v-if="res.alternatives.length > 0">
              <button type="button" class="alt-toggle-btn" @click="expandedAlts[res.field_id] = !expandedAlts[res.field_id]">
                <component :is="expandedAlts[res.field_id] ? ChevronDown : ChevronRight" :size="13" />
                另有 {{ res.alternatives.length }} 处相关候选/金额（点击核对或切换）
              </button>
              <div v-if="expandedAlts[res.field_id]" class="alt-drawer">
                <div v-for="(alt, aIdx) in res.alternatives" :key="aIdx" class="alt-item">
                  <div class="alt-item-top">
                    <span class="alt-item-val">{{ alt.value }}</span>
                    <div style="display: flex; gap: 5px; flex-shrink: 0">
                      <button v-if="alt.page_no" type="button" class="btn btn-sm" @click="emit('jumpEvidence', { fieldId: res.field_id, ev: alt, isAlt: true, altIndex: aIdx })">定位 P{{ alt.page_no }}</button>
                      <button type="button" class="btn btn-primary btn-sm" @click="emit('promoteAlternative', { fieldId: res.field_id, altIndex: aIdx })">设为最终结果</button>
                    </div>
                  </div>
                  <div v-if="alt.reason" class="alt-item-reason">{{ alt.reason }}</div>
                </div>
              </div>
            </div>
          </article>
        </div>
      </section>
    </div>
  </aside>
</template>
