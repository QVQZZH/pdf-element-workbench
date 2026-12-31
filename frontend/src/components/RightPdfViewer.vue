<script setup lang="ts">
import { ChevronLeft, ChevronRight, Download, FileSearch, RefreshCw, Tag, ZoomIn, ZoomOut } from 'lucide-vue-next'
import * as pdfjsLib from 'pdfjs-dist'
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url'
import { computed, nextTick, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import type { BBox, FieldExtractionResult, JumpTarget, UploadDocumentResponse } from '../types/api'

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl

const props = defineProps<{
  docInfo: UploadDocumentResponse | null
  pdfUrl: string | null
  viewMode: 'interactive' | 'exported'
  exportedPdfUrl: string | null
  exporting: boolean
  results: FieldExtractionResult[]
  jumpTarget: JumpTarget | null
  drawingFieldId: string | null
  drawingFieldName: string
}>()

const emit = defineEmits<{
  (e: 'selectField', fieldId: string): void
  (e: 'manualBind', payload: { fieldId: string; pageNo: number; bbox: BBox }): void
  (e: 'cancelDraw'): void
  (e: 'refreshExport'): void
  (e: 'downloadExport'): void
  (e: 'loadSample'): void
}>()

interface OverlayRect { key: string; fieldId: string; fieldName: string; value: string; color: string; bbox: BBox; isFirst: boolean; isAlternative: boolean }
interface ExportLinkOverlay { left: number; top: number; width: number; height: number; targetPage: number }

const stageRef = ref<HTMLElement | null>(null)
const activeDoc = shallowRef<pdfjsLib.PDFDocumentProxy | null>(null)
const activeNumPages = ref(0)
const pdfError = ref('')
const scale = ref(1.15)
const currentPage = ref(1)
const showLabels = ref(true)
const pulsingKey = ref('')
const expLinksByPage = ref<Record<number, ExportLinkOverlay[]>>({})
const draftDraw = ref<{ pageNo: number; startX: number; startY: number; curX: number; curY: number } | null>(null)

const renderedPages = new Set<number>()
const canvasRefs = new Map<number, HTMLCanvasElement>()
const shellRefs = new Map<number, HTMLElement>()
let observer: IntersectionObserver | null = null

const origTotalPages = computed(() => props.docInfo?.stats.total_pages || 0)
const displayTotalPages = computed(() => (props.viewMode === 'exported' ? activeNumPages.value : origTotalPages.value))
const coverCount = computed(() => (props.viewMode === 'exported' ? Math.max(0, activeNumPages.value - origTotalPages.value) : 0))
const activeUrl = computed(() => (props.viewMode === 'exported' ? props.exportedPdfUrl : props.pdfUrl))

const overlaysByPage = computed<Record<number, OverlayRect[]>>(() => {
  if (props.viewMode === 'exported') return {}
  const map: Record<number, OverlayRect[]> = {}
  for (const res of props.results) {
    if (res.status !== 'found' || !res.primary?.page_no) continue
    const pno = res.primary.page_no
    ;(map[pno] ||= []).push(
      ...res.primary.bboxes.map((bbox, idx) => ({
        key: `${res.field_id}-p-${idx}`, fieldId: res.field_id, fieldName: res.field_name,
        value: res.primary?.value || '', color: res.color, bbox, isFirst: idx === 0, isAlternative: false,
      })),
    )
  }
  if (props.jumpTarget?.isAlternative && props.jumpTarget.bboxes.length) {
    const jt = props.jumpTarget
    const f = props.results.find((r) => r.field_id === jt.fieldId)
    ;(map[jt.pageNo] ||= []).push(
      ...jt.bboxes.map((bbox, idx) => ({
        key: `${jt.fieldId}-alt-${jt.altIndex}-${idx}`, fieldId: jt.fieldId, fieldName: `${f?.field_name || '备选'} (备选)`,
        value: '点击左侧「设为最终结果」可替换主提取项', color: '#2563EB', bbox, isFirst: idx === 0, isAlternative: true,
      })),
    )
  }
  return map
})

function setCanvasRef(pno: number, el: unknown) {
  if (el instanceof HTMLCanvasElement) canvasRefs.set(pno, el)
  else canvasRefs.delete(pno)
}
function setShellRef(pno: number, el: unknown) {
  if (el instanceof HTMLElement) { shellRefs.set(pno, el); observer?.observe(el) }
  else { const prev = shellRefs.get(pno); if (prev) observer?.unobserve(prev); shellRefs.delete(pno) }
}

// O(1) page dimensions: cover pages S1..SK are A4 (595.28 x 841.89), original pages reuse docInfo.page_sizes!
function pagePixelSize(pno: number): { width: number; height: number } {
  const origIdx = props.viewMode === 'exported' ? pno - coverCount.value - 1 : pno - 1
  const dims = origIdx >= 0 ? props.docInfo?.page_sizes?.[origIdx] : undefined
  return { width: Math.round((dims?.[0] || 595.28) * scale.value), height: Math.round((dims?.[1] || 841.89) * scale.value) }
}

function pagePillLabel(pno: number): string {
  if (props.viewMode !== 'exported') return `P${pno}`
  return pno <= coverCount.value ? `新增摘要页 S${pno}` : `原文 P${pno - coverCount.value}`
}

async function renderPage(pno: number) {
  if (!activeDoc.value || renderedPages.has(pno)) return
  const canvas = canvasRefs.get(pno)
  if (!canvas) return
  renderedPages.add(pno)
  try {
    const page = await activeDoc.value.getPage(pno)
    const viewport = page.getViewport({ scale: scale.value })
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = Math.floor(viewport.width * dpr)
    canvas.height = Math.floor(viewport.height * dpr)
    canvas.style.width = `${Math.floor(viewport.width)}px`
    canvas.style.height = `${Math.floor(viewport.height)}px`
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    await page.render({ canvas, canvasContext: ctx, viewport }).promise

    if (props.viewMode === 'exported' && pno <= Math.max(1, coverCount.value)) {
      const links: ExportLinkOverlay[] = []
      for (const ann of await page.getAnnotations()) {
        if (ann.subtype !== 'Link' || !ann.rect || !ann.dest) continue
        const destArr = typeof ann.dest === 'string' ? await activeDoc.value.getDestination(ann.dest) : ann.dest
        if (Array.isArray(destArr) && destArr[0]) {
          try {
            const pageIdx = await activeDoc.value.getPageIndex(destArr[0])
            const [vx0, vy0] = viewport.convertToViewportPoint(ann.rect[0], ann.rect[1])
            const [vx1, vy1] = viewport.convertToViewportPoint(ann.rect[2], ann.rect[3])
            links.push({ left: Math.min(vx0, vx1), top: Math.min(vy0, vy1), width: Math.abs(vx1 - vx0), height: Math.abs(vy1 - vy0), targetPage: pageIdx + 1 })
          } catch { /* ignore */ }
        }
      }
      if (links.length) expLinksByPage.value = { ...expLinksByPage.value, [pno]: links }
    }
  } catch (err) {
    renderedPages.delete(pno)
    console.warn(`Page ${pno} render failed:`, err)
  }
}

function setupObserver() {
  observer?.disconnect()
  if (!stageRef.value) return
  observer = new IntersectionObserver((entries) => {
    let bestP = currentPage.value, bestR = 0
    for (const e of entries) {
      const pno = Number((e.target as HTMLElement).dataset.pageNo)
      if (pno && e.isIntersecting) {
        void renderPage(pno)
        if (e.intersectionRatio > bestR) { bestR = e.intersectionRatio; bestP = pno }
      }
    }
    if (bestR > 0.15) currentPage.value = bestP
  }, { root: stageRef.value, rootMargin: '400px 0px', threshold: [0.05, 0.3, 0.6] })
  for (const el of shellRefs.values()) observer.observe(el)
}

async function loadDocument(url: string | null) {
  pdfError.value = ''
  renderedPages.clear()
  expLinksByPage.value = {}
  if (activeDoc.value) { await activeDoc.value.cleanup?.().catch(() => {}); activeDoc.value = null }
  activeNumPages.value = 0
  if (!url) return
  try {
    const doc = await pdfjsLib.getDocument({ url, cMapUrl: '/cmaps/', cMapPacked: true }).promise
    activeDoc.value = doc
    activeNumPages.value = doc.numPages
    currentPage.value = 1
    await nextTick()
    setupObserver()
    await renderPage(1)
    if (doc.numPages >= 2) void renderPage(2)
  } catch (err) {
    pdfError.value = err instanceof Error ? err.message : 'PDF 加载失败'
  }
}

watch(activeUrl, (url) => { void loadDocument(url) }, { immediate: true })
watch(scale, async () => {
  if (!activeDoc.value) return
  renderedPages.clear()
  expLinksByPage.value = {}
  await nextTick()
  setupObserver()
  await renderPage(currentPage.value)
})
watch(() => props.jumpTarget, async (t) => {
  if (!t || props.viewMode !== 'interactive') return
  await scrollToPage(t.pageNo, t.bboxes[0]?.[1])
  pulsingKey.value = t.isAlternative ? `${t.fieldId}-alt-${t.altIndex}-0` : `${t.fieldId}-p-0`
  window.setTimeout(() => { pulsingKey.value = '' }, 2800)
})

async function scrollToPage(pno: number, targetPdfY?: number) {
  const clamped = Math.max(1, Math.min(displayTotalPages.value || 1, pno))
  currentPage.value = clamped
  await nextTick()
  const el = shellRefs.get(clamped), stage = stageRef.value
  if (el && stage) {
    const offY = targetPdfY ? Math.max(0, targetPdfY * scale.value - 120) : 0
    stage.scrollTo({ top: Math.max(0, el.offsetTop + offY - 24), behavior: 'smooth' })
    void renderPage(clamped)
  }
}

const zoomBy = (d: number) => { scale.value = Math.round(Math.max(0.6, Math.min(2.2, scale.value + d)) * 100) / 100 }
function fitWidth() {
  if (!stageRef.value) return
  const baseW = props.docInfo?.page_sizes?.[0]?.[0] || 595.28
  scale.value = Math.round(Math.max(0.65, Math.min(2.0, (stageRef.value.clientWidth - 64) / baseW)) * 100) / 100
}

function boxStyle(r: OverlayRect) {
  const [x0, y0, x1, y1] = r.bbox, s = scale.value
  return {
    left: `${x0 * s}px`, top: `${y0 * s}px`, width: `${Math.max(6, (x1 - x0) * s)}px`, height: `${Math.max(10, (y1 - y0) * s)}px`,
    backgroundColor: r.isAlternative ? 'rgba(37, 99, 235, 0.16)' : `${r.color}40`,
    border: r.isAlternative ? '1.5px dashed #2563EB' : `1.5px solid ${r.color}`,
  }
}

function onMouseDown(pno: number, evt: MouseEvent) {
  if (!props.drawingFieldId || props.viewMode !== 'interactive') return
  const rect = shellRefs.get(pno)?.getBoundingClientRect()
  if (rect) draftDraw.value = { pageNo: pno, startX: evt.clientX - rect.left, startY: evt.clientY - rect.top, curX: evt.clientX - rect.left, curY: evt.clientY - rect.top }
}
function onMouseMove(pno: number, evt: MouseEvent) {
  if (!draftDraw.value || draftDraw.value.pageNo !== pno) return
  const rect = shellRefs.get(pno)?.getBoundingClientRect()
  if (rect) {
    draftDraw.value.curX = Math.max(0, Math.min(rect.width, evt.clientX - rect.left))
    draftDraw.value.curY = Math.max(0, Math.min(rect.height, evt.clientY - rect.top))
  }
}
function onMouseUp(pno: number) {
  const d = draftDraw.value
  draftDraw.value = null
  if (!d || d.pageNo !== pno || !props.drawingFieldId) return
  const x0 = Math.min(d.startX, d.curX), y0 = Math.min(d.startY, d.curY), x1 = Math.max(d.startX, d.curX), y1 = Math.max(d.startY, d.curY)
  if (x1 - x0 < 8 || y1 - y0 < 8) return
  const inv = 1 / scale.value
  emit('manualBind', { fieldId: props.drawingFieldId, pageNo: pno, bbox: [Math.round(x0 * inv * 100) / 100, Math.round(y0 * inv * 100) / 100, Math.round(x1 * inv * 100) / 100, Math.round(y1 * inv * 100) / 100] })
}

onBeforeUnmount(() => { observer?.disconnect(); void activeDoc.value?.cleanup?.() })
</script>

<template>
  <main class="right-pane">
    <div v-if="viewMode === 'exported'" class="exported-pdf-banner">
      <span>交付版 PDF 已实时合成：<strong>首页已新增《关键要素提取摘要》（S1..S{{ Math.max(1, coverCount) }}）</strong>，点击蓝色 Pxx 可跳转至原页固化高亮处。</span>
      <div style="display: flex; gap: 8px; flex-shrink: 0">
        <button type="button" class="btn btn-sm" :disabled="exporting" @click="emit('refreshExport')"><RefreshCw :size="13" /> 重新合成预览</button>
        <button type="button" class="btn btn-primary btn-sm" :disabled="!exportedPdfUrl" @click="emit('downloadExport')"><Download :size="13" /> 下载交付版 PDF</button>
      </div>
    </div>

    <div v-if="docInfo && viewMode === 'interactive'" class="pdf-toolbar">
      <div class="pdf-toolbar-group">
        <button type="button" class="btn btn-ghost btn-icon" :disabled="currentPage <= 1" @click="scrollToPage(currentPage - 1)"><ChevronLeft :size="15" /></button>
        <input :value="currentPage" type="number" min="1" :max="displayTotalPages" class="page-input tabular-nums" @change="scrollToPage(Number(($event.target as HTMLInputElement).value))" />
        <span class="upload-hint tabular-nums">/ {{ displayTotalPages }} 页</span>
        <button type="button" class="btn btn-ghost btn-icon" :disabled="currentPage >= displayTotalPages" @click="scrollToPage(currentPage + 1)"><ChevronRight :size="15" /></button>
        <select v-if="docInfo.toc.length > 0" class="select-std" style="width: auto; max-width: 220px; padding: 3px 8px; margin-left: 6px" @change="(e) => { const v = Number((e.target as HTMLSelectElement).value); if (v) scrollToPage(v) }">
          <option value="">目录快速跳转 ({{ docInfo.toc.length }})</option>
          <option v-for="(it, idx) in docInfo.toc" :key="idx" :value="it.page_no">P{{ it.page_no }} · {{ it.title }}</option>
        </select>
      </div>
      <div class="pdf-toolbar-group">
        <button type="button" class="btn btn-ghost btn-sm" :style="showLabels ? { color: 'var(--accent)', fontWeight: 600 } : {}" @click="showLabels = !showLabels">
          <Tag :size="13" /> {{ showLabels ? '隐藏要素标签' : '显示要素标签' }}
        </button>
        <button type="button" class="btn btn-ghost btn-icon" title="缩小" @click="zoomBy(-0.15)"><ZoomOut :size="15" /></button>
        <span class="upload-hint tabular-nums" style="min-width: 44px; text-align: center">{{ Math.round(scale * 100) }}%</span>
        <button type="button" class="btn btn-ghost btn-icon" title="放大" @click="zoomBy(0.15)"><ZoomIn :size="15" /></button>
        <button type="button" class="btn btn-sm" @click="fitWidth">适应宽度</button>
      </div>
    </div>

    <div v-if="drawingFieldId && viewMode === 'interactive'" class="draw-banner">
      <span><strong>手动框选模式已开启：</strong>请在下方 PDF 页面按住左键拖选框，绑定为「{{ drawingFieldName }}」的高亮证据区域。</span>
      <button type="button" class="btn btn-sm" @click="emit('cancelDraw')">退出框选</button>
    </div>

    <div ref="stageRef" class="pdf-stage">
      <div v-if="!docInfo" class="pdf-empty-state">
        <div class="pdf-empty-icon"><FileSearch :size="26" /></div>
        <h2 class="pdf-empty-title">上传 PDF 开始要素提取与原页高亮</h2>
        <p class="pdf-empty-desc">在左侧工作台上传商业合同或招标文件并填写任意提取字段，系统将自动区分多金额冲突、在右侧高亮原文证据，并可一键导出带首页摘要的交付版 PDF。</p>
        <button type="button" class="btn btn-primary" @click="emit('loadSample')">立即加载 10 页示例合同体验</button>
      </div>
      <div v-else-if="viewMode === 'exported' && exporting" class="pdf-empty-state">
        <p class="pdf-empty-title">正在生成带首页摘要与原页高亮的交付版 PDF...</p>
      </div>
      <div v-else-if="viewMode === 'exported' && !exportedPdfUrl" class="pdf-empty-state">
        <p class="pdf-empty-title">尚未生成交付版 PDF</p>
        <button type="button" class="btn btn-primary" @click="emit('refreshExport')">立即生成预览</button>
      </div>
      <div v-else-if="pdfError" class="pdf-empty-state">
        <p class="pdf-empty-title">PDF 渲染出错</p>
        <p class="pdf-empty-desc">{{ pdfError }}</p>
      </div>
      <template v-else>
        <div v-for="pno in displayTotalPages" :key="`${viewMode}-${pno}`" :ref="(el) => setShellRef(pno, el)" :data-page-no="pno"
          class="pdf-page-shell" :class="{ 'drawing-mode': Boolean(drawingFieldId && viewMode === 'interactive') }"
          :style="{ width: `${pagePixelSize(pno).width}px`, height: `${pagePixelSize(pno).height}px` }"
          @mousedown="onMouseDown(pno, $event)" @mousemove="onMouseMove(pno, $event)" @mouseup="onMouseUp(pno)">
          <div class="pdf-page-num-pill tabular-nums">{{ pagePillLabel(pno) }}</div>
          <canvas :ref="(el) => setCanvasRef(pno, el)" class="pdf-canvas" />
          <div class="pdf-overlay-layer">
            <template v-if="viewMode === 'exported'">
              <button v-for="(lk, lIdx) in expLinksByPage[pno] || []" :key="lIdx" type="button" title="点击跳转到原文高亮页"
                style="position: absolute; background: transparent; border: none; pointer-events: auto; cursor: pointer"
                :style="{ left: `${lk.left}px`, top: `${lk.top}px`, width: `${lk.width}px`, height: `${lk.height}px` }"
                @click="scrollToPage(lk.targetPage)" />
            </template>
            <template v-else>
              <div v-for="rect in overlaysByPage[pno] || []" :key="rect.key" class="highlight-box" :class="{ pulsing: pulsingKey === rect.key }"
                :style="boxStyle(rect)" :title="`${rect.fieldName}：${rect.value}`" @click.stop="emit('selectField', rect.fieldId)">
                <span v-if="showLabels && rect.isFirst" class="highlight-tag" :style="{ backgroundColor: rect.color }">{{ rect.fieldName }}</span>
              </div>
              <div v-if="draftDraw && draftDraw.pageNo === pno" class="draft-rect"
                :style="{ left: `${Math.min(draftDraw.startX, draftDraw.curX)}px`, top: `${Math.min(draftDraw.startY, draftDraw.curY)}px`, width: `${Math.abs(draftDraw.curX - draftDraw.startX)}px`, height: `${Math.abs(draftDraw.curY - draftDraw.startY)}px` }" />
            </template>
          </div>
        </div>
      </template>
    </div>
  </main>
</template>
