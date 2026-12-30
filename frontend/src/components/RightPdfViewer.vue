<script setup lang="ts">
import {
  ChevronLeft,
  ChevronRight,
  Download,
  FileSearch,
  RefreshCw,
  Tag,
  ZoomIn,
  ZoomOut,
} from 'lucide-vue-next'
import * as pdfjsLib from 'pdfjs-dist'
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url'
import { computed, nextTick, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import type {
  BBox,
  FieldExtractionResult,
  JumpTarget,
  UploadDocumentResponse,
} from '../types/api'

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

const stageRef = ref<HTMLElement | null>(null)
const pdfDoc = shallowRef<pdfjsLib.PDFDocumentProxy | null>(null)
const loadingPdf = ref(false)
const pdfError = ref('')
const scale = ref(1.15)
const currentPage = ref(1)
const showLabels = ref(true)
const pulsingKey = ref('')

// Exported deliverable PDF preview rendered natively via pdfjs-dist (works seamlessly inside HF Spaces iframes!)
const expStageRef = ref<HTMLElement | null>(null)
const expPdfDoc = shallowRef<pdfjsLib.PDFDocumentProxy | null>(null)
const expTotalPages = ref(0)
const expPageSizes = ref<[number, number][]>([])
const expScale = ref(1.1)
const expCanvasRefs = new Map<number, HTMLCanvasElement>()
const expShellRefs = new Map<number, HTMLElement>()
const expRenderedPages = new Set<number>()
let expObserver: IntersectionObserver | null = null

interface ExportLinkOverlay {
  left: number
  top: number
  width: number
  height: number
  targetPage: number
}
const expLinksByPage = ref<Record<number, ExportLinkOverlay[]>>({})

// Track rendered pages to avoid duplicate canvas renders
const renderedPages = new Set<number>()
const canvasRefs = new Map<number, HTMLCanvasElement>()
const pageShellRefs = new Map<number, HTMLElement>()
let observer: IntersectionObserver | null = null

// Manual rectangle draw state
const draftDraw = ref<{
  pageNo: number
  startX: number
  startY: number
  curX: number
  curY: number
} | null>(null)

const totalPages = computed(() => props.docInfo?.stats.total_pages || 0)

interface OverlayRect {
  key: string
  fieldId: string
  fieldName: string
  value: string
  color: string
  bbox: BBox
  isFirst: boolean
  isAlternative: boolean
}

const overlaysByPage = computed<Record<number, OverlayRect[]>>(() => {
  const map: Record<number, OverlayRect[]> = {}
  for (const res of props.results) {
    if (res.status !== 'found' || !res.primary?.page_no) continue
    const pno = res.primary.page_no
    if (!map[pno]) map[pno] = []
    res.primary.bboxes.forEach((bbox, idx) => {
      map[pno].push({
        key: `${res.field_id}-p-${idx}`,
        fieldId: res.field_id,
        fieldName: res.field_name,
        value: res.primary?.value || '',
        color: res.color,
        bbox,
        isFirst: idx === 0,
        isAlternative: false,
      })
    })
  }
  if (props.jumpTarget?.isAlternative && props.jumpTarget.bboxes.length > 0) {
    const jt = props.jumpTarget
    if (!map[jt.pageNo]) map[jt.pageNo] = []
    const f = props.results.find((r) => r.field_id === jt.fieldId)
    jt.bboxes.forEach((bbox, idx) => {
      map[jt.pageNo].push({
        key: `${jt.fieldId}-alt-${jt.altIndex}-${idx}`,
        fieldId: jt.fieldId,
        fieldName: `${f?.field_name || '备选'} (备选)`,
        value: '点击左侧「设为最终结果」可替换主提取项',
        color: '#2563EB',
        bbox,
        isFirst: idx === 0,
        isAlternative: true,
      })
    })
  }
  return map
})

function setCanvasRef(pageNo: number, el: unknown) {
  if (el instanceof HTMLCanvasElement) {
    canvasRefs.set(pageNo, el)
  } else {
    canvasRefs.delete(pageNo)
  }
}

function setPageShellRef(pageNo: number, el: unknown) {
  if (el instanceof HTMLElement) {
    pageShellRefs.set(pageNo, el)
    observer?.observe(el)
  } else {
    const prev = pageShellRefs.get(pageNo)
    if (prev) observer?.unobserve(prev)
    pageShellRefs.delete(pageNo)
  }
}

function setExpCanvasRef(pageNo: number, el: unknown) {
  if (el instanceof HTMLCanvasElement) {
    expCanvasRefs.set(pageNo, el)
  } else {
    expCanvasRefs.delete(pageNo)
  }
}

function setExpShellRef(pageNo: number, el: unknown) {
  if (el instanceof HTMLElement) {
    expShellRefs.set(pageNo, el)
    expObserver?.observe(el)
  } else {
    const prev = expShellRefs.get(pageNo)
    if (prev) expObserver?.unobserve(prev)
    expShellRefs.delete(pageNo)
  }
}

function pagePixelSize(pageNo: number): { width: number; height: number } {
  const dims = props.docInfo?.page_sizes?.[pageNo - 1]
  const w = dims ? dims[0] : 595.28
  const h = dims ? dims[1] : 841.89
  return {
    width: Math.round(w * scale.value),
    height: Math.round(h * scale.value),
  }
}

function expPagePixelSize(pageNo: number): { width: number; height: number } {
  const dims = expPageSizes.value[pageNo - 1]
  const w = dims ? dims[0] : 595.28
  const h = dims ? dims[1] : 841.89
  return {
    width: Math.round(w * expScale.value),
    height: Math.round(h * expScale.value),
  }
}

async function renderPage(pageNo: number) {
  if (!pdfDoc.value || renderedPages.has(pageNo)) return
  const canvas = canvasRefs.get(pageNo)
  if (!canvas) return
  renderedPages.add(pageNo)

  try {
    const page = await pdfDoc.value.getPage(pageNo)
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
  } catch (err) {
    renderedPages.delete(pageNo)
    console.warn(`PDF page ${pageNo} render failed:`, err)
  }
}

async function renderExportedPage(pageNo: number) {
  if (!expPdfDoc.value || expRenderedPages.has(pageNo)) return
  const canvas = expCanvasRefs.get(pageNo)
  if (!canvas) return
  expRenderedPages.add(pageNo)

  try {
    const page = await expPdfDoc.value.getPage(pageNo)
    const viewport = page.getViewport({ scale: expScale.value })
    const dpr = Math.min(window.devicePixelRatio || 1, 2)

    canvas.width = Math.floor(viewport.width * dpr)
    canvas.height = Math.floor(viewport.height * dpr)
    canvas.style.width = `${Math.floor(viewport.width)}px`
    canvas.style.height = `${Math.floor(viewport.height)}px`

    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    await page.render({ canvas, canvasContext: ctx, viewport }).promise

    // Extract clickable internal LINK_GOTO badges on cover pages
    if (pageNo <= 2) {
      const annots = await page.getAnnotations()
      const links: ExportLinkOverlay[] = []
      for (const ann of annots) {
        if (ann.subtype !== 'Link' || !ann.rect || !ann.dest) continue
        let destArr = ann.dest
        if (typeof destArr === 'string') {
          destArr = await expPdfDoc.value.getDestination(destArr)
        }
        if (Array.isArray(destArr) && destArr[0]) {
          try {
            const pageIdx = await expPdfDoc.value.getPageIndex(destArr[0])
            const [vx0, vy0] = viewport.convertToViewportPoint(ann.rect[0], ann.rect[1])
            const [vx1, vy1] = viewport.convertToViewportPoint(ann.rect[2], ann.rect[3])
            links.push({
              left: Math.min(vx0, vx1),
              top: Math.min(vy0, vy1),
              width: Math.abs(vx1 - vx0),
              height: Math.abs(vy1 - vy0),
              targetPage: pageIdx + 1,
            })
          } catch {
            // ignore non-page destination
          }
        }
      }
      if (links.length > 0) {
        expLinksByPage.value = { ...expLinksByPage.value, [pageNo]: links }
      }
    }
  } catch (err) {
    expRenderedPages.delete(pageNo)
    console.warn(`Exported PDF page ${pageNo} render failed:`, err)
  }
}

function setupObserver() {
  observer?.disconnect()
  if (!stageRef.value) return
  observer = new IntersectionObserver(
    (entries) => {
      let bestPage = currentPage.value
      let bestRatio = 0
      for (const entry of entries) {
        const pno = Number((entry.target as HTMLElement).dataset.pageNo)
        if (!pno) continue
        if (entry.isIntersecting) {
          renderPage(pno)
          if (entry.intersectionRatio > bestRatio) {
            bestRatio = entry.intersectionRatio
            bestPage = pno
          }
        }
      }
      if (bestRatio > 0.15) {
        currentPage.value = bestPage
      }
    },
    {
      root: stageRef.value,
      rootMargin: '400px 0px',
      threshold: [0.05, 0.3, 0.6],
    },
  )
  for (const el of pageShellRefs.values()) {
    observer.observe(el)
  }
}

function setupExpObserver() {
  expObserver?.disconnect()
  if (!expStageRef.value) return
  expObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const pno = Number((entry.target as HTMLElement).dataset.expPageNo)
        if (pno && entry.isIntersecting) {
          void renderExportedPage(pno)
        }
      }
    },
    {
      root: expStageRef.value,
      rootMargin: '400px 0px',
      threshold: [0.05],
    },
  )
  for (const el of expShellRefs.values()) {
    expObserver.observe(el)
  }
}

async function loadPdfDocument(url: string) {
  loadingPdf.value = true
  pdfError.value = ''
  renderedPages.clear()
  if (pdfDoc.value) {
    await pdfDoc.value.cleanup?.().catch(() => {})
    pdfDoc.value = null
  }
  try {
    const task = pdfjsLib.getDocument({ url })
    pdfDoc.value = await task.promise
    currentPage.value = 1
    await nextTick()
    setupObserver()
    await renderPage(1)
    if (pdfDoc.value.numPages >= 2) {
      void renderPage(2)
    }
  } catch (err) {
    pdfError.value = err instanceof Error ? err.message : 'PDF 加载失败'
  } finally {
    loadingPdf.value = false
  }
}

async function loadExportedPdfDocument(url: string) {
  expRenderedPages.clear()
  expLinksByPage.value = {}
  if (expPdfDoc.value) {
    await expPdfDoc.value.cleanup?.().catch(() => {})
    expPdfDoc.value = null
  }
  try {
    const doc = await pdfjsLib.getDocument({ url }).promise
    expPdfDoc.value = doc
    expTotalPages.value = doc.numPages
    const sizes: [number, number][] = []
    for (let i = 1; i <= doc.numPages; i++) {
      const p = await doc.getPage(i)
      const vp = p.getViewport({ scale: 1 })
      sizes.push([vp.width, vp.height])
    }
    expPageSizes.value = sizes
    await nextTick()
    setupExpObserver()
    await renderExportedPage(1)
    if (doc.numPages >= 2) {
      void renderExportedPage(2)
    }
  } catch (err) {
    console.warn('Exported PDF load failed:', err)
  }
}

function jumpExportedPage(targetPage: number) {
  const el = expShellRefs.get(targetPage)
  const stage = expStageRef.value
  if (el && stage) {
    stage.scrollTo({ top: Math.max(0, el.offsetTop - 16), behavior: 'smooth' })
    void renderExportedPage(targetPage)
  }
}

watch(
  () => props.pdfUrl,
  (url) => {
    if (url) {
      void loadPdfDocument(url)
    } else {
      pdfDoc.value = null
      renderedPages.clear()
    }
  },
  { immediate: true },
)

watch(
  () => [props.viewMode, props.exportedPdfUrl] as const,
  async ([mode, expUrl]) => {
    if (mode === 'exported' && expUrl) {
      await loadExportedPdfDocument(expUrl)
    } else if (mode === 'interactive' && pdfDoc.value) {
      renderedPages.clear()
      await nextTick()
      setupObserver()
      await renderPage(currentPage.value)
    }
  },
)

watch(scale, async () => {
  if (!pdfDoc.value) return
  renderedPages.clear()
  await nextTick()
  setupObserver()
  await renderPage(currentPage.value)
})

watch(
  () => props.jumpTarget,
  async (target) => {
    if (!target || props.viewMode !== 'interactive') return
    await scrollToPage(target.pageNo, target.bboxes[0]?.[1])
    pulsingKey.value = target.isAlternative
      ? `${target.fieldId}-alt-${target.altIndex}-0`
      : `${target.fieldId}-p-0`
    window.setTimeout(() => {
      pulsingKey.value = ''
    }, 2800)
  },
)

async function scrollToPage(pageNo: number, targetPdfY?: number) {
  const clamped = Math.max(1, Math.min(totalPages.value || 1, pageNo))
  currentPage.value = clamped
  await nextTick()
  const el = pageShellRefs.get(clamped)
  const stage = stageRef.value
  if (el && stage) {
    const offsetY = targetPdfY ? Math.max(0, targetPdfY * scale.value - 120) : 0
    stage.scrollTo({
      top: Math.max(0, el.offsetTop + offsetY - 24),
      behavior: 'smooth',
    })
    void renderPage(clamped)
  }
}

function zoomBy(delta: number) {
  scale.value = Math.round(Math.max(0.6, Math.min(2.2, scale.value + delta)) * 100) / 100
}

function fitWidth() {
  if (!stageRef.value || !props.docInfo?.page_sizes?.[0]) return
  const avail = stageRef.value.clientWidth - 64
  const baseW = props.docInfo.page_sizes[0][0] || 595.28
  scale.value = Math.round(Math.max(0.65, Math.min(2.0, avail / baseW)) * 100) / 100
}

function boxStyle(rect: OverlayRect) {
  const [x0, y0, x1, y1] = rect.bbox
  const s = scale.value
  return {
    left: `${x0 * s}px`,
    top: `${y0 * s}px`,
    width: `${Math.max(6, (x1 - x0) * s)}px`,
    height: `${Math.max(10, (y1 - y0) * s)}px`,
    backgroundColor: rect.isAlternative ? 'rgba(37, 99, 235, 0.16)' : `${rect.color}40`,
    border: rect.isAlternative ? '1.5px dashed #2563EB' : `1.5px solid ${rect.color}`,
  }
}

function onPageMouseDown(pageNo: number, evt: MouseEvent) {
  if (!props.drawingFieldId) return
  const shell = pageShellRefs.get(pageNo)
  if (!shell) return
  const rect = shell.getBoundingClientRect()
  const x = evt.clientX - rect.left
  const y = evt.clientY - rect.top
  draftDraw.value = { pageNo, startX: x, startY: y, curX: x, curY: y }
}

function onPageMouseMove(pageNo: number, evt: MouseEvent) {
  if (!draftDraw.value || draftDraw.value.pageNo !== pageNo) return
  const shell = pageShellRefs.get(pageNo)
  if (!shell) return
  const rect = shell.getBoundingClientRect()
  draftDraw.value.curX = Math.max(0, Math.min(rect.width, evt.clientX - rect.left))
  draftDraw.value.curY = Math.max(0, Math.min(rect.height, evt.clientY - rect.top))
}

function onPageMouseUp(pageNo: number) {
  if (!draftDraw.value || draftDraw.value.pageNo !== pageNo || !props.drawingFieldId) {
    draftDraw.value = null
    return
  }
  const d = draftDraw.value
  draftDraw.value = null
  const x0 = Math.min(d.startX, d.curX)
  const y0 = Math.min(d.startY, d.curY)
  const x1 = Math.max(d.startX, d.curX)
  const y1 = Math.max(d.startY, d.curY)
  if (x1 - x0 < 8 || y1 - y0 < 8) return

  const inv = 1 / scale.value
  const pdfBbox: BBox = [
    Math.round(x0 * inv * 100) / 100,
    Math.round(y0 * inv * 100) / 100,
    Math.round(x1 * inv * 100) / 100,
    Math.round(y1 * inv * 100) / 100,
  ]
  emit('manualBind', { fieldId: props.drawingFieldId, pageNo, bbox: pdfBbox })
}

onBeforeUnmount(() => {
  observer?.disconnect()
  expObserver?.disconnect()
  if (pdfDoc.value) {
    void pdfDoc.value.cleanup?.()
  }
  if (expPdfDoc.value) {
    void expPdfDoc.value.cleanup?.()
  }
})
</script>

<template>
  <main class="right-pane">
    <!-- Mode 2: Real Exported Deliverable PDF Preview (Canvas-rendered via pdfjs-dist for 100% HF Spaces compatibility!) -->
    <template v-if="viewMode === 'exported'">
      <div class="exported-pdf-wrap">
        <div class="exported-pdf-banner">
          <span>
            交付版 PDF 已由 PyMuPDF 实时合成：<strong>首页已新增《关键要素提取摘要》</strong>（点击蓝色 Pxx 可直接跳转至原页高亮），原页要素已固化高亮。
          </span>
          <div style="display: flex; gap: 8px; flex-shrink: 0">
            <button type="button" class="btn btn-sm" :disabled="exporting" @click="emit('refreshExport')">
              <RefreshCw :size="13" />
              重新合成预览
            </button>
            <button type="button" class="btn btn-primary btn-sm" :disabled="!exportedPdfUrl" @click="emit('downloadExport')">
              <Download :size="13" />
              下载交付版 PDF
            </button>
          </div>
        </div>

        <div v-if="exporting" class="pdf-stage">
          <div class="pdf-empty-state">
            <p class="pdf-empty-title">正在生成带首页摘要与原页高亮的交付版 PDF...</p>
          </div>
        </div>

        <div v-else-if="exportedPdfUrl && expTotalPages > 0" ref="expStageRef" class="pdf-stage">
          <div
            v-for="epno in expTotalPages"
            :key="`exp-${epno}`"
            :ref="(el) => setExpShellRef(epno, el)"
            :data-exp-page-no="epno"
            class="pdf-page-shell"
            :style="{
              width: `${expPagePixelSize(epno).width}px`,
              height: `${expPagePixelSize(epno).height}px`,
            }"
          >
            <div class="pdf-page-num-pill tabular-nums">
              {{ epno === 1 ? '新增摘要首页 S1' : `原文 P${epno - 1}` }}
            </div>
            <canvas :ref="(el) => setExpCanvasRef(epno, el)" class="pdf-canvas" />
            <div class="pdf-overlay-layer">
              <button
                v-for="(lk, lIdx) in expLinksByPage[epno] || []"
                :key="lIdx"
                type="button"
                title="点击跳转到原文高亮页"
                style="
                  position: absolute;
                  background: transparent;
                  border: none;
                  pointer-events: auto;
                  cursor: pointer;
                "
                :style="{
                  left: `${lk.left}px`,
                  top: `${lk.top}px`,
                  width: `${lk.width}px`,
                  height: `${lk.height}px`,
                }"
                @click="jumpExportedPage(lk.targetPage)"
              />
            </div>
          </div>
        </div>

        <div v-else class="pdf-stage">
          <div class="pdf-empty-state">
            <p class="pdf-empty-title">尚未生成交付版 PDF</p>
            <button type="button" class="btn btn-primary" @click="emit('refreshExport')">
              立即生成预览
            </button>
          </div>
        </div>
      </div>
    </template>

    <!-- Mode 1: Interactive PDF.js Viewer + Precise Coordinate Highlight Layer -->
    <template v-else>
      <div v-if="docInfo" class="pdf-toolbar">
        <div class="pdf-toolbar-group">
          <button
            type="button"
            class="btn btn-ghost btn-icon"
            :disabled="currentPage <= 1"
            @click="scrollToPage(currentPage - 1)"
          >
            <ChevronLeft :size="15" />
          </button>
          <input
            :value="currentPage"
            type="number"
            min="1"
            :max="totalPages"
            class="page-input tabular-nums"
            @change="scrollToPage(Number(($event.target as HTMLInputElement).value))"
          />
          <span class="upload-hint tabular-nums">/ {{ totalPages }} 页</span>
          <button
            type="button"
            class="btn btn-ghost btn-icon"
            :disabled="currentPage >= totalPages"
            @click="scrollToPage(currentPage + 1)"
          >
            <ChevronRight :size="15" />
          </button>

          <select
            v-if="docInfo.toc.length > 0"
            class="select-std"
            style="width: auto; max-width: 220px; padding: 3px 8px; margin-left: 6px"
            @change="
              (e) => {
                const v = Number((e.target as HTMLSelectElement).value)
                if (v) scrollToPage(v)
              }
            "
          >
            <option value="">目录快速跳转 ({{ docInfo.toc.length }})</option>
            <option v-for="(item, idx) in docInfo.toc" :key="idx" :value="item.page_no">
              P{{ item.page_no }} · {{ item.title }}
            </option>
          </select>
        </div>

        <div class="pdf-toolbar-group">
          <button
            type="button"
            class="btn btn-ghost btn-sm"
            :style="showLabels ? { color: 'var(--accent)', fontWeight: 600 } : {}"
            @click="showLabels = !showLabels"
          >
            <Tag :size="13" />
            {{ showLabels ? '隐藏要素标签' : '显示要素标签' }}
          </button>
          <button type="button" class="btn btn-ghost btn-icon" title="缩小" @click="zoomBy(-0.15)">
            <ZoomOut :size="15" />
          </button>
          <span class="upload-hint tabular-nums" style="min-width: 44px; text-align: center">
            {{ Math.round(scale * 100) }}%
          </span>
          <button type="button" class="btn btn-ghost btn-icon" title="放大" @click="zoomBy(0.15)">
            <ZoomIn :size="15" />
          </button>
          <button type="button" class="btn btn-sm" @click="fitWidth">适应宽度</button>
        </div>
      </div>

      <div v-if="drawingFieldId" class="draw-banner">
        <span>
          <strong>手动框选模式已开启：</strong>请在下方 PDF 任意页面上按住鼠标左键拖选框，绑定为「{{ drawingFieldName }}」的高亮证据区域。
        </span>
        <button type="button" class="btn btn-sm" @click="emit('cancelDraw')">退出框选</button>
      </div>

      <div ref="stageRef" class="pdf-stage">
        <div v-if="!docInfo" class="pdf-empty-state">
          <div class="pdf-empty-icon">
            <FileSearch :size="26" />
          </div>
          <h2 class="pdf-empty-title">上传 PDF 开始要素提取与原页高亮</h2>
          <p class="pdf-empty-desc">
            在左侧工作台上传商业合同或招标文件并填写任意提取字段，系统将自动区分多金额冲突、在右侧高亮原文证据，并可一键导出带首页摘要的交付版 PDF。
          </p>
          <button type="button" class="btn btn-primary" @click="emit('loadSample')">
            立即加载 10 页示例合同体验
          </button>
        </div>

        <div v-else-if="pdfError" class="pdf-empty-state">
          <p class="pdf-empty-title">PDF 渲染出错</p>
          <p class="pdf-empty-desc">{{ pdfError }}</p>
        </div>

        <template v-else>
          <div
            v-for="pno in totalPages"
            :key="pno"
            :ref="(el) => setPageShellRef(pno, el)"
            :data-page-no="pno"
            class="pdf-page-shell"
            :class="{ 'drawing-mode': Boolean(drawingFieldId) }"
            :style="{
              width: `${pagePixelSize(pno).width}px`,
              height: `${pagePixelSize(pno).height}px`,
            }"
            @mousedown="onPageMouseDown(pno, $event)"
            @mousemove="onPageMouseMove(pno, $event)"
            @mouseup="onPageMouseUp(pno)"
          >
            <div class="pdf-page-num-pill tabular-nums">P{{ pno }}</div>
            <canvas :ref="(el) => setCanvasRef(pno, el)" class="pdf-canvas" />

            <!-- Precise Coordinate Highlight Layer -->
            <div class="pdf-overlay-layer">
              <div
                v-for="rect in overlaysByPage[pno] || []"
                :key="rect.key"
                class="highlight-box"
                :class="{ pulsing: pulsingKey === rect.key }"
                :style="boxStyle(rect)"
                :title="`${rect.fieldName}：${rect.value}`"
                @click.stop="emit('selectField', rect.fieldId)"
              >
                <span
                  v-if="showLabels && rect.isFirst"
                  class="highlight-tag"
                  :style="{ backgroundColor: rect.color }"
                >
                  {{ rect.fieldName }}
                </span>
              </div>

              <div
                v-if="draftDraw && draftDraw.pageNo === pno"
                class="draft-rect"
                :style="{
                  left: `${Math.min(draftDraw.startX, draftDraw.curX)}px`,
                  top: `${Math.min(draftDraw.startY, draftDraw.curY)}px`,
                  width: `${Math.abs(draftDraw.curX - draftDraw.startX)}px`,
                  height: `${Math.abs(draftDraw.curY - draftDraw.startY)}px`,
                }"
              />
            </div>
          </div>
        </template>
      </div>
    </template>
  </main>
</template>
