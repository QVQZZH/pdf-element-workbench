<script setup lang="ts">
import { Download, Eye, FileJson, FileText, Settings2, Sparkles } from 'lucide-vue-next'
import type { ModelConfig, UploadDocumentResponse } from '../types/api'

defineProps<{
  docInfo: UploadDocumentResponse | null
  modelConfig: ModelConfig
  viewMode: 'interactive' | 'exported'
  hasResults: boolean
  exporting: boolean
}>()

const emit = defineEmits<{
  (e: 'update:viewMode', mode: 'interactive' | 'exported'): void
  (e: 'openModelConfig'): void
  (e: 'exportPdf'): void
  (e: 'exportJson'): void
}>()
</script>

<template>
  <header class="topbar">
    <div class="topbar-left">
      <div class="brand">
        <div class="brand-mark" aria-hidden="true">
          <Sparkles :size="16" />
        </div>
        <h1 class="brand-title">PDF 要素提取与高亮工作台</h1>
      </div>

      <div v-if="docInfo" class="doc-pill" :title="`${docInfo.filename} · ${docInfo.stats.total_pages}页 (数字${docInfo.stats.digital_pages}/扫描${docInfo.stats.ocr_pages})`">
        <FileText :size="13" style="flex-shrink: 0" />
        <span class="doc-pill-name">{{ docInfo.filename }}</span>
        <span class="doc-pill-meta tabular-nums">
          {{ docInfo.stats.total_pages }}页
        </span>
      </div>
    </div>

    <div class="topbar-center">
      <div class="segmented" role="tablist" aria-label="视图模式切换">
        <button
          id="view-mode-interactive"
          type="button"
          class="segmented-btn"
          :class="{ active: viewMode === 'interactive' }"
          @click="emit('update:viewMode', 'interactive')"
        >
          <Eye :size="14" />
          交互核对
        </button>
        <button
          id="view-mode-exported"
          type="button"
          class="segmented-btn"
          :class="{ active: viewMode === 'exported' }"
          :disabled="!docInfo"
          @click="emit('update:viewMode', 'exported')"
        >
          <FileText :size="14" />
          交付版预览
        </button>
      </div>
    </div>

    <div class="topbar-right">
      <button
        id="btn-open-model-config"
        type="button"
        class="btn btn-subtle"
        @click="emit('openModelConfig')"
      >
        <span
          class="status-dot"
          :class="modelConfig.engine_mode === 'openai' ? 'online' : 'demo'"
        />
        <Settings2 :size="14" />
        <span>
          {{
            modelConfig.engine_mode === 'openai'
              ? `模型: ${modelConfig.llm_model || '未配置'}`
              : '本地试跑模式'
          }}
        </span>
      </button>

      <button
        id="btn-export-json"
        type="button"
        class="btn"
        :disabled="!hasResults"
        @click="emit('exportJson')"
      >
        <FileJson :size="14" />
        导出 JSON
      </button>

      <button
        id="btn-export-pdf"
        type="button"
        class="btn btn-primary"
        :disabled="!docInfo || exporting"
        @click="emit('exportPdf')"
      >
        <Download :size="14" />
        {{ exporting ? '合成中...' : '导出标注 PDF' }}
      </button>
    </div>
  </header>
</template>
