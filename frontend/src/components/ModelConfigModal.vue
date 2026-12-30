<script setup lang="ts">
import { ChevronDown, ChevronRight, PlugZap, X } from 'lucide-vue-next'
import { reactive, ref, watch } from 'vue'
import { testModelConnection } from '../api/client'
import type { ModelConfig, TestConnectionResponse } from '../types/api'

const props = defineProps<{
  open: boolean
  modelValue: ModelConfig
}>()

const emit = defineEmits<{
  (e: 'close'): void
  (e: 'save', cfg: ModelConfig): void
}>()

const draft = reactive<ModelConfig>({ ...props.modelValue })
const showAdvanced = ref(false)
const showApiKey = ref(false)
const testing = ref(false)
const testResult = ref<TestConnectionResponse | null>(null)

watch(
  () => props.open,
  (isOpen) => {
    if (isOpen) {
      Object.assign(draft, props.modelValue)
      testResult.value = null
    }
  },
)

const presets = [
  {
    label: '本地 vLLM (Qwen3-8B)',
    baseUrl: 'http://127.0.0.1:8003/v1',
    apiKey: 'EMPTY',
    model: 'Qwen3-8B',
    disableThinking: true,
  },
  {
    label: '本地 Ollama (Qwen2.5)',
    baseUrl: 'http://127.0.0.1:11434/v1',
    apiKey: 'ollama',
    model: 'qwen2.5:14b',
    disableThinking: false,
  },
  {
    label: '阿里云百炼 (DashScope)',
    baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    apiKey: '',
    model: 'qwen-plus',
    disableThinking: true,
  },
  {
    label: 'DeepSeek OpenAI 兼容',
    baseUrl: 'https://api.deepseek.com/v1',
    apiKey: '',
    model: 'deepseek-chat',
    disableThinking: false,
  },
]

function applyPreset(p: (typeof presets)[number]) {
  draft.engine_mode = 'openai'
  draft.llm_base_url = p.baseUrl
  if (p.apiKey) draft.llm_api_key = p.apiKey
  draft.llm_model = p.model
  draft.disable_thinking = p.disableThinking
  testResult.value = null
}

async function handleTest() {
  testing.value = true
  testResult.value = null
  try {
    const res = await testModelConnection(
      draft.llm_base_url,
      draft.llm_api_key,
      draft.llm_model,
    )
    testResult.value = res
    if (res.ok && res.available_models.length > 0 && !draft.llm_model) {
      draft.llm_model = res.available_models[0]
    }
  } catch (err) {
    testResult.value = {
      ok: false,
      latency_ms: 0,
      message: err instanceof Error ? err.message : '测试失败',
      available_models: [],
    }
  } finally {
    testing.value = false
  }
}

function handleSave() {
  emit('save', { ...draft })
  emit('close')
}
</script>

<template>
  <div v-if="open" class="modal-backdrop" @click.self="emit('close')">
    <div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="model-modal-title">
      <div class="modal-header">
        <h2 id="model-modal-title" class="modal-title">工作台模型与解析服务配置</h2>
        <button type="button" class="btn btn-ghost btn-icon" @click="emit('close')">
          <X :size="16" />
        </button>
      </div>

      <div class="modal-body">
        <div class="form-field">
          <span class="form-label">抽取引擎模式</span>
          <div class="engine-cards">
            <button
              id="engine-mode-openai"
              type="button"
              class="engine-card"
              :class="{ active: draft.engine_mode === 'openai' }"
              @click="draft.engine_mode = 'openai'"
            >
              <span class="engine-card-title">OpenAI 兼容大模型（推荐）</span>
              <span class="engine-card-desc">
                支持本地 vLLM / Qwen / Ollama 及任意 OpenAI 兼容接口，具备多金额语义消歧能力
              </span>
            </button>

            <button
              id="engine-mode-local-demo"
              type="button"
              class="engine-card"
              :class="{ active: draft.engine_mode === 'local_demo' }"
              @click="draft.engine_mode = 'local_demo'"
            >
              <span class="engine-card-title">本地快速试跑模式（无需模型）</span>
              <span class="engine-card-desc">
                零外部 LLM 依赖，立即体验双轨解析、多候选切换、原页高亮与首页摘要导出
              </span>
            </button>
          </div>
        </div>

        <template v-if="draft.engine_mode === 'openai'">
          <div class="form-field">
            <span class="form-label">快捷预设</span>
            <div class="preset-row">
              <button
                v-for="p in presets"
                :key="p.label"
                type="button"
                class="template-chip"
                @click="applyPreset(p)"
              >
                {{ p.label }}
              </button>
            </div>
          </div>

          <div class="form-grid">
            <div class="form-field full">
              <label class="form-label" for="cfg-llm-base-url">API Base URL（OpenAI 兼容）</label>
              <input
                id="cfg-llm-base-url"
                v-model="draft.llm_base_url"
                class="input-std"
                placeholder="例如：http://127.0.0.1:8003/v1"
              />
            </div>

            <div class="form-field">
              <label class="form-label" for="cfg-llm-model">模型名称（Model）</label>
              <input
                id="cfg-llm-model"
                v-model="draft.llm_model"
                class="input-std"
                list="discovered-models"
                placeholder="例如：Qwen3-8B / Qwen2.5-14B-Instruct"
              />
              <datalist id="discovered-models">
                <option
                  v-for="m in testResult?.available_models || []"
                  :key="m"
                  :value="m"
                />
              </datalist>
            </div>

            <div class="form-field">
              <label class="form-label" for="cfg-llm-apikey">API Key</label>
              <div style="display: flex; gap: 6px">
                <input
                  id="cfg-llm-apikey"
                  v-model="draft.llm_api_key"
                  :type="showApiKey ? 'text' : 'password'"
                  class="input-std"
                  placeholder="本地部署可填 EMPTY"
                />
                <button
                  type="button"
                  class="btn btn-sm"
                  @click="showApiKey = !showApiKey"
                >
                  {{ showApiKey ? '隐藏' : '显示' }}
                </button>
              </div>
            </div>

            <div class="form-field">
              <label class="form-label" for="cfg-temp">Temperature（推荐 0）</label>
              <input
                id="cfg-temp"
                v-model.number="draft.temperature"
                type="number"
                step="0.1"
                min="0"
                max="1"
                class="input-std"
              />
            </div>

            <div class="form-field" style="justify-content: flex-end">
              <label style="display: flex; align-items: center; gap: 8px; cursor: pointer">
                <input v-model="draft.disable_thinking" type="checkbox" />
                <span class="form-label">关闭 Qwen3 思考链（显著提速）</span>
              </label>
              <span class="form-help">向 vLLM/SGLang 传递 enable_thinking=false</span>
            </div>
          </div>

          <div style="display: flex; align-items: center; gap: 10px">
            <button
              id="btn-test-llm-conn"
              type="button"
              class="btn"
              :disabled="testing"
              @click="handleTest"
            >
              <PlugZap :size="14" />
              {{ testing ? '测试中...' : '测试模型连通性' }}
            </button>
            <span class="form-help">配置仅保存在当前浏览器 localStorage，随时可切换。</span>
          </div>

          <div
            v-if="testResult"
            class="conn-banner"
            :class="testResult.ok ? 'ok' : 'err'"
          >
            <span>{{ testResult.message }}</span>
            <span class="tabular-nums">{{ testResult.latency_ms }} ms</span>
          </div>
        </template>

        <div>
          <button
            type="button"
            class="alt-toggle-btn"
            @click="showAdvanced = !showAdvanced"
          >
            <component :is="showAdvanced ? ChevronDown : ChevronRight" :size="14" />
            高级流水线配置（瞬时 Embedding / Reranker / GPU OCR / 复杂扫描表格精析）
          </button>

          <div v-if="showAdvanced" class="advanced-box" style="margin-top: 8px">
            <div class="form-grid">
              <div class="form-field">
                <label class="form-label">Embedding Base URL（可选，瞬时语义检索）</label>
                <input
                  v-model="draft.embedding_base_url"
                  class="input-std"
                  placeholder="留空仅用结构+BM25，如 http://127.0.0.1:8002/v1"
                />
              </div>
              <div class="form-field">
                <label class="form-label">Embedding 模型名</label>
                <input
                  v-model="draft.embedding_model"
                  class="input-std"
                  placeholder="Qwen3-Embedding-0.6B"
                />
              </div>

              <div class="form-field">
                <label class="form-label">Reranker URL（可选，精排去干扰）</label>
                <input
                  v-model="draft.reranker_url"
                  class="input-std"
                  placeholder="如 http://127.0.0.1:8002/rerank"
                />
              </div>
              <div class="form-field">
                <label class="form-label">Reranker 模型名</label>
                <input
                  v-model="draft.reranker_model"
                  class="input-std"
                  placeholder="Qwen3-Reranker-0.6B"
                />
              </div>

              <div class="form-field">
                <label class="form-label">外部 GPU OCR 服务 URL（可选）</label>
                <input
                  v-model="draft.ocr_service_url"
                  class="input-std"
                  placeholder="留空自动使用内置 RapidOCR，如 http://127.0.0.1:8001"
                />
              </div>
              <div class="form-field">
                <label class="form-label">复杂扫描表格按需精析策略</label>
                <select v-model="draft.complex_table_mode" class="select-std">
                  <option value="auto">自动最优（VL → MinerU 单页 → 2D 空间对齐）</option>
                  <option value="vl">仅 PaddleOCR-VL / Qwen-VL 视觉精析</option>
                  <option value="mineru">仅现有 MinerU 单页接口</option>
                  <option value="spatial">仅内置 2D 空间表格对齐（零显存）</option>
                </select>
              </div>

              <div class="form-field">
                <label class="form-label">VL 视觉精析 Base URL（可选）</label>
                <input
                  v-model="draft.vl_base_url"
                  class="input-std"
                  placeholder="如 http://127.0.0.1:8004/v1"
                />
              </div>
              <div class="form-field">
                <label class="form-label">现有 MinerU 单页接口 URL（可选）</label>
                <input
                  v-model="draft.mineru_url"
                  class="input-std"
                  placeholder="仅对命中复杂扫描页切 1 页发送"
                />
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="modal-footer">
        <button type="button" class="btn" @click="emit('close')">取消</button>
        <button id="btn-save-model-config" type="button" class="btn btn-primary" @click="handleSave">
          保存配置
        </button>
      </div>
    </div>
  </div>
</template>
