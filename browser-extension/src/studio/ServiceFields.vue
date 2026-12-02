<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import SelectControl from './SelectControl.vue'
import NumberControl from './NumberControl.vue'
import {
  getProviderManifest,
  getProviderOptionsForCapability,
  isLocalProviderId,
  type ProviderCapability,
} from '../../../vue-frontend/src/config/aiProviders'
import type { OpenAICompatibleOptions } from '../../../vue-frontend/src/types/openaiSettings'
import type { PluginSettingsApi } from '../../../vue-frontend/src/types/browserExtensionSettings'
import type { components } from '../../../vue-frontend/src/api/generated/v2'
import type { OnlineModelChoice, OnlineModelRole } from '../../../vue-frontend/src/config/onlineModels'
import OnlineModelControl from './OnlineModelControl.vue'
export interface ServiceConfig {
  provider: string
  onlineModelId?: string
  modelName: string
  customBaseUrl: string
  openaiOptions: OpenAICompatibleOptions
  prompt?: string
}
const props = defineProps<{
  config: ServiceConfig
  domain: OnlineModelRole
  capability: ProviderCapability
  api: PluginSettingsApi
  onlineModels: OnlineModelChoice[]
}>()
const emit = defineEmits<{
  change: [patch: Partial<ServiceConfig>]
  provider: [value: string]
  'select-online': [model: OnlineModelChoice]
}>()
const diagnosing = ref(false),
  message = ref(''),
  failed = ref(false)
const models = ref<{ value: string; label: string }[]>([])
const options = computed(() =>
  getProviderOptionsForCapability(props.capability).filter(option => isLocalProviderId(option.value))
)
const metadata = computed(() => getProviderManifest(props.config.provider))
const extra = ref('')
watch(
  () => props.config.openaiOptions.request.extraBody,
  value => {
    extra.value = value ? JSON.stringify(value, null, 2) : ''
  },
  { immediate: true }
)
watch(
  () => props.config.provider,
  () => {
    models.value = []
    message.value = ''
  }
)
function execution(patch: Partial<OpenAICompatibleOptions['execution']>) {
  emit('change', {
    openaiOptions: {
      ...props.config.openaiOptions,
      execution: { ...props.config.openaiOptions.execution, ...patch },
    },
  })
}
function extraBody(event: Event) {
  const node = event.target as HTMLTextAreaElement
  try {
    const body = node.value.trim() ? JSON.parse(node.value) : undefined
    if (node.value.trim() && (!body || typeof body !== 'object' || Array.isArray(body)))
      throw new Error('请输入 JSON 对象')
    if (
      body &&
      Object.keys(body).some(key =>
        ['model', 'messages', 'temperature', 'response_format', 'stream'].includes(key)
      )
    )
      throw new Error('不能覆盖 model、messages、temperature、response_format 或 stream 字段')
    node.setCustomValidity('')
    emit('change', {
      openaiOptions: {
        ...props.config.openaiOptions,
        request: { ...props.config.openaiOptions.request, extraBody: body },
      },
    })
  } catch (e) {
    node.setCustomValidity(
      e instanceof SyntaxError ? '请输入有效的 JSON 对象' : (e as Error).message
    )
    node.reportValidity()
  }
}
async function diagnose(kind: 'models' | 'connection') {
  diagnosing.value = true
  failed.value = false
  message.value = ''
  const provider = props.config.provider
  const body = {
    provider,
    domain: props.domain,
    baseUrl: props.config.customBaseUrl,
  }
  try {
    if (kind === 'models') {
      const result = await props.api<components['schemas']['ModelCatalogResponse']>(
        '/model-catalog',
        'POST',
        body
      )
      if (props.config.provider !== provider) return
      models.value = result.models.map(m => ({ value: m.id, label: m.name || m.id }))
      message.value = `已获取 ${models.value.length} 个模型`
    } else {
      const kind = props.domain === 'ai_vision_ocr' ? 'ai_vision_ocr'
        : provider === 'sakura' ? 'sakura' : 'ai_translate'
      const request = kind === 'sakura' ? { domain: body.domain, baseUrl: body.baseUrl } : {
        ...body, model: props.config.modelName,
        ...(kind === 'ai_vision_ocr' ? { prompt: props.config.prompt } : {}) }
      const result = await props.api<components['schemas']['ConnectionTestResponse']>(
        `/connection-tests/${kind}`,
        'POST',
        request
      )
      if (props.config.provider !== provider) return
      message.value = result.message ?? (result.success ? '连接成功' : '连接失败')
      failed.value = !result.success
    }
  } catch (e) {
    if (props.config.provider !== provider) return
    message.value = (e as Error).message
    failed.value = true
  } finally {
    diagnosing.value = false
  }
}
</script>
<template>
  <OnlineModelControl
    :api="api" :role="domain" :models="onlineModels" :model-id="config.onlineModelId"
    :local-provider="metadata?.isLocal ? config.provider : undefined" :local-options="options"
    @local="emit('provider', $event)" @select="emit('select-online', $event)"
  />
  <label v-if="metadata?.isLocal && metadata.requiresModel" class="field"
    >本地模型名称<input
      :value="config.modelName"
      @input="emit('change', { modelName: ($event.target as HTMLInputElement).value })"
  /></label>
  <SelectControl
    v-if="metadata?.isLocal && models.length"
    :model-value="config.modelName"
    :options="models"
    label="选择已获取的模型"
    searchable
    @update:model-value="value => emit('change', { modelName: String(value) })"
  />
  <div v-if="metadata?.isLocal" class="actions">
    <button
      v-if="metadata?.capabilities.includes('modelFetch')"
      type="button"
      class="button"
      :disabled="diagnosing"
      @click="diagnose('models')"
    >
      获取模型列表</button
    ><button type="button" class="button" :disabled="diagnosing" @click="diagnose('connection')">
      测试连接
    </button>
  </div>
  <div v-if="message" class="notice" :class="{ error: failed }" role="status">{{ message }}</div>
  <details class="disclosure">
    <summary>请求参数<span class="chevron" /></summary>
    <NumberControl
      v-if="metadata?.kind === 'openai_compatible'"
      :model-value="config.openaiOptions.execution.rpmLimit"
      label="RPM 限制"
      :min="0"
      :max="100000"
      @update:model-value="rpmLimit => execution({ rpmLimit })"
    />
    <div class="field-grid">
      <NumberControl
        :model-value="config.openaiOptions.execution.businessRetries"
        label="业务重试次数"
        :min="0"
        :max="100"
        @update:model-value="businessRetries => execution({ businessRetries })"
      /><NumberControl
        :model-value="config.openaiOptions.execution.transportRetries"
        label="传输重试次数"
        :min="0"
        :max="100"
        @update:model-value="transportRetries => execution({ transportRetries })"
      />
    </div>
    <label v-if="metadata?.supportsStream || metadata?.kind === 'local'" class="switch-field"
      >流式调用<input
        class="switch"
        type="checkbox"
        :checked="config.openaiOptions.execution.useStream"
        @change="execution({ useStream: ($event.target as HTMLInputElement).checked })"
    /></label>
    <label v-if="metadata?.kind === 'openai_compatible'" class="field"
      >附加请求字段（JSON）<textarea
        v-model="extra"
        rows="4"
        placeholder="留空时使用模型默认值"
        @change="extraBody"
      />
    </label>
  </details>
</template>
