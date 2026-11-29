<script setup lang="ts">
import UiField from '@/components/ui/UiField.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import { ref } from 'vue'
import { isLocalProviderId } from '@/config/aiProviders'
import { useInsightStore } from '@/stores/insightStore'
import * as insightApi from '@/api/insight'
import type { StoreEmbeddingConfig } from '@/types/insight'
import InsightModelProviderSection from './InsightModelProviderSection.vue'
import { onlineModelProvider, type OnlineModelChoice } from '@/config/onlineModels'
import InsightSettingsPanel from './InsightSettingsPanel.vue'
import { useInsightSettingsDraft } from './useInsightSettingsDraft'
import { useInsightModelFetch } from './useInsightModelFetch'
import { useInsightConnectionTest } from './useInsightConnectionTest'
import { EMBEDDING_PROVIDER_OPTIONS } from './types'

const emit = defineEmits<{
  (e: 'showMessage', message: string, type: 'success' | 'error'): void
  (e: 'update:config', config: StoreEmbeddingConfig): void
}>()

const insightStore = useInsightStore()

const provider = ref(insightStore.config.embedding.provider)
const onlineModelId = ref(insightStore.config.embedding.onlineModelId)
const apiKey = ref(insightStore.config.embedding.apiKey)
const model = ref(insightStore.config.embedding.model)
const baseUrl = ref(insightStore.config.embedding.baseUrl ?? '')
const rpmLimit = ref(insightStore.config.embedding.rpmLimit ?? 0)
const transportRetries = ref(insightStore.config.embedding.transportRetries ?? 3)
const businessRetries = ref(insightStore.config.embedding.businessRetries ?? 3)
const timeoutSeconds = ref(insightStore.config.embedding.timeoutSeconds ?? 0)

const localProviders = EMBEDDING_PROVIDER_OPTIONS.filter(option => isLocalProviderId(option.value))

const {
  isFetchingModels,
  modelOptions,
  modelCount,
  invalidateModelFetch,
  fetchModels,
  selectModel,
} = useInsightModelFetch({
  domain: 'insight_embedding',
  provider,
  apiKey,
  baseUrl,
  model,
  emitMessage: (message, type) => emit('showMessage', message, type),
})

const { isTesting, testConnection } = useInsightConnectionTest({
  sources: [
    provider,
    apiKey,
    model,
    baseUrl,
    rpmLimit,
    transportRetries,
    businessRetries,
    timeoutSeconds,
  ],
  snapshot: () => ({
    provider: provider.value,
    apiKey: apiKey.value,
    model: model.value,
    baseUrl: baseUrl.value,
    rpmLimit: rpmLimit.value,
    transportRetries: transportRetries.value,
    businessRetries: businessRetries.value,
    timeoutSeconds: timeoutSeconds.value,
  }),
  request: snapshot => insightApi.testEmbeddingConnection({
    provider: snapshot.provider,
    api_key: snapshot.apiKey,
    model: snapshot.model,
    base_url: snapshot.baseUrl,
  }),
  successMessage: 'Embedding 连接成功',
  emitMessage: (message, type) => emit('showMessage', message, type),
})

function selectLocal(value: string): void {
  provider.value = value
  onProviderChange()
  onlineModelId.value = undefined
}
function onProviderChange(): void {
  invalidateModelFetch()

  applyDraftConfig(insightStore.switchEmbeddingProviderDraft(buildDraftConfig()))
}

function applyOnlineModel(choice: OnlineModelChoice): void {
  provider.value = onlineModelProvider(choice.connection.provider)
  onProviderChange()
  onlineModelId.value = choice.id
  apiKey.value = ''
  model.value = choice.modelName
  baseUrl.value = choice.connection.baseUrl
}

function buildDraftConfig(): StoreEmbeddingConfig {
  return {
    onlineModelId: onlineModelId.value,
    provider: provider.value,
    apiKey: apiKey.value,
    model: model.value,
    baseUrl: baseUrl.value,
    rpmLimit: rpmLimit.value,
    transportRetries: transportRetries.value,
    businessRetries: businessRetries.value,
    timeoutSeconds: timeoutSeconds.value,
  }
}

function applyDraftConfig(config: StoreEmbeddingConfig): void {
  onlineModelId.value = config.onlineModelId
  provider.value = config.provider
  apiKey.value = config.apiKey
  model.value = config.model
  baseUrl.value = config.baseUrl ?? ''
  rpmLimit.value = config.rpmLimit ?? 0
  transportRetries.value = config.transportRetries ?? 3
  businessRetries.value = config.businessRetries ?? 3
  timeoutSeconds.value = config.timeoutSeconds ?? 0
}

useInsightSettingsDraft<StoreEmbeddingConfig>({
  sources: [
    provider,
    apiKey,
    model,
    baseUrl,
    onlineModelId,
    rpmLimit,
    transportRetries,
    businessRetries,
    timeoutSeconds,
  ],
  buildDraft: buildDraftConfig,
  emitDraft: config => emit('update:config', config),
})
</script>

<template>
  <InsightSettingsPanel
    class="embedding-settings-tab"
    description="Embedding（向量化模型）用于将文本转换为向量，支持语义搜索和问答功能。"
  >
    <InsightModelProviderSection
      role="insight_embedding" input-id="insight-embedding-provider"
      :model-id="onlineModelId"
      :local-provider="isLocalProviderId(provider) ? provider : undefined"
      :local-options="localProviders"
      v-model:model="model"
      model-input-id="insight-embedding-model"
      :fetching="isFetchingModels" :model-options="modelOptions" :model-count="modelCount"
      :testing="isTesting"
      @select="applyOnlineModel" @local="selectLocal"
      @model-change="selectModel" @fetch="fetchModels" @test="testConnection"
    />

    <UiField
      variant="settings"
      label="RPM 限制"
      hint="每分钟最大请求数，0 表示不限制"
      control-id="insight-embedding-rpm-limit"
    >
      <UiNumberField
        v-model="rpmLimit"
        input-id="insight-embedding-rpm-limit"
        :min="0"
      />
    </UiField>

    <UiField
      variant="settings"
      label="传输重试次数"
      hint="网络超时、连接错误、429/5xx"
      control-id="insight-embedding-transport-retries"
    >
      <UiNumberField
        v-model="transportRetries"
        input-id="insight-embedding-transport-retries"
        :min="0"
      />
    </UiField>

    <UiField
      variant="settings"
      label="业务重试次数"
      hint="空向量或数量不匹配"
      control-id="insight-embedding-business-retries"
    >
      <UiNumberField
        v-model="businessRetries"
        input-id="insight-embedding-business-retries"
        :min="0"
      />
    </UiField>

    <UiField
      variant="settings"
      label="单次请求超时（秒）"
      hint="0 表示不限制；大于 0 时作为单次 Embedding HTTP 请求超时"
      control-id="insight-embedding-timeout-seconds"
    >
      <UiNumberField
        v-model="timeoutSeconds"
        input-id="insight-embedding-timeout-seconds"
        :min="0"
        :step="0.1"
      />
    </UiField>
  </InsightSettingsPanel>
</template>

<style scoped>
.embedding-settings-tab {
  --ui-number-field-width: 100%;
  --ui-number-field-input-width: 100%;
  --ui-number-field-text-align: left;
}
</style>
