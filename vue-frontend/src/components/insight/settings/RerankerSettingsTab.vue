<script setup lang="ts">
import UiField from '@/components/ui/UiField.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import { ref } from 'vue'
import { useInsightStore } from '@/stores/insightStore'
import type { StoreRerankerConfig } from '@/types/insight'
import OnlineModelSelect from '@/components/settings/OnlineModelSelect.vue'
import { onlineModelProvider, type OnlineModelChoice } from '@/config/onlineModels'
import InsightSettingsPanel from './InsightSettingsPanel.vue'
import { useInsightSettingsDraft } from './useInsightSettingsDraft'

const emit = defineEmits<{
  (e: 'showMessage', message: string, type: 'success' | 'error'): void
  (e: 'update:config', config: StoreRerankerConfig): void
}>()

const insightStore = useInsightStore()

const provider = ref(insightStore.config.reranker.provider)
const onlineModelId = ref(insightStore.config.reranker.onlineModelId)
const apiKey = ref(insightStore.config.reranker.apiKey)
const model = ref(insightStore.config.reranker.model)
const baseUrl = ref(insightStore.config.reranker.baseUrl ?? '')
const transportRetries = ref(insightStore.config.reranker.transportRetries ?? 3)
const businessRetries = ref(insightStore.config.reranker.businessRetries ?? 3)
const timeoutSeconds = ref(insightStore.config.reranker.timeoutSeconds ?? 0)

function onProviderChange(): void {
  applyDraftConfig(insightStore.switchRerankerProviderDraft(buildDraftConfig()))
}

function applyOnlineModel(choice: OnlineModelChoice): void {
  provider.value = onlineModelProvider(choice.connection.provider)
  onProviderChange()
  onlineModelId.value = choice.id
  apiKey.value = ''
  model.value = choice.modelName
  baseUrl.value = choice.connection.baseUrl
}

function buildDraftConfig(): StoreRerankerConfig {
  return {
    onlineModelId: onlineModelId.value,
    provider: provider.value,
    apiKey: apiKey.value,
    model: model.value,
    baseUrl: baseUrl.value,
    transportRetries: transportRetries.value,
    businessRetries: businessRetries.value,
    timeoutSeconds: timeoutSeconds.value,
  }
}

function applyDraftConfig(config: StoreRerankerConfig): void {
  onlineModelId.value = config.onlineModelId
  provider.value = config.provider
  apiKey.value = config.apiKey
  model.value = config.model
  baseUrl.value = config.baseUrl ?? ''
  transportRetries.value = config.transportRetries ?? 3
  businessRetries.value = config.businessRetries ?? 3
  timeoutSeconds.value = config.timeoutSeconds ?? 0
}

useInsightSettingsDraft<StoreRerankerConfig>({
  sources: [
    provider,
    apiKey,
    model,
    baseUrl,
    onlineModelId,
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
    class="reranker-settings-tab"
    description="Reranker（重排序模型）用于对搜索结果进行重新排序，提高问答准确性。"
  >
    <OnlineModelSelect
      role="insight_reranker" input-id="reranker-provider"
      :model-id="onlineModelId" @select="applyOnlineModel"
    />

    <UiField
      variant="settings"
      label="传输重试次数"
      hint="网络超时、连接错误、429/5xx"
      control-id="reranker-transport-retries"
    >
      <UiNumberField
        v-model="transportRetries"
        input-id="reranker-transport-retries"
        :min="0"
      />
    </UiField>

    <UiField
      variant="settings"
      label="业务重试次数"
      hint="空结果或结构无效"
      control-id="reranker-business-retries"
    >
      <UiNumberField
        v-model="businessRetries"
        input-id="reranker-business-retries"
        :min="0"
      />
    </UiField>

    <UiField
      variant="settings"
      label="单次请求超时（秒）"
      hint="0 表示不限制；大于 0 时作为单次重排序 HTTP 请求超时"
      control-id="reranker-timeout-seconds"
    >
      <UiNumberField
        v-model="timeoutSeconds"
        input-id="reranker-timeout-seconds"
        :min="0"
        :step="0.1"
      />
    </UiField>
  </InsightSettingsPanel>
</template>

<style scoped>
.reranker-settings-tab {
  --ui-number-field-width: 100%;
  --ui-number-field-input-width: 100%;
  --ui-number-field-text-align: left;
}
</style>
