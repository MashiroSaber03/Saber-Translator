<script setup lang="ts">
import UiField from '@/components/ui/UiField.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import { ref } from 'vue'
import { useInsightStore } from '@/stores/insightStore'
import type { StoreImageGenConfig } from '@/types/insight'
import OnlineModelSelect from '@/components/settings/OnlineModelSelect.vue'
import { onlineModelProvider, type OnlineModelChoice } from '@/config/onlineModels'
import InsightSettingsPanel from './InsightSettingsPanel.vue'
import { useInsightSettingsDraft } from './useInsightSettingsDraft'

const emit = defineEmits<{
  (e: 'update:config', config: StoreImageGenConfig): void
}>()

const insightStore = useInsightStore()
const initialProvider = insightStore.config.imageGen.provider

const provider = ref(initialProvider)
const onlineModelId = ref(insightStore.config.imageGen.onlineModelId)
const apiKey = ref(insightStore.config.imageGen.apiKey)
const model = ref(insightStore.config.imageGen.model)
const baseUrl = ref(insightStore.config.imageGen.baseUrl)
const transportRetries = ref(insightStore.config.imageGen.transportRetries)
const businessRetries = ref(insightStore.config.imageGen.businessRetries)
const timeoutSeconds = ref(insightStore.config.imageGen.timeoutSeconds)


function onProviderChange(): void {
  applyDraftConfig(insightStore.switchImageGenProviderDraft(buildDraftConfig()))
}

function applyOnlineModel(choice: OnlineModelChoice): void {
  provider.value = onlineModelProvider(choice.connection.provider)
  onProviderChange()
  onlineModelId.value = choice.id
  apiKey.value = ''
  model.value = choice.modelName
  baseUrl.value = choice.connection.baseUrl
}

function buildDraftConfig(): StoreImageGenConfig {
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

function applyDraftConfig(config: StoreImageGenConfig): void {
  onlineModelId.value = config.onlineModelId
  provider.value = config.provider
  apiKey.value = config.apiKey
  model.value = config.model
  baseUrl.value = config.baseUrl
  transportRetries.value = config.transportRetries
  businessRetries.value = config.businessRetries
  timeoutSeconds.value = config.timeoutSeconds
}

useInsightSettingsDraft<StoreImageGenConfig>({
  sources: [provider, apiKey, model, baseUrl, onlineModelId, transportRetries, businessRetries, timeoutSeconds],
  buildDraft: buildDraftConfig,
  emitDraft: config => emit('update:config', config),
})
</script>

<template>
  <InsightSettingsPanel
    class="imagegen-settings-tab"
    description="生图模型支持 gpt2api、New API 与自定义 OpenAI 兼容服务；带参考图时会自动使用图片编辑路由。"
  >
    <OnlineModelSelect
      role="insight_image_gen" input-id="insight-imagegen-provider"
      :model-id="onlineModelId" @select="applyOnlineModel"
    />

    <UiField variant="settings" label="传输重试次数" hint="网络超时、连接错误、429/5xx" control-id="insight-imagegen-transport-retries">
      <UiNumberField v-model="transportRetries" input-id="insight-imagegen-transport-retries" :min="0" />
    </UiField>

    <UiField variant="settings" label="业务重试次数" hint="空图片或结果不可解析" control-id="insight-imagegen-business-retries">
      <UiNumberField v-model="businessRetries" input-id="insight-imagegen-business-retries" :min="0" />
    </UiField>

    <UiField variant="settings" label="单次请求超时（秒）" hint="0 表示不限制；大于 0 时作为单次生图 HTTP 请求超时" control-id="insight-imagegen-timeout-seconds">
      <UiNumberField v-model="timeoutSeconds" input-id="insight-imagegen-timeout-seconds" :min="0" :step="0.1" />
    </UiField>
  </InsightSettingsPanel>
</template>

<style scoped>
.imagegen-settings-tab {
  --ui-number-field-width: 100%;
  --ui-number-field-input-width: 100%;
  --ui-number-field-text-align: left;
}
</style>
