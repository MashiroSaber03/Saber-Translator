<script setup lang="ts">
import UiField from '@/components/ui/UiField.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import { ref } from 'vue'
import { useInsightStore } from '@/stores/insightStore'
import type { StoreImageGenConfig } from '@/types/insight'
import OnlineModelSelect from '@/components/settings/OnlineModelSelect.vue'
import type { OnlineModelChoice } from '@/config/onlineModels'
import InsightSettingsPanel from './InsightSettingsPanel.vue'
import { useInsightSettingsDraft } from './useInsightSettingsDraft'

const emit = defineEmits<{
  (e: 'update:config', config: StoreImageGenConfig): void
}>()
const props = withDefaults(defineProps<{ section?: 'imageGen' | 'imageEdit' }>(), { section: 'imageGen' })

const insightStore = useInsightStore()
const initial = insightStore.config[props.section]
const role = props.section === 'imageGen' ? 'insight_image_gen' : 'insight_image_edit'
const label = props.section === 'imageGen' ? '文生图模型' : '图生图模型'
const provider = ref(initial.provider)
const onlineModelId = ref(initial.onlineModelId)
const apiKey = ref(initial.apiKey)
const model = ref(initial.model)
const baseUrl = ref(initial.baseUrl)
const transportRetries = ref(initial.transportRetries)
const businessRetries = ref(initial.businessRetries)
const timeoutSeconds = ref(initial.timeoutSeconds)

function applyOnlineModel(choice: OnlineModelChoice): void {
  applyDraftConfig(insightStore.onlineModelDraft(props.section, choice, buildDraftConfig()))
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
    :description="section === 'imageGen' ? '用于只有文字提示的生成。' : '用于带参考图的生成。'"
  >
    <OnlineModelSelect
      :role="role" :input-id="role + '-provider'" :label="label"
      :model-id="onlineModelId" @select="applyOnlineModel"
    />

    <UiField variant="settings" label="传输重试次数" hint="网络超时、连接错误、429/5xx" :control-id="role + '-transport-retries'">
      <UiNumberField v-model="transportRetries" :input-id="role + '-transport-retries'" :min="0" />
    </UiField>

    <UiField variant="settings" label="业务重试次数" hint="空图片或结果不可解析" :control-id="role + '-business-retries'">
      <UiNumberField v-model="businessRetries" :input-id="role + '-business-retries'" :min="0" />
    </UiField>

    <UiField variant="settings" label="单次请求超时（秒）" hint="0 表示不限制；大于 0 时作为单次生图 HTTP 请求超时" :control-id="role + '-timeout-seconds'">
      <UiNumberField v-model="timeoutSeconds" :input-id="role + '-timeout-seconds'" :min="0" :step="0.1" />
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
