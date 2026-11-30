<script setup lang="ts">
import OnlineModelSelect from './OnlineModelSelect.vue'
import { onlineModelProvider, onlineSelection, type OnlineModelChoice } from '@/config/onlineModels'
import { computed, ref, watch } from 'vue'
import { getFontMatchConfiguration } from '@/api/v2/fontMatching'
import ProductFormSection from '@/components/product/ProductFormSection.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import { usePublicUserAccess } from '@/composables/usePublicUserAccess'
import { useSettingsStore } from '@/stores/settings'
import { VALEN_MODEL_KEYS } from '@/utils/localModelAvailability'

const props = defineProps<{ active: boolean }>()
const settings = useSettingsStore()
const publicAccess = usePublicUserAccess()
const provider = computed(() => settings.fontMatchingProvider)
const config = computed(() => settings.providerConfigs.fontMatching[provider.value] ?? {})
const runtimeReady = ref(false)
const error = ref('')
const localOptions = computed(() => Object.keys(VALEN_MODEL_KEYS).map(model => ({
  value: model, label: model, disabled: publicAccess.restricted() && !runtimeReady.value,
})))

function selectLocal(modelName: string): void {
  settings.providerConfigs.fontMatching.valen = { modelName, customBaseUrl: '' }
  settings.fontMatchingProvider = 'valen'
}

function selectOnlineModel(model: OnlineModelChoice): void {
  const id = onlineModelProvider(model.connection.provider)
  settings.providerConfigs.fontMatching[id] = onlineSelection(model)
  settings.fontMatchingProvider = id
}

watch([() => props.active, publicAccess.restricted], async ([active, restricted], _, onCleanup) => {
  error.value = ''
  if (!active || !restricted) return
  const request = new AbortController()
  onCleanup(() => request.abort())
  try {
    const result = await getFontMatchConfiguration(request.signal)
    if (!request.signal.aborted) runtimeReady.value = result.valenRuntimeReady
  } catch (cause) {
    if (!request.signal.aborted) {
      error.value = cause instanceof Error ? cause.message : '读取模型状态失败'
    }
  }
}, { immediate: true })

</script>

<template>
  <ProductFormSection>
    <template #title>字体匹配</template>
    <OnlineModelSelect
      role="font_matching" label="决策模型" input-id="fontMatchProvider"
      :model-id="provider === 'valen' ? undefined : config.onlineModelId"
      :local-provider="provider === 'valen' ? config.modelName : undefined"
      :local-options="localOptions" :local-model-keys="VALEN_MODEL_KEYS"
      @select="selectOnlineModel" @local="selectLocal"
    />
    <ProductStatusBanner v-if="error" tone="warning" role="status">{{ error }}</ProductStatusBanner>
  </ProductFormSection>
</template>
