<script setup lang="ts">
import OnlineModelSelect from './OnlineModelSelect.vue'
import { onlineModelProvider, onlineSelection, type OnlineModelChoice } from '@/config/onlineModels'
import { computed } from 'vue'
import ProductFormSection from '@/components/product/ProductFormSection.vue'
import { useSettingsStore } from '@/stores/settings'
import { VALEN_MODEL_KEYS } from '@/utils/localModelAvailability'

const settings = useSettingsStore()
const provider = computed(() => settings.fontMatchingProvider)
const config = computed(() => settings.providerConfigs.fontMatching[provider.value] ?? {})
const localOptions = Object.keys(VALEN_MODEL_KEYS).map(model => ({ value: model, label: model }))

function selectLocal(modelName: string): void {
  settings.providerConfigs.fontMatching.valen = { modelName, customBaseUrl: '' }
  settings.fontMatchingProvider = 'valen'
}

function selectOnlineModel(model: OnlineModelChoice): void {
  const id = onlineModelProvider(model.connection.provider)
  settings.providerConfigs.fontMatching[id] = onlineSelection(model)
  settings.fontMatchingProvider = id
}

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
  </ProductFormSection>
</template>
