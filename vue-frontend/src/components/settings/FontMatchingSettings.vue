<script setup lang="ts">
import OnlineModelSelect from './OnlineModelSelect.vue'
import { onlineModelProvider, onlineSelection, type OnlineModelChoice } from '@/config/onlineModels'
import { computed, ref, watch } from 'vue'
import { getFontMatchConfiguration } from '@/api/v2/fontMatching'
import ProductFormSection from '@/components/product/ProductFormSection.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiField from '@/components/ui/UiField.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import { usePublicUserAccess } from '@/composables/usePublicUserAccess'
import { useSettingsStore } from '@/stores/settings'
import type { FontMatchingProviderConfig } from '@/stores/settings/types'

const props = defineProps<{ active: boolean }>()
const emit = defineEmits<{ manageModels: [] }>()
const settings = useSettingsStore()
const publicAccess = usePublicUserAccess()
const localProviders = [{ value: 'valen', label: 'Valen（本地）' }]
const valenModels = ['Valen-0.8B', 'Valen-2B'] as const
const provider = computed(() => settings.fontMatchingProvider)
const config = computed(() => settings.providerConfigs.fontMatching[provider.value] ?? {})
const readiness = ref<Awaited<ReturnType<typeof getFontMatchConfiguration>>>()
const status = ref<{ success: boolean; message: string }>()
const localOptions = computed(() => [
  { value: '', label: '请选择本地模型', disabled: true },
  ...valenModels.map(model => ({
    value: model,
    label: readiness.value?.installedValen.includes(model) ? model : `${model}（未安装）`,
    disabled: !readiness.value?.installedValen.includes(model),
  })),
])
function update(field: keyof FontMatchingProviderConfig, value: string | number): void {
  if (typeof value !== 'string') return
  settings.providerConfigs.fontMatching[provider.value] = { ...config.value, [field]: value }
}

function selectLocal(): void {
  settings.fontMatchingProvider = 'valen'
}

function selectOnlineModel(model: OnlineModelChoice): void {
  const id = onlineModelProvider(model.connection.provider)
  settings.providerConfigs.fontMatching[id] = onlineSelection(model)
  settings.fontMatchingProvider = id
}

watch([() => props.active, provider], async ([active, selected], _, onCleanup) => {
  status.value = undefined
  if (!active || selected !== 'valen') return
  const request = new AbortController()
  onCleanup(() => request.abort())
  try {
    const result = await getFontMatchConfiguration(request.signal)
    if (!request.signal.aborted) readiness.value = result
  } catch (error) {
    if (!request.signal.aborted) {
      status.value = { success: false, message: error instanceof Error ? error.message : '读取模型状态失败' }
    }
  }
}, { immediate: true })

</script>

<template>
  <ProductFormSection>
    <template #title>字体匹配</template>
    <OnlineModelSelect
      role="font_matching" label="决策模型" input-id="fontMatchProvider"
      :model-id="config.onlineModelId"
      :local-provider="provider === 'valen' ? provider : undefined"
      :local-options="localProviders"
      @select="selectOnlineModel" @local="selectLocal"
    />
    <template v-if="provider === 'valen'">
      <UiField variant="settings" label="模型" control-id="fontMatchValen">
        <UiSelect
          id="fontMatchValen" :model-value="config.modelName ?? ''" :options="localOptions"
          @change="value => update('modelName', value)"
        />
      </UiField>
      <ProductStatusBanner tone="neutral" role="status">
        {{ readiness?.valenRuntimeReady ? 'Valen 推理环境已就绪' : 'Valen 需要已安装的权重和独立推理环境' }}
        <template v-if="!publicAccess.restricted()" #actions>
          <UiButton size="sm" @click="emit('manageModels')">模型管理</UiButton>
        </template>
      </ProductStatusBanner>
    </template>
    <ProductStatusBanner v-if="status" :tone="status.success ? 'success' : 'warning'" role="status">
      {{ status.message }}
    </ProductStatusBanner>
  </ProductFormSection>
</template>
