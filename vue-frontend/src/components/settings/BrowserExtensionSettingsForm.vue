<template>
  <div class="browser-extension-settings">
    <ProductStatusBanner
      v-if="saveError || notice"
      :tone="saveError || hasError ? 'danger' : 'info'"
      role="status"
    >
      {{ saveError || notice }}
    </ProductStatusBanner>
    <ProductActionRow v-if="saveError" justify="start">
      <UiButton variant="secondary" :disabled="saving" @click="save()">重试保存</UiButton>
      <UiButton variant="secondary" :disabled="saving" @click="load">放弃修改并重新读取</UiButton>
    </ProductActionRow>
    <form v-if="document && style" ref="form" @submit.prevent="save()">
      <fieldset :disabled="busy">
        <p class="browser-extension-settings__intro">
          插件文本样式独立保存，翻译服务沿用翻译器配置。
        </p>
        <TextStyleForm
          :model-value="style"
          :id-prefix="idPrefix"
          :font-select-options="fontOptions"
          :auto-text-color-available="autoTextColorAvailable"
          @change="changeStyle"
          @font-change="updateFont"
        />
        <details class="browser-extension-settings__agent">
          <summary>网页识别助手（可选）</summary>
          <ProductFormSection>
            <p class="browser-extension-settings__intro">用于识别网页中的漫画图片，不参与翻译。</p>
            <OnlineModelSelect
              role="browser_dom_agent" label="网页识别模型"
              :input-id="idPrefix + 'Provider'" :model-id="draft.onlineModelId"
              :local-provider="isLocal ? provider : undefined"
              :local-options="localProviders"
              @select="selectOnlineModel" @local="changeProvider"
            />
            <UiField v-if="isLocal" variant="settings" label="本地模型名称" :control-id="idPrefix + 'Model'">
              <UiInput
                :id="idPrefix + 'Model'"
                v-model="draft.modelName"
                :list="idPrefix + 'Models'"
                @update:model-value="markProvider"
              />
              <datalist :id="idPrefix + 'Models'">
                <option v-for="model in models" :key="model.id" :value="model.id">
                  {{ model.name }}
                </option>
              </datalist>
            </UiField>
            <ProductActionRow v-if="isLocal" justify="start">
              <UiButton
                type="button"
                variant="secondary"
                :disabled="diagnosing"
                @click="fetchModels"
              >
                获取模型列表
              </UiButton>
              <UiButton
                type="button"
                variant="secondary"
                :disabled="diagnosing"
                @click="testConnection"
              >
                测试连接
              </UiButton>
            </ProductActionRow>
          </ProductFormSection>
        </details>
      </fieldset>
    </form>
    <UiButton v-else-if="hasError" variant="secondary" @click="load">重新读取</UiButton>
  </div>
</template>

<script setup lang="ts">
import { useId, watch } from 'vue'
import { useOnlineModelsStore } from '@/stores/onlineModelsStore'
import type { PluginSettingsApi } from '@/types/browserExtensionSettings'
import { useBrowserExtensionSettings } from '@/composables/useBrowserExtensionSettings'
import TextStyleForm from './TextStyleForm.vue'
import OnlineModelSelect from './OnlineModelSelect.vue'
import ProductFormSection from '@/components/product/ProductFormSection.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import UiField from '@/components/ui/UiField.vue'
import UiInput from '@/components/ui/UiInput.vue'
import UiButton from '@/components/ui/UiButton.vue'

const props = defineProps<{ api: PluginSettingsApi; autoTextColorAvailable?: boolean }>()
const emit = defineEmits<{ saving: [value: boolean] }>()
const idPrefix = `browserSettings-${useId()}-`
const {
  document,
  style,
  fontOptions,
  form,
  notice,
  hasError,
  busy,
  saving,
  saveError,
  diagnosing,
  draft,
  provider,
  localProviders,
  isLocal,
  selectOnlineModel,
  models,
  changeStyle,
  updateFont,
  changeProvider,
  markProvider,
  load,
  refresh,
  save,
  fetchModels,
  testConnection,
} = useBrowserExtensionSettings(props.api)
const onlineModels = useOnlineModelsStore()
watch(() => onlineModels.lastRemoval, removed => {
  if (removed?.unbound.some(row => row.domain === 'browser_dom_agent')) void refresh()
})
watch([busy, saving], ([loading, submitting]) => emit('saving', loading || submitting), {
  flush: 'sync',
})
defineExpose({ save })
</script>

<style scoped>
.browser-extension-settings fieldset {
  border: 0;
  padding: 0;
  margin: 0;
  min-width: 0;
}

.browser-extension-settings__intro {
  color: var(--color-text-supporting);
  font-size: 13px;
  line-height: 1.6;
  margin: 0 0 14px;
}

.browser-extension-settings__agent {
  margin-top: 25px;
}

.browser-extension-settings__agent > summary {
  cursor: pointer;
  color: var(--color-action-primary);
  font-weight: 600;
  margin-bottom: 15px;
}
</style>
