<script setup lang="ts">
import { computed } from 'vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductFormSection from '@/components/product/ProductFormSection.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiField from '@/components/ui/UiField.vue'
import UiFormGrid from '@/components/ui/UiFormGrid.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import UiTextarea from '@/components/ui/UiTextarea.vue'
import { onlineModelProvider, type OnlineModelChoice } from '@/config/onlineModels'
import { getImageTranslationDefaultPrompt } from '@/constants'
import { useSettingsStore } from '@/stores/settings'
import OnlineModelSelect from './OnlineModelSelect.vue'

const settingsStore = useSettingsStore()
const settings = computed(() => settingsStore.settings.imageTranslation)
const prompt = computed({
  get: () => settings.value.prompt || getImageTranslationDefaultPrompt(settingsStore.settings.targetLanguage),
  set: (value: string) => { settings.value.prompt = value },
})
type RequestOption = 'rpmLimit' | 'businessRetries' | 'transportRetries' | 'timeoutSeconds'
const requestFields: { key: RequestOption; label: string; hint: string; max?: number; step: number }[] = [
  { key: 'rpmLimit', label: 'RPM 限制', hint: '每分钟请求数，0 表示不限', max: 100000, step: 1 },
  { key: 'timeoutSeconds', label: '请求超时（秒）', hint: '0 表示不限', step: 0.1 },
  { key: 'businessRetries', label: '业务重试', hint: '返回空结果时重试', max: 100, step: 1 },
  { key: 'transportRetries', label: '传输重试', hint: '网络超时、429 或 5xx', max: 100, step: 1 },
]

function updateRequestOption(key: RequestOption, value: number | null) {
  if (value !== null) settings.value[key] = value
}

function selectModel(model: OnlineModelChoice) {
  Object.assign(settings.value, {
    provider: onlineModelProvider(model.connection.provider),
    onlineModelId: model.id,
    modelName: model.modelName,
    customBaseUrl: model.connection.baseUrl,
  })
}
</script>

<template>
  <div>
    <ProductFormSection>
      <OnlineModelSelect
        role="image_translation" label="生图翻译模型" input-id="settingsImageTranslationModel"
        :model-id="settings.onlineModelId"
        @select="selectModel"
      />
      <UiFormGrid class="image-translation-settings__request-grid">
        <UiField
          v-for="field in requestFields" :key="field.key" variant="settings"
          :label="field.label" :hint="field.hint" :control-id="'settingsImageTranslation-' + field.key"
        >
          <UiNumberField
            :input-id="'settingsImageTranslation-' + field.key"
            :model-value="settings[field.key]"
            :min="0" :max="field.max" :step="field.step"
            @update:model-value="updateRequestOption(field.key, $event)"
          />
        </UiField>
      </UiFormGrid>
    </ProductFormSection>
    <ProductFormSection>
      <template #title>提示词设置</template>
      <UiField
        variant="settings" label="生图翻译提示词" control-id="settingsImageTranslationPrompt"
        hint="在提示词中指定译文语言和画面要求。留空使用默认提示词。"
      >
        <UiTextarea
          id="settingsImageTranslationPrompt" v-model="prompt"
          variant="panel" rows="5" placeholder="输入生图翻译提示词"
        />
        <ProductActionRow aria-label="生图翻译提示词操作" justify="start">
          <UiButton variant="secondary" type="button" size="sm" @click="settings.prompt = ''">
            重置为默认
          </UiButton>
        </ProductActionRow>
      </UiField>
    </ProductFormSection>
  </div>
</template>

<style scoped>
.image-translation-settings__request-grid {
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
}
</style>
