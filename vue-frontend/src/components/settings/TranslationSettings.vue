<template>
  <div class="translation-settings">
    <ProductFormSection>
      <template #title>翻译服务配置</template>
      <OnlineModelSelect
        role="translation" label="翻译模型" input-id="settingsModelProvider"
        :model-id="translationSettings.onlineModelId"
        :local-provider="isLocalProvider ? modelProvider : undefined"
        :local-options="localProviders"
        @select="selectOnlineModel" @local="handleProviderSelect"
      />
      <UiField
        v-show="isLocalProvider"
        variant="settings"
        label="模型名称"
        control-id="settingsLocalModelName"
      >
        <UiModelPicker
          input-id="settingsLocalModelName"
          :model-value="translationSettings.modelName"
          :placeholder="
            modelProvider === 'ollama'
              ? '例如: qwen2.5:7b'
              : '例如: sakura-14b-qwen2.5-v1.0'
          "
          fetch-title="获取本地可用模型列表"
          fetch-variant="primary"
          :fetching="isFetchingLocalModels"
          :fetch-disabled="isFetchingLocalModels"
          :options="localModelListOptions"
          :model-count="localModelList.length"
          @update:model-value="handleModelSelect"
          @fetch="fetchLocalModels"
        />
      </UiField>
      <UiFormGrid>
        <UiField
          v-show="showRpmLimit"
          variant="settings"
          label="RPM限制"
          control-id="settingsRpmTranslation"
          hint="每分钟请求数，0表示无限制"
        >
          <UiNumberField
            input-id="settingsRpmTranslation"
            :model-value="translationSettings.openaiOptions.execution.rpmLimit"
            :min="0"
            :max="100000"
            :step="1"
            @update:model-value="updateTranslationNumber('rpmLimit', $event)"
          />
        </UiField>
        <UiField
          variant="settings"
          label="重试次数"
          control-id="settingsTranslationMaxRetries"
          hint="业务重试：空结果/结构解析失败"
        >
          <UiNumberField
            input-id="settingsTranslationMaxRetries"
            :model-value="translationSettings.openaiOptions.execution.businessRetries"
            :min="0"
            :max="100"
            :step="1"
            @update:model-value="updateTranslationNumber('businessRetries', $event)"
          />
        </UiField>
        <UiField
          variant="settings"
          label="传输重试"
          control-id="settingsTranslationTransportRetries"
          hint="网络超时/429/5xx"
        >
          <UiNumberField
            input-id="settingsTranslationTransportRetries"
            :model-value="translationSettings.openaiOptions.execution.transportRetries"
            :min="0"
            :max="100"
            :step="1"
            @update:model-value="updateTranslationNumber('transportRetries', $event)"
          />
        </UiField>
      </UiFormGrid>
      <UiField
        v-show="showRpmLimit || isLocalProvider"
        variant="settings"
        control="checkbox"
        hint="同时作用于整页批量和逐气泡翻译"
      >
        <UiCheckbox
          :model-value="translationSettings.openaiOptions.execution.useStream"
          label="流式调用"
          @update:model-value="updateTranslationBoolean('useStream', $event)"
        />
      </UiField>
      <UiField v-show="showRpmLimit" variant="settings">
        <OpenAIExtraBodyEditor
          :model-value="translationSettings.openaiOptions.request.extraBody"
          @update:model-value="updateTranslationExtraBody"
        />
      </UiField>
      <UiField
        variant="settings"
        label="翻译模式"
        control-id="settingsTranslationMode"
        :hint="translationModeHint"
      >
        <UiSelect
          id="settingsTranslationMode"
          :model-value="translationSettings.translationMode"
          :options="translationModeOptions"
          @change="handleTranslationModeChange"
        />
      </UiField>
      <ProductStatusBanner
        v-if="modelProvider === 'sakura'"
        tone="warning"
        role="note"
      >
        建议 Sakura 服务使用"逐气泡翻译"模式，可获得更稳定的翻译效果
      </ProductStatusBanner>
      <ProductActionRow v-show="isLocalProvider" aria-label="本地翻译连接测试" justify="start">
        <UiButton variant="secondary" tone="info" @click="testLocalConnection" :disabled="isTesting">
          <span v-if="isTesting">测试中...</span>
          <template v-else>
            <span aria-hidden="true">🔗</span>
            <span>测试连接</span>
          </template>
        </UiButton>
      </ProductActionRow>
    </ProductFormSection>
    <ProductFormSection>
      <template #title>提示词设置</template>
      <UiField variant="settings" label="翻译提示词" control-id="settingsPromptContent">
        <UiTextarea
          id="settingsPromptContent"
          :model-value="currentPrompt"
          variant="panel"
          rows="4"
          placeholder="翻译提示词"
          @update:model-value="settingsStore.setTranslatePrompt"
        />
        <ProductActionRow aria-label="翻译提示词格式" justify="start">
          <UiSelect
            :model-value="translatePromptMode"
            :options="promptModeOptions"
            @change="handlePromptModeSelect"
          />
          <span class="translation-settings__prompt-mode-hint">JSON格式输出更结构化</span>
        </ProductActionRow>
        <SavedPromptsPicker prompt-type="translate" @select="handleTranslatePromptSelect" />
        <ProductActionRow aria-label="翻译提示词操作" justify="start">
          <UiButton
            variant="secondary"
            type="button"
            size="sm"
            @click="resetTranslatePromptToDefault"
          >
            重置为默认
          </UiButton>
        </ProductActionRow>
      </UiField>
      <UiField variant="settings" control="checkbox">
        <UiCheckbox
          :model-value="settings.useTextboxPrompt"
          label="启用文本框提示词"
          @update:model-value="settingsStore.setUseTextboxPrompt"
        />
      </UiField>
      <UiField
        v-show="settings.useTextboxPrompt"
        variant="settings"
        label="文本框提示词"
        control-id="settingsTextboxPromptContent"
      >
        <UiTextarea
          id="settingsTextboxPromptContent"
          :model-value="settings.textboxPrompt"
          variant="panel"
          rows="3"
          placeholder="文本框提示词"
          @update:model-value="settingsStore.setTextboxPrompt"
        />
        <SavedPromptsPicker prompt-type="textbox" @select="handleTextboxPromptSelect" />
      </UiField>
    </ProductFormSection>
    <ProductFormSection>
      <template #title>生图翻译</template>
      <UiField variant="settings" label="目标语言" control-id="settingsTargetLanguage">
        <UiSelect
          id="settingsTargetLanguage"
          :model-value="settings.targetLanguage"
          :options="targetLanguageOptions"
          @change="setTargetLanguage"
        />
      </UiField>
      <OnlineModelSelect
        role="image_translation" label="生图翻译模型" input-id="settingsImageTranslationModel"
        :model-id="settings.imageTranslation.onlineModelId"
        @select="selectImageTranslationModel"
      />
    </ProductFormSection>
  </div>
</template>
<script setup lang="ts">
import OnlineModelSelect from './OnlineModelSelect.vue'
import { onlineModelProvider, onlineSelection, type OnlineModelChoice } from '@/config/onlineModels'
import UiField from '@/components/ui/UiField.vue'
import UiFormGrid from '@/components/ui/UiFormGrid.vue'
import ProductFormSection from '@/components/product/ProductFormSection.vue'
import UiTextarea from '@/components/ui/UiTextarea.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiCheckbox from '@/components/ui/UiCheckbox.vue'
import UiModelPicker from '@/components/ui/UiModelPicker.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import type { UiSelectValue } from '@/components/ui/selectTypes'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import { ref, computed } from 'vue'
import {
  providerSupportsRpmLimit,
  getProviderOptionsForCapability,
  isLocalProviderId,
  normalizeProviderId,
  providerSupportsCapability,
} from '@/config/aiProviders'
import { useSettingsStore } from '@/stores/settings'
import {
  fetchModels as fetchV2Models,
  testAiTranslateConnection,
  testSakuraConnection,
} from '@/api/v2/diagnostics'
import { useToast } from '@/utils/toast'
import {
  DEFAULT_TRANSLATE_PROMPT,
  DEFAULT_TRANSLATE_JSON_PROMPT,
  DEFAULT_SINGLE_BUBBLE_PROMPT,
  DEFAULT_SINGLE_BUBBLE_JSON_PROMPT,
} from '@/constants'
import type { TranslationMode, TranslationProvider } from '@/types/settings'
import OpenAIExtraBodyEditor from '@/components/common/OpenAIExtraBodyEditor.vue'
import SavedPromptsPicker from '@/components/settings/SavedPromptsPicker.vue'
import { useLatestRequestGuard } from '@/composables/useLatestRequestGuard'
const localProviders = getProviderOptionsForCapability('translation').filter(option => isLocalProviderId(option.value))
const promptModeOptions = [
  { label: '普通提示词', value: 'normal' },
  { label: 'JSON提示词', value: 'json' },
]
const translationModeOptions = [
  { label: '整页批量翻译 (推荐)', value: 'batch' },
  { label: '逐气泡翻译 (适合小模型)', value: 'single' },
]
const settingsStore = useSettingsStore()
const toast = useToast()
const settings = computed(() => settingsStore.settings)
const targetLanguages = [
  { value: 'zh', label: '简体中文' },
  { value: 'chinese_cht', label: '繁體中文' },
  { value: 'en', label: 'English' },
  { value: 'japan', label: '日本語' },
  { value: 'korean', label: '한국어' },
  { value: 'french', label: 'Français' },
  { value: 'german', label: 'Deutsch' },
  { value: 'russian', label: 'Русский' },
  { value: 'italian', label: 'Italiano' },
  { value: 'spanish', label: 'Español' },
]
const targetLanguageOptions = computed(() => {
  const value = settings.value.targetLanguage
  return value && !targetLanguages.some(language => language.value === value)
    ? [...targetLanguages, { value, label: value }]
    : targetLanguages
})
const translationSettings = computed(() => settings.value.translation)
const modelProvider = computed(() => normalizeProviderId(translationSettings.value.provider))
const translatePromptMode = computed(() => (
  translationSettings.value.openaiOptions.request.forceJsonOutput ? 'json' : 'normal'
))
const currentPrompt = computed(() => {
  const translation = translationSettings.value
  const useJson = translation.openaiOptions.request.forceJsonOutput
  if (translation.translationMode === 'single') {
    return useJson ? translation.singleJsonPrompt : translation.singleNormalPrompt
  }
  return useJson ? translation.batchJsonPrompt : translation.batchNormalPrompt
})
const isTesting = ref(false)
const isFetchingLocalModels = ref(false)
const localModelList = ref<string[]>([])
const localModelFetchGuard = useLatestRequestGuard()
const localModelListOptions = computed(() => {
  const options = [{ label: '-- 选择模型 --', value: '' }]
  localModelList.value.forEach(model => options.push({ label: model, value: model }))
  return options
})
const isLocalProvider = computed(() => {
  return isLocalProviderId(modelProvider.value)
})
const showRpmLimit = computed(() => {
  return providerSupportsRpmLimit(modelProvider.value)
})
const translationModeHint = computed(() =>
  translationSettings.value.translationMode === 'batch'
    ? '整页批量翻译：一次发送全部气泡，效率高，需要模型支持复杂指令'
    : '逐气泡翻译：每个气泡单独翻译，更稳定，适合小模型或格式敏感场景'
)
function handleProviderSelect(value: UiSelectValue) {
  if (typeof value !== 'string' || !providerSupportsCapability(value, 'translation')) return
  const newProvider = normalizeProviderId(value)
  if (!providerSupportsCapability(newProvider, 'translation')) return
  invalidateModelFetchRequests()
  settingsStore.setTranslationProvider(newProvider as TranslationProvider)
  settingsStore.setTranslatePromptMode(
    settingsStore.settings.translation.openaiOptions.request.forceJsonOutput,
  )
}
function handleModelSelect(value: UiSelectValue) {
  if (typeof value === 'string') settingsStore.updateTranslationService({ modelName: value })
}
function handlePromptModeSelect(value: UiSelectValue) {
  if (value !== 'normal' && value !== 'json') return
  if (value === translatePromptMode.value) return
  settingsStore.setTranslatePromptMode(value === 'json')
}

function selectOnlineModel(model: OnlineModelChoice) {
  handleProviderSelect(onlineModelProvider(model.connection.provider))
  settingsStore.updateTranslationService({ ...settingsStore.getModelOptions('translation', model.id), ...onlineSelection(model) })
}

function setTargetLanguage(value: UiSelectValue) {
  if (typeof value === 'string') settings.value.targetLanguage = value
}

function selectImageTranslationModel(model: OnlineModelChoice) {
  settings.value.imageTranslation = {
    provider: onlineModelProvider(model.connection.provider),
    onlineModelId: model.id,
    modelName: model.modelName,
    customBaseUrl: model.connection.baseUrl,
  }
}

function updateTranslationNumber(
  field: 'rpmLimit' | 'businessRetries' | 'transportRetries',
  value: number | null,
): void {
  if (value === null) return
  settingsStore.updateTranslationService({ [field]: value })
}

function updateTranslationBoolean(field: 'useStream', value: boolean): void {
  settingsStore.updateTranslationService({ [field]: value })
}

function updateTranslationExtraBody(value: Record<string, unknown> | undefined): void {
  settingsStore.updateTranslationService({ extraBody: value })
}

function invalidateModelFetchRequests() {
  localModelFetchGuard.invalidate()
  isFetchingLocalModels.value = false
  localModelList.value = []
}

function handleTranslationModeChange(value: UiSelectValue) {
  if (value !== 'single' && value !== 'batch') return
  const newMode: TranslationMode = value
  const previousMode = translationSettings.value.translationMode
  if (newMode === previousMode) return
  settingsStore.updateTranslationService({ translationMode: newMode })
  settingsStore.setTranslatePromptMode(translatePromptMode.value === 'json')
}
async function fetchLocalModels() {
  const provider = modelProvider.value
  const requestId = localModelFetchGuard.next()
  isFetchingLocalModels.value = true
  try {
    if (provider === 'sakura' || provider === 'ollama') {
      const result = await fetchV2Models(provider, '', '')
      if (!localModelFetchGuard.isCurrent(requestId)) return
      if (result.models.length) {
        localModelList.value = result.models.map(model => model.id)
        toast.success(
          `获取到 ${result.models.length} 个${provider === 'sakura' ? 'Sakura' : 'Ollama'}模型`
        )
      } else {
        toast.error('未获取到可用的本地模型')
      }
    } else {
      toast.error('未选择本地服务商')
    }
  } catch (error: unknown) {
    if (!localModelFetchGuard.isCurrent(requestId)) return
    const errorMessage = error instanceof Error ? error.message : '获取本地模型失败'
    toast.error(errorMessage)
  } finally {
    if (localModelFetchGuard.isCurrent(requestId)) {
      isFetchingLocalModels.value = false
    }
  }
}
async function testLocalConnection() {
  const provider = modelProvider.value
  const modelName = translationSettings.value.modelName?.trim()
  if (provider === 'ollama' && !modelName) {
    toast.warning('请填写模型名称')
    return
  }
  isTesting.value = true
  try {
    let result
    if (provider === 'sakura') {
      result = await testSakuraConnection()
    } else if (provider === 'ollama') {
      result = await testAiTranslateConnection({
        provider,
        apiKey: '',
        modelName,
        baseUrl: '',
      })
    } else {
      toast.error('未选择本地服务商')
      return
    }
    if (result.success) {
      toast.success(`${provider === 'ollama' ? 'Ollama' : 'Sakura'} 连接成功`)
    } else {
      toast.error(result.message || '连接失败')
    }
  } catch (error: unknown) {
    const errorMessage = error instanceof Error ? error.message : '连接测试失败'
    toast.error(errorMessage)
  } finally {
    isTesting.value = false
  }
}
function handleTranslatePromptSelect(content: string, name: string) {
  settingsStore.setTranslatePrompt(content)
  toast.success(`已应用提示词: ${name}`)
}
function handleTextboxPromptSelect(content: string, name: string) {
  settingsStore.setTextboxPrompt(content)
  toast.success(`已应用提示词: ${name}`)
}
function resetTranslatePromptToDefault() {
  const forceJsonOutput = translatePromptMode.value === 'json'
  let prompt: string
  if (translationSettings.value.translationMode === 'single') {
    prompt = forceJsonOutput
      ? DEFAULT_SINGLE_BUBBLE_JSON_PROMPT
      : DEFAULT_SINGLE_BUBBLE_PROMPT
  } else {
    prompt = forceJsonOutput
      ? DEFAULT_TRANSLATE_JSON_PROMPT
      : DEFAULT_TRANSLATE_PROMPT
  }
  settingsStore.setTranslatePrompt(prompt)
  toast.success('已重置为默认提示词')
}
</script>

<style scoped>
.translation-settings__prompt-mode-hint {
  color: var(--color-text-supporting);
  font-size: 12px;
}
</style>
