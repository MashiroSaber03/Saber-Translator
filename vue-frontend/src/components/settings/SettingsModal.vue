<template>
  <BaseModal
    :model-value="isOpen"
    title="设置"
    size="large"
    custom-class="settings-modal-wrapper"
    placement="top"
    mobile-presentation="fullscreen"
    width="90%"
    :min-height="activeTab === 'online-models' ? undefined : '510px'"
    max-width="900px"
    header-variant="brand"
    body-padding="none"
    body-display="flex"
    body-direction="column"
    :show-header="true"
    :show-close-button="!isSaving"
    :close-on-overlay="!isSaving"
    :close-on-esc="!isSaving"
    @close="handleClose"
  >
    <template #title>
      <span class="settings-modal__title">
        <span aria-hidden="true">⚙️</span>
        <span>设置</span>
      </span>
    </template>

    <ProductStatusBanner
      v-if="!settingsStore.isBackendReady"
      class="settings-modal__restricted"
      tone="danger"
      role="alert"
      title="设置加载失败"
    >
      {{ backendUnavailableMessage }}
    </ProductStatusBanner>

    <fieldset
      class="settings-modal__fieldset"
      :disabled="!settingsStore.isBackendReady"
    >
      <ProductSegmentedTabs
        :tabs="tabs"
        :active-tab="activeTab"
        aria-label="设置分类"
        appearance="underline"
        layout="scroll"
        class="settings-modal__tabs"
        @update:active-tab="setActiveTab"
      />

      <div v-if="contentReady" class="settings-modal__tab-content">
        <div
          v-if="hasVisitedTab('ocr')"
          v-show="activeTab === 'ocr'"
          class="settings-modal__tab-pane"
        >
          <OcrSettings />
        </div>

        <div
          v-if="hasVisitedTab('translate')"
          v-show="activeTab === 'translate'"
          class="settings-modal__tab-pane"
        >
          <TranslationSettings />
        </div>

        <div
          v-if="hasVisitedTab('detection')"
          v-show="activeTab === 'detection'"
          class="settings-modal__tab-pane"
        >
          <DetectionSettings />
        </div>

        <div
          v-if="hasVisitedTab('hq')"
          v-show="activeTab === 'hq'"
          class="settings-modal__tab-pane"
        >
          <HqTranslationSettings />
        </div>

        <div
          v-if="hasVisitedTab('proofreading')"
          v-show="activeTab === 'proofreading'"
          class="settings-modal__tab-pane"
        >
          <ProofreadingSettings />
        </div>

        <div
          v-if="hasVisitedTab('prompt-library')"
          v-show="activeTab === 'prompt-library'"
          class="settings-modal__tab-pane"
        >
          <PromptLibrary />
        </div>

        <div
          v-if="hasVisitedTab('plugins')"
          v-show="activeTab === 'plugins'"
          class="settings-modal__tab-pane"
        >
          <PluginManager />
        </div>

        <div
          v-if="hasVisitedTab('browser-extension')"
          v-show="activeTab === 'browser-extension'"
          class="settings-modal__tab-pane"
        >
          <BrowserExtensionSettings ref="browserExtensionSettings" @saving="pluginSaving = $event" />
        </div>

        <div
          v-if="hasVisitedTab('text-defaults')"
          v-show="activeTab === 'text-defaults'"
          class="settings-modal__tab-pane"
        >
          <TextStyleDefaultsSettings :active="isOpen && activeTab === 'text-defaults'" @open-font-matching-settings="setActiveTab('font-matching')" />
        </div>

        <div
          v-if="hasVisitedTab('font-matching')"
          v-show="activeTab === 'font-matching'"
          class="settings-modal__tab-pane"
        >
          <FontMatchingSettings :active="isOpen && activeTab === 'font-matching'" @manage-models="setActiveTab('more')" />
        </div>

        <div
          v-if="hasVisitedTab('online-models')"
          v-show="activeTab === 'online-models'"
          class="settings-modal__tab-pane"
        >
          <OnlineModelsSettings />
        </div>

        <div
          v-if="hasVisitedTab('more')"
          v-show="activeTab === 'more'"
          class="settings-modal__tab-pane"
        >
          <MoreSettings :active="isOpen && activeTab === 'more'" />
        </div>
      </div>
      <p v-else class="settings-modal__loading">正在读取后端设置…</p>
    </fieldset>

    <template #footer>
      <div class="settings-modal__footer">
        <ProductStatusBanner v-if="closeSaveFailed" tone="danger" role="alert">
          保存失败，部分修改尚未保存。可以继续编辑并重试；仍然关闭可能丢失未保存的修改。
        </ProductStatusBanner>
        <ProductActionRow aria-label="设置状态" variant="dialog">
          <span v-if="activeTab !== 'online-models' || isSaving || closeSaveFailed" class="settings-modal__save-status">
            {{ isSaving ? '正在保存…' : closeSaveFailed ? '上次关闭时保存失败' : '修改后自动保存' }}
          </span>
          <UiButton v-if="closeSaveFailed" variant="secondary" :disabled="isSaving" @click="closeModal(true)">仍然关闭</UiButton>
          <UiButton variant="primary" :disabled="isSaving" @click="handleClose">完成</UiButton>
        </ProductActionRow>
      </div>
    </template>
  </BaseModal>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useSettingsStore } from '@/stores/settings'
import { useRuntimeStore } from '@/stores/runtimeStore'
import BaseModal from '@/components/common/BaseModal.vue'
import UiButton from '@/components/ui/UiButton.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductSegmentedTabs from '@/components/product/ProductSegmentedTabs.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import OcrSettings from './OcrSettings.vue'
import TranslationSettings from './TranslationSettings.vue'
import DetectionSettings from './DetectionSettings.vue'
import HqTranslationSettings from './HqTranslationSettings.vue'
import ProofreadingSettings from './ProofreadingSettings.vue'
import PromptLibrary from './PromptLibrary.vue'
import PluginManager from './PluginManager.vue'
import MoreSettings from './MoreSettings.vue'
import TextStyleDefaultsSettings from './TextStyleDefaultsSettings.vue'
import FontMatchingSettings from './FontMatchingSettings.vue'
import BrowserExtensionSettings from './BrowserExtensionSettings.vue'
import OnlineModelsSettings from './OnlineModelsSettings.vue'
import { showToast } from '@/utils/toast'
import { useSettingsAutoSave } from '@/composables/useSettingsAutoSave'

const props = defineProps<{
  modelValue: boolean
  initialTab?: string
  beforeOpen?: () => Promise<void>
  beforeClose?: () => Promise<boolean>
}>()

const emit = defineEmits<{
  (e: 'update:modelValue', value: boolean): void
}>()

const settingsStore = useSettingsStore()
const runtimeStore = useRuntimeStore()

const isOpen = ref(props.modelValue)
type SettingsTabId =
  | 'ocr'
  | 'translate'
  | 'detection'
  | 'hq'
  | 'proofreading'
  | 'prompt-library'
  | 'plugins'
  | 'browser-extension'
  | 'text-defaults'
  | 'font-matching'
  | 'online-models'
  | 'more'

const activeTab = ref<SettingsTabId>('ocr')
const visitedTabs = ref<Set<SettingsTabId>>(new Set(['ocr']))
const contentReady = ref(false)
const { isSaving: globalSaving, hasUnsavedChanges, persistChanges } = useSettingsAutoSave({
  source: () => [settingsStore.settings, settingsStore.textStyleDefaults,
    settingsStore.exportPreferences, settingsStore.providerConfigs, settingsStore.fontMatchingProvider],
  ready: () => isOpen.value && contentReady.value,
  save: async () => {
    if (!(await settingsStore.saveToBackend())) {
      throw new Error(settingsStore.backendError || '设置自动保存失败')
    }
  },
  onError: error => showToast(error instanceof Error ? error.message : '设置自动保存失败', 'error'),
})
const closeSaveFailed = ref(false)
const pluginSaving = ref(false)
const isSaving = computed(() => globalSaving.value || pluginSaving.value)
const browserExtensionSettings = ref<InstanceType<typeof BrowserExtensionSettings>>()
const backendUnavailableMessage = computed(
  () =>
    settingsStore.backendError || '正在读取后端设置；完成前不展示或写入配置，也不调用 Provider。'
)
let openRequestId = 0

const allTabs = [
  { id: 'ocr', label: 'OCR识别' },
  { id: 'translate', label: '翻译服务' },
  { id: 'detection', label: '检测设置' },
  { id: 'hq', label: '高质量翻译' },
  { id: 'proofreading', label: 'AI校对' },
  { id: 'prompt-library', label: '提示词管理' },
  { id: 'plugins', label: '插件管理' },
  { id: 'browser-extension', label: '浏览器插件' },
  { id: 'text-defaults', label: '文本默认值' },
  { id: 'font-matching', label: '字体匹配' },
  { id: 'online-models', label: '在线模型' },
  { id: 'more', label: '更多' },
] satisfies Array<{ id: SettingsTabId; label: string }>

const tabs = computed(() =>
  allTabs.filter(
    tab =>
      (tab.id !== 'plugins' || runtimeStore.capabilities?.features.plugins !== false) &&
      (tab.id !== 'browser-extension' || runtimeStore.capabilities?.profile === 'local')
  )
)

function isSettingsTabId(value: string): value is SettingsTabId {
  return tabs.value.some(tab => tab.id === value)
}

function setActiveTab(tabId: string): void {
  if (isSettingsTabId(tabId)) {
    activeTab.value = tabId
    visitedTabs.value = new Set([...visitedTabs.value, tabId])
  }
}

function hasVisitedTab(tabId: SettingsTabId): boolean {
  return visitedTabs.value.has(tabId)
}

watch(
  () => props.modelValue,
  newVal => {
    if (newVal) {
      isOpen.value = true
      if (props.initialTab && isSettingsTabId(props.initialTab)) {
        setActiveTab(props.initialTab)
      }
      void handleOpen()
    } else {
      void persistChanges().finally(() => closeModal(false))
    }
  },
  { immediate: true }
)

async function handleOpen() {
  closeSaveFailed.value = false
  const requestId = ++openRequestId
  contentReady.value = false
  const openingTab =
    props.initialTab && isSettingsTabId(props.initialTab) ? props.initialTab : activeTab.value
  activeTab.value = openingTab
  visitedTabs.value = new Set([openingTab])
  if (props.beforeOpen) {
    await props.beforeOpen()
    if (requestId !== openRequestId || !isOpen.value) return
  }
  // A failed save left the current draft in the store; reopening must not mark it saved.
  if (!hasUnsavedChanges.value) await settingsStore.loadFromBackend()
  if (requestId !== openRequestId || !isOpen.value) return
  contentReady.value = true
  if (props.initialTab && isSettingsTabId(props.initialTab)) {
    setActiveTab(props.initialTab)
  }
}

function closeModal(notifyParent: boolean) {
  closeSaveFailed.value = false
  openRequestId += 1
  contentReady.value = false
  visitedTabs.value = new Set(['ocr'])
  isOpen.value = false
  if (notifyParent) emit('update:modelValue', false)
}

async function handleClose(): Promise<void> {
  const pluginSaved = !browserExtensionSettings.value || await browserExtensionSettings.value.save()
  const settingsSaved = await persistChanges()
  if (!pluginSaved || !settingsSaved) {
    closeSaveFailed.value = true
    return
  }
  if (props.beforeClose) {
    globalSaving.value = true
    try {
      if (!(await props.beforeClose())) {
        closeSaveFailed.value = true
        return
      }
    } catch (error) {
      closeSaveFailed.value = true
      showToast(error instanceof Error ? error.message : '章节设置保存失败', 'error')
      return
    } finally {
      globalSaving.value = false
    }
  }
  closeModal(true)
}

onBeforeUnmount(() => {
  openRequestId += 1
  contentReady.value = false
})
</script>

<style scoped>
.settings-modal__title {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.settings-modal__tabs {
  --product-segmented-tabs-tab-padding: 12px 7px;
  --product-segmented-tabs-tab-font-size: 14px;

  flex: 0 0 auto;
  margin: 14px 15px 0;
}

.settings-modal__restricted {
  margin: 14px 15px 0;
}

.settings-modal__save-status {
  margin-right: auto;
  color: var(--color-text-muted);
  font-size: 14px;
}

.settings-modal__footer {
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.settings-modal__loading {
  flex: 1;
  margin: 0;
  padding: 48px 24px;
  color: var(--color-text-muted);
  text-align: center;
}

.settings-modal__fieldset {
  display: contents;
  min-width: 0;
  margin: 0;
  padding: 0;
  border: 0;
}

.settings-modal__tab-content {
  --ui-number-field-width: 100%;
  --ui-number-field-input-width: 100%;
  --ui-number-field-text-align: left;

  flex: 1;
  overflow-y: auto;
  padding: 25px;
}

.settings-modal__tab-pane {
  display: block;
}

@media (--breakpoint-md-down) {
  .settings-modal__tabs {
    margin-inline: 10px;
  }

  .settings-modal__tab-content {
    padding: 15px;
  }
}
</style>
