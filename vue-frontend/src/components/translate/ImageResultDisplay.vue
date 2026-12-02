<script setup lang="ts">
import DetectedTextPanel, { type DetectedTextItem } from '@/components/translate/DetectedTextPanel.vue'
import ExportActions from '@/components/translate/result/ExportActions.vue'
import ResultImageCanvas from '@/components/translate/result/ResultImageCanvas.vue'
import ResultToolbar from '@/components/translate/result/ResultToolbar.vue'
import {
  useExportImport,
  type DownloadFormat,
  type TextExportFormat,
} from '@/composables/useExportImport'
import { useImageStore } from '@/stores/imageStore'
import { useSettingsStore } from '@/stores/settings'
import { useTaskCenterStore } from '@/stores/taskCenterStore'
import { computed, ref } from 'vue'

interface Props {
  isEditMode?: boolean
  editModeAvailable?: boolean
}

withDefaults(defineProps<Props>(), {
  isEditMode: false,
  editModeAvailable: true,
})

const emit = defineEmits<{
  (e: 'toggle-edit-mode'): void
  (e: 'retry-failed'): void
}>()

const imageStore = useImageStore()
const settingsStore = useSettingsStore()
const taskCenterStore = useTaskCenterStore()
const exportImport = useExportImport()

const imageSize = ref(100)
const previewUpscaled = ref(false)

const showOriginal = computed({
  get: () => currentImage.value?.showOriginal ?? false,
  set: (val: boolean) => {
    if (currentImage.value) {
      imageStore.updateCurrentImage({ showOriginal: val })
    }
  },
})

const downloadFormat = ref<DownloadFormat>('zip')
const textExportFormat = ref<TextExportFormat>('json')

const isDownloading = computed(() => exportImport.isDownloading.value)
const isImporting = computed(() => exportImport.isImporting.value)
const downloadProgressText = computed(() => exportImport.downloadProgressText.value)
const downloadProgress = computed(() => exportImport.downloadProgress.value)
const hasImages = computed(() => imageStore.hasImages)

const currentImage = computed(() => imageStore.currentImage)
const upscaledPreviewUrl = computed(
  () => previewUpscaled.value && !showOriginal.value ? currentImage.value?.upscaledAssetUrl : undefined,
)
const hasUpscaledPages = computed(() => imageStore.images.some(image => image.upscaledAssetUrl))

const processedImageUrl = computed(
  () => upscaledPreviewUrl.value || currentImage.value?.translatedAssetUrl || currentImage.value?.cleanAssetUrl || '',
)

const processedImageLabel = computed(() =>
  upscaledPreviewUrl.value ? '超分图' : currentImage.value?.translatedAssetUrl ? '翻译图' : '消字图',
)

const hasProcessedImage = computed(() => !!processedImageUrl.value)

const hasDownloadableImage = computed(
  () => !!(processedImageUrl.value || currentImage.value?.sourceAssetUrl)
)

const displayImageUrl = computed(() => {
  if (!currentImage.value) return ''
  if (showOriginal.value) {
    return currentImage.value.sourceAssetUrl
  }
  return processedImageUrl.value || currentImage.value.sourceAssetUrl
})

const failedImageCount = computed(
  () => taskCenterStore.retryableTranslation(imageStore.images)?.pageIds.length ?? 0,
)

const displayImageAlt = computed(() => {
  const fileName = currentImage.value?.fileName || '当前图片'
  return showOriginal.value || !processedImageUrl.value
    ? `原图：${fileName}`
    : `${processedImageLabel.value}：${fileName}`
})

const useTextboxPrompt = computed(() => settingsStore.settings.useTextboxPrompt)

const detectedTexts = computed<DetectedTextItem[]>(() => {
  if (!currentImage.value || currentImage.value.isImageTranslation) return []

  return (currentImage.value.bubbleStates ?? []).map(state => ({
    original: state.originalText,
    translated: useTextboxPrompt.value
      ? state.textboxText || state.translatedText
      : state.translatedText,
  }))
})

function toggleImageView(): void {
  previewUpscaled.value = false
  showOriginal.value = !showOriginal.value
}

function toggleUpscaledPreview(): void {
  previewUpscaled.value = !upscaledPreviewUrl.value
  showOriginal.value = false
}

function toggleEditMode(): void {
  emit('toggle-edit-mode')
}

function updateImageSize(value: string | number | boolean): void {
  const nextSize = parseInt(String(value), 10)
  if (Number.isNaN(nextSize)) return
  imageSize.value = Math.min(200, Math.max(50, nextSize))
}

function updateDownloadFormat(value: string | number): void {
  if (value === 'zip' || value === 'pdf' || value === 'cbz') {
    downloadFormat.value = value
  }
}

function updateTextExportFormat(value: string | number): void {
  if (value === 'json' || value === 'labelplus') {
    textExportFormat.value = value
  }
}

function retryFailed(): void {
  emit('retry-failed')
}

function handleDownloadCurrent(): void {
  exportImport.downloadCurrentImage(upscaledPreviewUrl.value ? 'upscaled' : undefined)
}

function handleDownloadAll(): void {
  exportImport.downloadAllImages(downloadFormat.value)
}

function handleExportText(): void {
  exportImport.exportText(textExportFormat.value)
}

function handleImportText(file: File): void {
  void exportImport.importText(file)
}
</script>

<template>
  <section
    v-if="currentImage"
    class="image-result-display"
    data-testid="translation-result-display"
  >
    <ResultToolbar
      :failed-image-count="failedImageCount"
      :has-processed-image="hasProcessedImage"
      :has-upscaled-image="!!currentImage.upscaledAssetUrl"
      :show-upscaled="!!upscaledPreviewUrl"
      :image-size="imageSize"
      :is-edit-mode="isEditMode"
      :edit-mode-available="editModeAvailable"
      :processed-image-label="processedImageLabel"
      :show-original="showOriginal"
      @retry-failed="retryFailed"
      @toggle-edit-mode="toggleEditMode"
      @toggle-image-view="toggleImageView"
      @toggle-upscaled="toggleUpscaledPreview"
      @update-image-size="updateImageSize"
    />

    <ResultImageCanvas
      :debug-bubbles="currentImage.bubbleStates ?? []"
      :image-alt="displayImageAlt"
      :image-height="currentImage.height"
      :image-size="imageSize"
      :image-url="displayImageUrl"
      :image-width="currentImage.width"
      :show-detection-debug="settingsStore.settings.showDetectionDebug && !currentImage.isImageTranslation"
    />

    <DetectedTextPanel :items="detectedTexts" />

    <ExportActions
      :edit-mode-available="editModeAvailable"
      :is-image-translation="currentImage.isImageTranslation"
      :download-format="downloadFormat"
      :download-progress="downloadProgress"
      :download-progress-text="downloadProgressText"
      :has-downloadable-image="hasDownloadableImage"
      :has-images="hasImages"
      :has-upscaled-pages="hasUpscaledPages"
      :is-downloading="isDownloading"
      :is-importing="isImporting"
      :text-export-format="textExportFormat"
      @download-all="handleDownloadAll"
      @download-upscaled="exportImport.downloadAllImages(downloadFormat, 'upscaled')"
      @download-current="handleDownloadCurrent"
      @download-psd="exportImport.downloadCurrentPsd"
      @export-text="handleExportText"
      @import-text="handleImportText"
      @update:download-format="updateDownloadFormat"
      @update:text-export-format="updateTextExportFormat"
    />
  </section>
</template>

<style scoped>
.image-result-display {
  /* owner tokens: image-result-display */
  --image-result-display-panel-shadow: var(--shadow-soft);

  display: flex;
  flex-direction: column;
  align-items: center;
  background-color: var(--color-surface-card);
  border-radius: 12px;
  box-shadow: 0 4px 12px var(--image-result-display-panel-shadow);
  padding: 25px;
  text-align: center;
  transition:
    transform 0.2s ease,
    box-shadow 0.2s ease;
}

.image-result-display:hover {
  box-shadow: var(--shadow-lg);
}
</style>
