<script setup lang="ts">

import ProductFileDropzone from '@/components/product/ProductFileDropzone.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import UiFileInput from '@/components/ui/UiFileInput.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import UiProgressBar from '@/components/ui/UiProgressBar.vue'
import { ref, watch } from 'vue'
import { showToast } from '@/utils/toast'
import { useWebImportStore } from '@/stores/webImportStore'
import { useRuntimeStore } from '@/stores/runtimeStore'
import {
  createContainerImportJob,
  importImagesSequentially,
  retryFailedImageImports,
  type SequentialImportFailure,
  type SequentialImportOptions,
  type SequentialImportSummary,
} from '@/api/v2/content'
import type { TextStyleSettings } from '@/types/settings'

const props = withDefaults(defineProps<{
  chapterId: string | null
  compact?: boolean
  disabled?: boolean
  textStyle: TextStyleSettings
}>(), {
  disabled: false,
})
const emit = defineEmits<{
  (e: 'contentImportAccepted', jobIds: string[]): void
  (e: 'uploadComplete', count: number): void
}>()
const webImportStore = useWebImportStore()
const runtimeStore = useRuntimeStore()
const folderInputRef = ref<InstanceType<typeof UiFileInput> | null>(null)
const isLoading = ref(false)
const errorMessage = ref('')
const uploadProgress = ref(0)
const currentFileName = ref('')
const showProgress = ref(false)
const failedImports = ref<SequentialImportFailure[]>([])
const failedChapterId = ref<string | null>(null)
const failedTextStyle = ref<TextStyleSettings | null>(null)
const CONTAINER_SUFFIXES = new Set(['.pdf', '.zip', '.cbz', '.mobi', '.azw', '.azw3'])
const IMAGE_SUFFIXES = new Set(['.bmp', '.gif', '.jpeg', '.jpg', '.png', '.tif', '.tiff', '.webp'])

function triggerWebImport() {
  webImportStore.openModal()
}
function triggerFolderSelect() {
  folderInputRef.value?.click()
}
async function handleFolderSelect(files: File[]) {
  if (files.length === 0) return
  try {
    const imageFiles = files.filter(isImageFile)
    if (imageFiles.length === 0) {
      showToast('所选文件夹中没有找到图片文件', 'warning')
      return
    }
    await processFiles(imageFiles)
  } finally {
    folderInputRef.value?.clear()
  }
}
async function handleFileSelect(files: File[]) {
  if (files.length === 0) {
    return
  }

  await processFiles(files)
}

function fileSuffix(file: File): string {
  const index = file.name.lastIndexOf('.')
  return index >= 0 ? file.name.slice(index).toLowerCase() : ''
}

function isImageFile(file: File): boolean {
  return file.type.startsWith('image/') || IMAGE_SUFFIXES.has(fileSuffix(file))
}

function imageImportOptions(chapterId: string): SequentialImportOptions {
  return {
    onProgress: state => {
      if (props.chapterId !== chapterId) return
      currentFileName.value = state.currentPath
      uploadProgress.value = state.completed / state.total * 100
    },
    onRetry: state => {
      if (props.chapterId !== chapterId) return
      currentFileName.value = `${state.currentPath}（连接重试 ${state.attempt}/${state.maxAttempts}）`
    },
  }
}

async function importImageFiles(
  chapterId: string,
  files: File[],
  textStyle: TextStyleSettings,
): Promise<SequentialImportSummary> {
  if (files.length === 0) return { failures: [], results: [] }
  return importImagesSequentially(
    chapterId,
    files,
    textStyle,
    imageImportOptions(chapterId),
  )
}

function applyImageImportSummary(
  chapterId: string,
  summary: SequentialImportSummary,
  textStyle: TextStyleSettings,
): void {
  if (props.chapterId !== chapterId) return
  failedImports.value = summary.failures
  failedChapterId.value = summary.failures.length > 0 ? chapterId : null
  failedTextStyle.value = summary.failures.length > 0 ? textStyle : null
  if (summary.results.length > 0) {
    showToast(`已写入后端 ${summary.results.length} 张图片`, 'success')
    emit('uploadComplete', summary.results.length)
  }
  if (summary.failures.length === 0) {
    errorMessage.value = ''
    return
  }
  const details = summary.failures
    .slice(0, 3)
    .map(failure => `${failure.entry.logicalPath}：${failure.error.message}`)
    .join('；')
  const omitted = summary.failures.length > 3
    ? `；另有 ${summary.failures.length - 3} 张`
    : ''
  errorMessage.value = `${summary.failures.length} 张图片写入失败：${details}${omitted}。可仅重试失败项，已成功图片不会重复写入。`
  showToast(errorMessage.value, 'error')
}

async function processFiles(files: File[]) {
  if (files.length === 0 || props.disabled || isLoading.value) return
  const chapterId = props.chapterId
  if (!chapterId) {
    showToast('后端章节尚未初始化，请稍后重试', 'error')
    return
  }
  isLoading.value = true
  errorMessage.value = ''
  failedImports.value = []
  failedChapterId.value = null
  failedTextStyle.value = null
  showProgress.value = true
  uploadProgress.value = 0
  try {
    const textStyle = { ...props.textStyle }
    const images = files.filter(isImageFile)
    const containers = files.filter(file => CONTAINER_SUFFIXES.has(fileSuffix(file)))
    const unsupported = files.filter(
      file => !isImageFile(file) && !CONTAINER_SUFFIXES.has(fileSuffix(file)),
    )
    for (const file of unsupported) {
      showToast(`不支持的文件类型: ${file.name}`, 'warning')
    }

    const imageSummary = await importImageFiles(chapterId, images, textStyle)
    applyImageImportSummary(chapterId, imageSummary, textStyle)
    for (const [index, file] of containers.entries()) {
      if (props.chapterId === chapterId) {
        currentFileName.value = `上传到后端任务：${file.name}`
      }
      const accepted = await createContainerImportJob(chapterId, file, textStyle)
      emit('contentImportAccepted', accepted.jobIds)
      if (props.chapterId === chapterId) {
        uploadProgress.value = (index + 1) / containers.length * 100
      }
    }

    if (containers.length > 0 && props.chapterId === chapterId) {
      showToast(
        `已创建 ${containers.length} 个后端解析任务，可安全关闭页面`,
        'success',
      )
    }
  } catch (error) {
    if (props.chapterId !== chapterId) return
    const errMsg = error instanceof Error ? error.message : '处理文件失败，请重试'
    errorMessage.value = errMsg
    showToast(errMsg, 'error')
  } finally {
    isLoading.value = false
    showProgress.value = false
    currentFileName.value = ''
  }
}

async function retryFailedImages() {
  const chapterId = props.chapterId
  if (
    !chapterId
    || failedChapterId.value !== chapterId
    || failedImports.value.length === 0
    || !failedTextStyle.value
    || props.disabled
    || isLoading.value
  ) return
  const textStyle = failedTextStyle.value
  isLoading.value = true
  errorMessage.value = ''
  showProgress.value = true
  uploadProgress.value = 0
  try {
    const summary = await retryFailedImageImports(
      chapterId,
      failedImports.value,
      textStyle,
      imageImportOptions(chapterId),
    )
    applyImageImportSummary(chapterId, summary, textStyle)
  } catch (error) {
    if (props.chapterId !== chapterId) return
    const errMsg = error instanceof Error ? error.message : '重试图片失败，请稍后再试'
    errorMessage.value = errMsg
    showToast(errMsg, 'error')
  } finally {
    isLoading.value = false
    showProgress.value = false
    currentFileName.value = ''
  }
}

function clearError() {
  errorMessage.value = ''
  failedImports.value = []
  failedChapterId.value = null
  failedTextStyle.value = null
}

watch(() => props.chapterId, () => {
  clearError()
})
</script>
<template>
  <div class="image-upload" :class="{ 'image-upload--compact': compact }">
    <ProductFileDropzone
      input-id="imageUpload"
      class="image-upload__dropzone"
      label="上传翻译源文件"
      accept="image/*,application/pdf,.zip,.cbz,.mobi,.azw,.azw3"
      multiple
      :disabled="disabled || isLoading"
      title="拖入图片、压缩包、PDF 或电子书，也可以点击选择文件"
      @select="handleFileSelect"
    />
    <ProductActionRow
      class="image-upload__drop-title"
      aria-label="其他导入方式"
      justify="center"
    >
      <span v-if="!compact" class="image-upload__hint">拖入图片、压缩包、PDF 或电子书</span>
      <span class="image-upload__select-link"><UiIcon name="upload" :size="15" />选择文件</span>
      <UiButton
        class="image-upload__inline-action"
        variant="link"
        size="sm"
        :disabled="disabled || isLoading"
        aria-label="选择本地图片文件夹"
        @click.stop="triggerFolderSelect"
      >
        <UiIcon name="folder-open" size="15" />
        <span>选择文件夹</span>
      </UiButton>
      <UiButton
        v-if="runtimeStore.capabilities?.features.webImport !== false"
        class="image-upload__inline-action"
        variant="link"
        size="sm"
        :disabled="disabled || isLoading"
        aria-label="从网页导入漫画图片"
        @click.stop="triggerWebImport"
      >
        <UiIcon name="globe" size="15" />
        <span>从网页导入</span>
      </UiButton>
    </ProductActionRow>
    <UiFileInput
      ref="folderInputRef"
      hidden
      webkitdirectory
      @files-change="handleFolderSelect"
    />
    <UiProgressBar
      v-if="showProgress"
      :label="currentFileName || '处理中...'"
      :value="uploadProgress"
    >
      <span class="image-upload__progress-label">{{ currentFileName || '处理中...' }}</span>
    </UiProgressBar>
    <ProductStatusBanner
      v-if="errorMessage"
      class="image-upload__error-banner"
      tone="danger"
      aria-live="assertive"
    >
      <span class="image-upload__error-text">{{ errorMessage }}</span>
      <template #actions>
        <UiButton
          v-if="failedImports.length"
          variant="secondary"
          size="sm"
          :disabled="disabled || isLoading"
          @click="retryFailedImages"
        >
          仅重试失败项
        </UiButton>
        <UiIconButton
          variant="soft"
          size="sm"
          label="关闭上传错误提示"
          @click="clearError"
        >
          <UiIcon name="x" size="14" />
        </UiIconButton>
      </template>
    </ProductStatusBanner>
  </div>
</template>

<style scoped>
.image-upload {
  /* owner tokens: image-upload */
  --product-file-dropzone-padding: 0;
  --product-file-dropzone-radius: 10px;
  --product-file-dropzone-background: var(--color-surface-card);
  --product-file-dropzone-background-hover: var(--color-surface-interactive-hover);
  --product-file-dropzone-border: var(--color-border-default);
  --product-file-dropzone-border-hover: var(--color-border-accent);
  --product-file-dropzone-color: var(--color-text-secondary);

  display: grid;
  grid-template-columns: minmax(0, 1fr);
  width: 100%;
  row-gap: 8px;
}

.image-upload__dropzone,
.image-upload__drop-title {
  grid-area: 1 / 1;
}

.image-upload__dropzone {
  min-height: 186px;
}

.image-upload__drop-title {
  align-self: center;
  padding: 16px 8px;
  gap: 8px 20px;
  pointer-events: none;
  z-index: var(--z-local);
}

.image-upload__hint {
  flex-basis: 100%;
  color: var(--color-text-default);
  text-align: center;
}

.image-upload__select-link,
.image-upload__inline-action {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: var(--color-text-link-strong);
  font-size: 14px;
  font-weight: 500;
}

.image-upload__inline-action {
  --ui-button-link-text-decoration: none;

  pointer-events: auto;
}

.image-upload--compact .image-upload__dropzone {
  min-height: 40px;
  border-width: 1px;
}

.image-upload--compact .image-upload__drop-title {
  padding-block: 2px;
}

.image-upload__error-banner {
  width: 100%;
  margin-top: 15px;
}

.image-upload__error-text {
  font-weight: 600;
}

@media (--breakpoint-md-down) {
  .image-upload__drop-title {
    column-gap: 12px;
  }

  .image-upload__select-link,
  .image-upload__inline-action {
    gap: 3px;
    font-size: 13px;
  }
}
</style>
