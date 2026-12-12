<template>
  <section class="continuation-export-panel" aria-label="下载已采用画面">
    <ProductSectionHeader title="下载画面" :heading-level="3" size="sm" />
    <p class="continuation-export-panel__summary">已采用 {{ generatedCount }} 页</p>
    <div class="continuation-export-panel__controls">
      <UiSelect
        class="continuation-export-panel__format"
        :model-value="selectedFormat"
        :options="exportFormatOptions"
        aria-label="画面导出格式"
        :disabled="isExporting || generatedCount <= 0"
        size="sm"
        @update:model-value="handleFormatSelect"
      />
      <UiButton
        variant="primary"
        size="sm"
        :disabled="isExporting || generatedCount <= 0"
        @click="handleExport"
      >
        <UiIcon v-if="!isExporting" name="download" :size="15" />
        {{ isExporting ? '导出中…' : '下载' }}
      </UiButton>
    </div>
  </section>
</template>

<script setup lang="ts">
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import ProductSectionHeader from '@/components/product/ProductSectionHeader.vue'
import { onBeforeUnmount, ref, watch } from 'vue'
import type { ContinuationState } from '@/composables/continuation/useContinuationState'
import * as continuationApi from '@/api/continuation'
import { useTaskCenterStore } from '@/stores/taskCenterStore'
import { triggerBlobDownload } from '@/utils/browserDownload'

const props = defineProps<{
  bookId: string
  generatedCount: number
  state: ContinuationState
}>()

const state = props.state
const taskCenterStore = useTaskCenterStore()
type ExportFormat = 'zip' | 'pdf'

const exportFormatOptions = [
  { value: 'zip', label: '图片 ZIP' },
  { value: 'pdf', label: 'PDF 文档' },
]

const selectedFormat = ref<ExportFormat>('zip')
const isExporting = ref(false)
let exportRequestId = 0
let isMounted = true

function handleFormatSelect(formatId: string | number): void {
  if (formatId !== 'zip' && formatId !== 'pdf') return
  selectedFormat.value = formatId
}

async function handleExport() {
  if (isExporting.value) return
  if (!props.bookId || props.generatedCount <= 0) {
    state.showMessage('没有已生成的图片可导出', 'error')
    return
  }

  const bookId = props.bookId
  const requestId = ++exportRequestId
  const isCurrent = () => isMounted && requestId === exportRequestId && props.bookId === bookId
  isExporting.value = true

  try {
    const format = selectedFormat.value
    const jobId = await continuationApi.createContinuationExportJob(state.currentProject(), format)
    if (!isCurrent()) return
    taskCenterStore.trackJob(jobId)
    state.showMessage('续写导出任务已进入任务中心，关闭浏览器也会继续运行', 'info')
    const job = await taskCenterStore.waitForJob(jobId)
    if (!isCurrent()) return
    const assetId = job.artifacts[0]?.assetId
    if (!assetId) throw new Error('导出任务未生成文件')
    const blob = await continuationApi.downloadContinuationExport(assetId, bookId, format)
    if (!isCurrent()) return
    const filename = `continuation_${Date.now()}.${format}`

    triggerBlobDownload(blob, filename)

    const pending = job.target.pendingDialoguePages
    if (Array.isArray(pending) && pending.length) {
      state.showMessage(`已下载。第 ${pending.join('、')} 页有对白待定位，可在排字编辑中处理。`, 'info')
    } else {
      state.showMessage('导出成功', 'success')
    }
  } catch (error) {
    if (isCurrent()) {
      state.showMessage('导出失败: ' + (error instanceof Error ? error.message : '网络错误'), 'error')
    }
  } finally {
    if (requestId === exportRequestId) isExporting.value = false
  }
}

watch(() => props.bookId, () => {
  exportRequestId += 1
  isExporting.value = false
})

onBeforeUnmount(() => {
  isMounted = false
  exportRequestId += 1
})
</script>

<style scoped>
.continuation-export-panel {
  display: grid;
  gap: 9px;
  min-width: 0;
  padding: 13px;
  border: 1px solid var(--color-border-muted);
  border-radius: 9px;
  background: var(--color-surface-quiet);
}

.continuation-export-panel__summary {
  margin: 0;
  color: var(--color-text-secondary);
  font-size: .82rem;
}

.continuation-export-panel__controls {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: 6px;
}

.continuation-export-panel__format {
  min-width: 0;
}
</style>
