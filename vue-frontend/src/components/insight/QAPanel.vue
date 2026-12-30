<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { marked } from 'marked'
import * as insightApi from '@/api/insight'
import {
  NONTERMINAL_JOB_STATUSES,
  type V2Job,
} from '@/api/v2/jobs'
import { useInsightStore } from '@/stores/insightStore'
import type { QAMessage, QAMode } from '@/types/insight'
import { useTaskCenterStore } from '@/stores/taskCenterStore'
import { sanitizeHtml } from '@/utils/sanitizeHtml'
import { showToast } from '@/utils/toast'
import { confirmProductAction } from '@/composables/useProductConfirm'
import { stepKindLabel } from '@/utils/taskDisplay'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import UiButton from '@/components/ui/UiButton.vue'
import QAComposer from './qa/QAComposer.vue'
import QAMessageList from './qa/QAMessageList.vue'
import QAOptionsBar from './qa/QAOptionsBar.vue'
import QASaveNoteModal from './qa/QASaveNoteModal.vue'
import { useQANoteModal } from './useQANoteModal'

const insightStore = useInsightStore()
const taskCenterStore = useTaskCenterStore()
const questionInput = ref('')
const qaMode = ref<QAMode>('precise')
const useParentChild = ref(true)
const useReasoning = ref(true)
const useReranker = ref(true)
const topK = ref(5)
const threshold = ref(0)
const isRebuildingEmbeddings = ref(false)
const rebuildTaskId = ref<string | null>(null)
const rebuildBookId = ref<string | null>(null)
const rebuildProgressLabel = ref('')
const qaStatus = ref<insightApi.QAStatusResponse | null>(null)
const isQaStatusLoading = ref(false)
const messageScrollRequestId = ref(0)
let chatRequestSequence = 0
let qaStatusRequestSequence = 0
let isQAPanelMounted = true
let handledTerminalRebuildTaskId = ''
let chatAbortController: AbortController | null = null
let streamRenderFrame: number | null = null
let pendingStreamRender: {
  requestId: number
  bookId: string
  messageId: string
  content: string
} | null = null

const qaHistory = computed(() => insightStore.qaHistory)
const isStreaming = computed(() => insightStore.isStreaming)
const pagesOnly = computed(
  () => qaMode.value === 'precise' && qaStatus.value?.repairAction === 'vector_rebuild'
)
const qaComposerDisabled = computed(
  () => isStreaming.value || isQaStatusLoading.value || (!qaStatus.value?.available && !pagesOnly.value)
)
const qaStatusTitle = computed(() => {
  if (isQaStatusLoading.value) return '正在检查问答依赖'
  if (pagesOnly.value) return '可指定页码提问'
  return qaMode.value === 'global' ? '全局问答暂不可用' : '精确问答暂不可用'
})
const qaStatusMessage = computed(() => {
  if (isQaStatusLoading.value) return '正在从后端读取当前书籍的问答可用性。'
  const reason = qaStatus.value?.reason
  const messages: Record<string, string> = {
    analysis_missing: '当前书籍还没有可用的分析结果，请先在左侧启动漫画分析。',
    vector_missing: '尚未建立向量索引。可用语言模型问“第 2 页发生了什么？”，或切换到全局问答。',
    vector_stale: '原有索引已过期。可用语言模型问“第 2 页发生了什么？”，或切换到全局问答。',
    status_unavailable: '暂时无法确认问答依赖状态，请稍后重试。',
  }
  return messages[String(reason ?? '')] ?? '当前问答依赖尚未准备完成。'
})
const qaStatusActionLabel = computed(() => {
  if (qaStatus.value?.repairAction === 'vector_rebuild') {
    return rebuildTaskId.value ? rebuildProgressLabel.value || '查看向量重建任务' : '重建向量'
  }
  return qaStatus.value?.reason === 'status_unavailable' ? '重新检查' : ''
})
const globalModeExamples = ['故事的主题是什么？', '主角的性格有什么变化？', '结局是怎样的？']

const {
  closeNoteModal,
  isSavingNote,
  noteComment,
  noteTitle,
  openNoteModal,
  pendingQAData,
  saveNote,
  showNoteModal,
} = useQANoteModal(insightStore)

async function sendQuestion(): Promise<void> {
  const question = questionInput.value.trim()
  const bookId = insightStore.currentBookId
  if (!question || !bookId || qaComposerDisabled.value) return
  if (pagesOnly.value && !/第\s*[0-9]+\s*页/.test(question)) {
    showToast('请在问题中注明页码，例如“第 2 页”。跨页检索需要先重建向量。', 'warning')
    return
  }

  const requestId = ++chatRequestSequence
  const abortController = new AbortController()
  chatAbortController?.abort()
  chatAbortController = abortController

  questionInput.value = ''
  insightStore.clearQAHistory()
  insightStore.addQAMessage({
    id: Date.now().toString(),
    role: 'user',
    content: question,
  })

  await nextTick()
  scrollToBottom()

  const loadingText = qaMode.value === 'global' ? '正在分析全文...' : '思考中...'
  const loadingMessageId = (Date.now() + 1).toString()
  insightStore.addQAMessage({
    id: loadingMessageId,
    role: 'assistant',
    content: loadingText,
    isLoading: true,
  })

  insightStore.setStreaming(true)
  await nextTick()
  scrollToBottom()

  try {
    const streamOptions = {
      signal: abortController.signal,
      onChunk: (content: string) =>
        queueStreamRender({
          requestId,
          bookId,
          messageId: loadingMessageId,
          content,
        }),
    }
    const chatOptions: insightApi.SendChatOptions =
      qaMode.value === 'global'
        ? { ...streamOptions, mode: 'global' }
        : {
            ...streamOptions,
            mode: 'precise',
            threshold: threshold.value,
            topK: topK.value,
            useParentChild: useParentChild.value,
            useReasoning: useReasoning.value,
            useReranker: useReranker.value,
          }
    const response = await insightApi.sendChat(bookId, question, chatOptions)

    if (!isCurrentChatRequest(requestId, bookId)) return

    clearPendingStreamRender()
    insightStore.removeLoadingMessages()

    insightStore.addQAMessage({
      id: (Date.now() + 2).toString(),
      role: 'assistant',
      content: response.answer,
      mode: response.mode,
      citations: response.citations,
    })
  } catch (error) {
    if (!isCurrentChatRequest(requestId, bookId)) return
    clearPendingStreamRender()
    insightStore.removeLoadingMessages()
    insightStore.addQAMessage({
      id: (Date.now() + 2).toString(),
      role: 'assistant',
      content: `抱歉，处理问题时出错: ${error instanceof Error ? error.message : '未知错误'}`,
    })
  } finally {
    if (chatAbortController === abortController) chatAbortController = null
    if (isCurrentChatRequest(requestId, bookId)) {
      insightStore.setStreaming(false)
      await nextTick()
      scrollToBottom()
    } else if (requestId === chatRequestSequence) {
      insightStore.removeLoadingMessages()
      insightStore.setStreaming(false)
    }
  }
}

function queueStreamRender(update: NonNullable<typeof pendingStreamRender>): void {
  pendingStreamRender = update
  if (streamRenderFrame !== null) return
  // Coalesce token-sized SSE chunks so Markdown rendering and scrolling update
  // at most once per frame instead of once per provider token.
  streamRenderFrame = requestAnimationFrame(() => {
    streamRenderFrame = null
    const pending = pendingStreamRender
    pendingStreamRender = null
    if (!pending || !isCurrentChatRequest(pending.requestId, pending.bookId)) return
    insightStore.updateQAMessage(pending.messageId, { content: pending.content })
    scrollToBottom()
  })
}

function clearPendingStreamRender(): void {
  if (streamRenderFrame !== null) cancelAnimationFrame(streamRenderFrame)
  streamRenderFrame = null
  pendingStreamRender = null
}

function isCurrentChatRequest(requestId: number, bookId: string): boolean {
  return (
    isQAPanelMounted && requestId === chatRequestSequence && insightStore.currentBookId === bookId
  )
}

function scrollToBottom(): void {
  messageScrollRequestId.value += 1
}

async function rebuildEmbeddings(): Promise<void> {
  const bookId = insightStore.currentBookId
  if (!bookId || isRebuildingEmbeddings.value) return

  isRebuildingEmbeddings.value = true
  rebuildBookId.value = bookId
  rebuildProgressLabel.value = '等待确认...'
  const confirmed = await confirmProductAction({
    title: '重建向量索引',
    message: '确定要生成新的向量索引吗？当前索引会保留到新版本构建并发布完成。',
    confirmText: '重建',
    cancelText: '取消',
    tone: 'primary',
  })
  if (!confirmed) {
    if (isQAPanelMounted && bookId === insightStore.currentBookId) resetRebuildState()
    return
  }
  if (!isQAPanelMounted || bookId !== insightStore.currentBookId || rebuildTaskId.value) return

  rebuildProgressLabel.value = '准备启动...'

  try {
    const taskId = await insightApi.rebuildEmbeddings(bookId)
    if (!isQAPanelMounted || insightStore.currentBookId !== bookId) return
    rebuildTaskId.value = taskId
    rebuildBookId.value = bookId
    rebuildProgressLabel.value = '任务已启动'
  } catch (error) {
    if (!isQAPanelMounted || insightStore.currentBookId !== bookId) return
    const message = error instanceof Error ? error.message : '重建向量索引失败'
    showToast(message, 'error')
    resetRebuildState()
  }
}

function resetRebuildState(): void {
  isRebuildingEmbeddings.value = false
  rebuildTaskId.value = null
  rebuildBookId.value = null
  rebuildProgressLabel.value = ''
}

async function refreshQAStatus(): Promise<void> {
  const bookId = insightStore.currentBookId
  const mode = qaMode.value
  const requestId = ++qaStatusRequestSequence
  if (!bookId) {
    qaStatus.value = null
    isQaStatusLoading.value = false
    return
  }
  qaStatus.value = null
  isQaStatusLoading.value = true
  try {
    const status = await insightApi.getQAStatus(bookId, mode)
    if (
      !isQAPanelMounted ||
      requestId !== qaStatusRequestSequence ||
      insightStore.currentBookId !== bookId ||
      qaMode.value !== mode
    )
      return
    qaStatus.value = status
  } catch {
    if (
      !isQAPanelMounted ||
      requestId !== qaStatusRequestSequence ||
      insightStore.currentBookId !== bookId ||
      qaMode.value !== mode
    )
      return
    qaStatus.value = {
      available: false,
      reason: 'status_unavailable',
    }
  } finally {
    if (
      isQAPanelMounted &&
      requestId === qaStatusRequestSequence &&
      insightStore.currentBookId === bookId &&
      qaMode.value === mode
    ) {
      isQaStatusLoading.value = false
    }
  }
}

function handleQAStatusAction(): void {
  if (qaStatus.value?.reason === 'status_unavailable') {
    void refreshQAStatus()
  } else if (rebuildTaskId.value) {
    taskCenterStore.open({ jobId: rebuildTaskId.value })
  } else {
    void rebuildEmbeddings()
  }
}

function dependencyTaskProgressLabel(job: V2Job, runningLabel: string): string {
  if (job.status === 'queued') return '等待执行'
  if (job.status === 'paused') return '已暂停'
  if (job.status === 'interrupted') return '已中断，请在任务中心继续或取消'
  const phase = job.progress.currentStep?.kind
    ? stepKindLabel(job.progress.currentStep.kind)
    : runningLabel
  const current = job.progress.completedItems
  const total = job.progress.totalItems
  return total > 0 ? `${phase} (${current}/${total})` : phase
}

function isActiveDependencyJob(job: V2Job): boolean {
  return NONTERMINAL_JOB_STATUSES.has(job.status)
}

function projectRebuildJob(): void {
  const bookId = insightStore.currentBookId
  if (!bookId) {
    resetRebuildState()
    return
  }
  if (rebuildBookId.value && rebuildBookId.value !== bookId) {
    resetRebuildState()
  }
  if (!rebuildTaskId.value) {
    const active = [...taskCenterStore.queue, ...taskCenterStore.history].find(
      job => job.bookId === bookId && job.kind === 'vector_rebuild' && isActiveDependencyJob(job)
    )
    if (active) {
      rebuildTaskId.value = active.jobId
      rebuildBookId.value = bookId
      isRebuildingEmbeddings.value = true
    }
  }
  const taskId = rebuildTaskId.value
  if (!taskId) return
  const job = [...taskCenterStore.queue, ...taskCenterStore.history].find(
    item => item.jobId === taskId
  )
  if (!job) return
  if (isActiveDependencyJob(job)) {
    rebuildProgressLabel.value = dependencyTaskProgressLabel(job, '重建中')
    return
  }
  if (handledTerminalRebuildTaskId === taskId) return
  handledTerminalRebuildTaskId = taskId
  const succeeded = job.status === 'completed'
  resetRebuildState()
  showToast(
    succeeded ? '向量索引重建完成' : '向量索引重建未完成，请在任务中心查看详情',
    succeeded ? 'success' : 'error',
    succeeded ? 6000 : undefined
  )
  if (succeeded) void refreshQAStatus()
}

function renderMarkdown(content: string): string {
  if (!content) return ''
  return sanitizeHtml(marked.parse(content) as string)
}

function selectPage(pageNum: number): void {
  insightStore.selectPage(pageNum)
}

function askExampleQuestion(question: string): void {
  questionInput.value = question
  void sendQuestion()
}

function handleSaveNote(message: QAMessage): void {
  openNoteModal(message)
}

function resetChatSession(): void {
  chatRequestSequence += 1
  chatAbortController?.abort()
  chatAbortController = null
  clearPendingStreamRender()
  questionInput.value = ''
  insightStore.clearQAHistory()
  insightStore.setStreaming(false)
  closeNoteModal()
}

onMounted(() => {
  scrollToBottom()
})

onUnmounted(() => {
  isQAPanelMounted = false
  chatRequestSequence += 1
  qaStatusRequestSequence += 1
  chatAbortController?.abort()
  chatAbortController = null
  clearPendingStreamRender()
  insightStore.removeLoadingMessages()
  insightStore.setStreaming(false)
})

watch(
  () => insightStore.currentBookId,
  () => {
    qaStatus.value = null
    resetRebuildState()
    resetChatSession()
  },
  { immediate: true }
)

watch(qaMode, () => {
  resetChatSession()
})

watch(
  [
    () => taskCenterStore.queue,
    () => taskCenterStore.history,
    () => insightStore.currentBookId,
    () => qaStatus.value?.repairAction,
  ],
  projectRebuildJob,
  { immediate: true }
)

watch(
  [() => insightStore.currentBookId, () => qaMode.value, () => insightStore.dataRefreshKey],
  refreshQAStatus,
  { immediate: true }
)
</script>

<template>
  <div class="qa-panel">
    <QAMessageList
      :messages="qaHistory"
      :render-markdown="renderMarkdown"
      :scroll-request-id="messageScrollRequestId"
      @save-note="handleSaveNote"
      @select-page="selectPage"
    />

    <div class="qa-panel__input-shell">
      <QAOptionsBar
        v-model:qa-mode="qaMode"
        v-model:use-parent-child="useParentChild"
        v-model:use-reasoning="useReasoning"
        v-model:use-reranker="useReranker"
        v-model:top-k="topK"
        v-model:threshold="threshold"
        :global-mode-examples="globalModeExamples"
        :is-rebuilding-embeddings="isRebuildingEmbeddings"
        :progress-label="rebuildProgressLabel"
        @ask-example="askExampleQuestion"
        @rebuild="rebuildEmbeddings"
      />

      <ProductStatusBanner
        v-if="isQaStatusLoading || qaStatus?.available !== true"
        class="qa-panel__status"
        :title="qaStatusTitle"
        :tone="isQaStatusLoading ? 'neutral' : 'warning'"
        role="status"
        aria-live="polite"
      >
        {{ qaStatusMessage }}
        <template v-if="qaStatusActionLabel" #actions>
          <UiButton
            variant="secondary"
            size="sm"
            :disabled="
              isQaStatusLoading ||
                (isRebuildingEmbeddings && !rebuildTaskId)
            "
            @click="handleQAStatusAction"
          >
            {{ qaStatusActionLabel }}
          </UiButton>
        </template>
      </ProductStatusBanner>

      <QAComposer
        v-model:question="questionInput"
        :disabled="qaComposerDisabled"
        @submit="sendQuestion"
      />
    </div>

    <QASaveNoteModal
      :visible="showNoteModal"
      :pending-q-a-data="pendingQAData"
      :render-markdown="renderMarkdown"
      :is-saving="isSavingNote"
      v-model:note-title="noteTitle"
      v-model:note-comment="noteComment"
      @close="closeNoteModal"
      @save="saveNote"
    />
  </div>
</template>

<style scoped>
.qa-panel {
  display: flex;
  flex-direction: column;
  height: 100%;
}

.qa-panel__input-shell {
  position: relative;
  padding: 16px;
  border-top: 1px solid var(--color-border-muted);
  background: var(--insight-surface-secondary);
}

.qa-panel__status {
  --product-status-banner-align-items: center;
  --product-status-banner-gap: 8px;
  --product-status-banner-padding: 7px 10px;
  --product-status-banner-content-display: flex;
  --product-status-banner-content-align-items: center;
  --product-status-banner-content-gap: 6px;
  --product-status-banner-title-margin-bottom: 0;
  --product-status-banner-title-font-size: 12px;
  --product-status-banner-body-font-size: 12px;

  position: absolute;
  right: 16px;
  bottom: calc(100% + 8px);
  left: 16px;
  margin: 0;
}
</style>
