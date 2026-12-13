<script setup lang="ts">
import { computed } from 'vue'
import ProductEmptyState from '@/components/product/ProductEmptyState.vue'
import { buildCharacterStudioGreetingOptions, studioCharacterName } from '@/utils/characterStudioGreetings'
import { hasUnsummarizedChatMessages } from '@/stores/characterStudioChatSession'
import ChatComposer from './ChatComposer.vue'
import MessageList from './MessageList.vue'
import SessionToolbar from './SessionToolbar.vue'
import StudioPreviewWorkspacePanel from './StudioPreviewWorkspacePanel.vue'
import type {
  CharacterStudioChatAttachment,
  CharacterStudioChatSession,
  CharacterStudioChatSessionSummary,
  CharacterStudioDocument,
  CharacterStudioGreetingOption,
} from '@/types/characterStudio'

const props = defineProps<{
  archivedSessions: CharacterStudioChatSessionSummary[]
  acceptedChatSubmissionCount?: number
  availableGreetings?: CharacterStudioGreetingOption[]
  bookId: string
  chatExporting: boolean
  chatAbortable?: boolean
  chatImporting: boolean
  chatLoading: boolean
  chatBusy: boolean
  chatPromptLoading: boolean
  chatStreaming: boolean
  chatSummarizing: boolean
  document: CharacterStudioDocument | null
  session: CharacterStudioChatSession | null
}>()

const emit = defineEmits<{
  (event: 'abort-chat'): void
  (event: 'delete-session', session: CharacterStudioChatSessionSummary): void
  (event: 'delete-message', messageId: string): void
  (event: 'edit-message', value: { messageId: string; content: string }): void
  (event: 'export-session'): void
  (event: 'import-session', file: File): void
  (event: 'new-session', greetingId?: string): void
  (event: 'open-greeting-picker'): void
  (event: 'open-image-preview', attachment: CharacterStudioChatAttachment): void
  (event: 'open-prompt-preview'): void
  (event: 'regenerate-message', messageId: string): void
  (event: 'send-chat', value: { content: string; attachments: File[] }): void
  (event: 'summarize-session'): void
  (event: 'switch-session', sessionId: string): void
}>()

const currentSessionId = computed(() => props.session?.session_id || '')
const currentSessionLabel = computed(() => props.session?.title || '当前会话')
const currentSessionExcerpt = computed(() => {
  const messages = props.session?.messages || []
  const last = messages[messages.length - 1]
  return last?.content || ''
})
const currentSessionMeta = computed(() => `${props.session?.messages.length || 0} 条消息`)
const canSummarize = computed(() => hasUnsummarizedChatMessages(props.session))
const summarizedCount = computed(() => {
  const session = props.session
  if (!session?.summary_through_message_id) return 0
  return session.messages.findIndex(m => m.message_id === session.summary_through_message_id) + 1
})
const displayGreetings = computed(() =>
  props.availableGreetings?.length
    ? props.availableGreetings
    : buildCharacterStudioGreetingOptions(props.document)
)
const currentGreetingId = computed(() => {
  const source = props.session?.greeting_source || {}
  if (source.type === 'first_message') {
    const hasFirstMessage = displayGreetings.value.some(item => item.greeting_id === 'first')
    if (hasFirstMessage) return 'first'
  }
  if (source.type === 'alternate_greeting' && typeof source.index === 'number') {
    const greetingId = `alternate-${source.index}`
    const hasAlternate = displayGreetings.value.some(item => item.greeting_id === greetingId)
    if (hasAlternate) return greetingId
  }
  return displayGreetings.value[0]?.greeting_id || ''
})
const currentGreetingLabel = computed(() => {
  const selected = displayGreetings.value.find(item => item.greeting_id === currentGreetingId.value)
  return selected?.label || '选择开场白'
})
const assistantName = computed(() => props.document ? studioCharacterName(props.document.identity, '对方') : '角色')

function attachmentUrl(attachment: CharacterStudioChatAttachment) {
  return attachment.asset_path
}

function switchSession(sessionId: string) {
  if (!sessionId || sessionId === props.session?.session_id) return
  emit('switch-session', sessionId)
}
</script>

<template>
  <StudioPreviewWorkspacePanel class="chat-workspace">
    <SessionToolbar
      :archived-sessions="archivedSessions"
      :can-use-greeting="displayGreetings.length > 0"
      :can-summarize="canSummarize"
      :chat-exporting="chatExporting"
      :chat-importing="chatImporting"
      :chat-busy="chatBusy"
      :chat-prompt-loading="chatPromptLoading"
      :chat-summarizing="chatSummarizing"
      :current-greeting-label="currentGreetingLabel"
      :current-session-excerpt="currentSessionExcerpt"
      :current-session-id="currentSessionId"
      :current-session-label="currentSessionLabel"
      :current-session-meta="currentSessionMeta"
      :has-document="Boolean(document)"
      :has-session="Boolean(session)"
      @choose-session="switchSession"
      @delete-session="$emit('delete-session', $event)"
      @export-session="$emit('export-session')"
      @import-session="$emit('import-session', $event)"
      @new-session="$emit('new-session')"
      @open-greeting-picker="$emit('open-greeting-picker')"
      @open-prompt-preview="$emit('open-prompt-preview')"
      @summarize-session="$emit('summarize-session')"
    />

    <ProductEmptyState
      v-if="!document"
      icon-name="users"
      role="note"
      size="compact"
      title="选择角色文档后可开始聊天"
    />
    <template v-else-if="!session">
      <ProductEmptyState
        icon-name="message"
        role="note"
        size="compact"
        :title="chatLoading ? '聊天会话加载中...' : '当前还没有聊天会话'"
      />
    </template>
    <template v-else>
      <details v-if="session.summary_blocks.length" :key="session.session_id" class="chat-workspace__memory">
        <summary>会话记忆<span v-if="summarizedCount"> · 已整理前 {{ summarizedCount }} 条消息</span></summary>
        <p v-for="(block, index) in session.summary_blocks" :key="index">{{ block.summary }}</p>
      </details>
      <MessageList
        :assistant-name="assistantName"
        :attachment-url-for="attachmentUrl"
        :chat-busy="chatBusy"
        :session="session"
        @delete-message="$emit('delete-message', $event)"
        @edit-message="$emit('edit-message', $event)"
        @open-image-preview="$emit('open-image-preview', $event)"
        @regenerate-message="$emit('regenerate-message', $event)"
      />
      <ChatComposer
        :key="session.session_id"
        :chat-busy="chatBusy"
        :accepted-chat-submission-count="acceptedChatSubmissionCount"
        :chat-abortable="chatAbortable"
        :chat-streaming="chatStreaming"
        @abort-chat="$emit('abort-chat')"
        @send-chat="$emit('send-chat', $event)"
      />
    </template>
  </StudioPreviewWorkspacePanel>
</template>

<style scoped>
.chat-workspace {
  gap: 12px;
  min-height: 0;
}

.chat-workspace__memory {
  flex: none;
  max-height: 26%;
  overflow: auto;
  color: var(--studio-text-muted);
  font-size: 13px;
  line-height: 1.65;
}

.chat-workspace__memory summary {
  cursor: pointer;
  color: var(--color-text-link-strong);
}

.chat-workspace__memory p {
  margin: 6px 0;
  white-space: pre-wrap;
}
</style>
