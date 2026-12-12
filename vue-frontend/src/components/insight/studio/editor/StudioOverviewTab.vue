<script setup lang="ts">
import { computed } from 'vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiCheckbox from '@/components/ui/UiCheckbox.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductRecordCard from '@/components/product/ProductRecordCard.vue'
import DiagnosticsPanel from '../DiagnosticsPanel.vue'
import StudioEditorSectionPanel from './StudioEditorSectionPanel.vue'
import type {
  CharacterStudioDocument,
  CharacterStudioEditorPendingState,
  CharacterStudioSection,
  ExportDiagnostic,
} from '@/types/characterStudio'

type FreezeItem = {
  key: CharacterStudioSection
  label: string
}

type ReviewSummary = {
  summary: string
  issues: string[]
  suggestions: string[]
} | null

const props = defineProps<{
  diagnostics: ExportDiagnostic | null
  document: CharacterStudioDocument
  flattenedLorebookCount: number
  freezeItems: readonly FreezeItem[]
  isFrozen: (section: CharacterStudioSection) => boolean
  latestReview: ReviewSummary
  pendingState: CharacterStudioEditorPendingState
}>()

defineEmits<{
  (event: 'tab', value: 'character' | 'greetings' | 'lorebook' | 'scripts'): void
  (event: 'toggleFrozen', section: CharacterStudioSection, value: boolean): void
  (event: 'validate'): void
}>()

const sections = computed(() => {
  const { identity, coreMessages, regexScripts, stateTasks } = props.document
  return [
    { id: 'character', label: '角色设定', icon: 'users',
      summary: identity.description ? '编辑简介、性格和场景' : '尚未填写简介' },
    { id: 'greetings', label: '问候语', icon: 'message',
      summary: `${coreMessages.first_message ? '已设置主问候' : '未设置主问候'} · ${coreMessages.alternate_greetings.length} 条备用` },
    { id: 'lorebook', label: '世界书', icon: 'book-open',
      summary: `${props.flattenedLorebookCount} 条知识` },
    { id: 'scripts', label: '脚本任务', icon: 'settings',
      summary: `${regexScripts.length} 个脚本 · ${stateTasks.length} 个任务` },
  ] as const
})
</script>

<template>
  <section class="studio-overview-tab">
    <div class="studio-overview-tab__quick-grid">
      <ProductRecordCard
        v-for="section in sections"
        :key="section.id"
        as="button"
        class="studio-overview-tab__quick-card"
        :aria-label="`打开${section.label}`"
        @click="$emit('tab', section.id)"
      >
        <span class="studio-overview-tab__quick-title">
          <UiIcon :name="section.icon" :size="16" />
          {{ section.label }}
          <UiIcon name="chevron-right" :size="14" />
        </span>
        <span class="studio-overview-tab__quick-description">{{ section.summary }}</span>
      </ProductRecordCard>
    </div>

    <StudioEditorSectionPanel title="保护设置" description="钉住后，AI 生成和卡片助手都会保留这些内容。">
      <div class="studio-overview-tab__freeze-grid">
        <UiCheckbox
          v-for="item in freezeItems" :key="item.key"
          :input-id="`studio-freeze-${item.key}`"
          :label="item.label"
          :model-value="isFrozen(item.key)"
          :aria-label="`钉住${item.label}`"
          @change="$emit('toggleFrozen', item.key, $event)"
        />
      </div>
    </StudioEditorSectionPanel>

    <StudioEditorSectionPanel title="最近诊断">
      <template #actions>
        <ProductActionRow appearance="accent" aria-label="诊断操作">
          <UiButton
            variant="secondary"
            :disabled="pendingState.validating"
            size="sm"
            @click="$emit('validate')"
          >
            {{ pendingState.validating ? '诊断中...' : '重新诊断' }}
          </UiButton>
        </ProductActionRow>
      </template>
      <DiagnosticsPanel :diagnostics="diagnostics" />
    </StudioEditorSectionPanel>

    <StudioEditorSectionPanel v-if="latestReview" title="最近审查">
      <div class="studio-overview-tab__review-summary">
        <strong class="studio-overview-tab__review-title">{{ latestReview.summary }}</strong>
        <ul v-if="latestReview.issues.length > 0" class="studio-overview-tab__review-list">
          <li v-for="(item, index) in latestReview.issues" :key="`review-issue-${index}`">
            {{ item }}
          </li>
        </ul>
        <ul
          v-if="latestReview.suggestions.length > 0"
          class="studio-overview-tab__review-list studio-overview-tab__review-list--suggestions"
        >
          <li
            v-for="(item, index) in latestReview.suggestions"
            :key="`review-suggestion-${index}`"
          >
            {{ item }}
          </li>
        </ul>
      </div>
    </StudioEditorSectionPanel>
  </section>
</template>

<style scoped>
.studio-overview-tab {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.studio-overview-tab__quick-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}

.studio-overview-tab__quick-card {
  --product-record-card-padding: 10px 12px;
  --product-record-card-background: var(--studio-surface-soft);
  --product-record-card-border: transparent;
  --product-record-card-shadow-hover: none;
}

.studio-overview-tab__quick-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 14px;
  font-weight: 600;
  color: var(--studio-text-strong);
}

.studio-overview-tab__quick-title > :last-child {
  margin-inline-start: auto;
  color: var(--studio-text-muted);
}

.studio-overview-tab__quick-description {
  display: block;
  margin-top: 4px;
  font-size: 12px;
  color: var(--studio-text-muted);
}

.studio-overview-tab__freeze-grid {
  --ui-checkbox-align-items: center;
  --ui-checkbox-input-margin: 0;

  display: flex;
  flex-wrap: wrap;
  gap: 10px 18px;
  margin-top: 10px;
  font-size: 14px;
}

.studio-overview-tab__review-summary {
  margin-top: 14px;
  color: var(--studio-text-default);
  font-size: 13px;
  line-height: 1.7;
}

.studio-overview-tab__review-title {
  display: block;
}

.studio-overview-tab__review-list {
  margin: 10px 0 0;
  padding-left: 18px;
}

.studio-overview-tab__review-list--suggestions {
  color: var(--color-text-brand);
}
</style>
