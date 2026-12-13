<script setup lang="ts">
import { computed } from 'vue'
import { displayStudioText } from '@/utils/characterStudioGreetings'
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

const design = computed(() => props.document.identity.design)
const story = computed(() => design.value?.kind === 'story')
const introduction = computed(() => {
  const { identity } = props.document
  return displayStudioText(story.value ? identity.scenario : identity.personality || identity.description, identity)
})

const sections = computed(() => {
  const { identity, coreMessages, regexScripts, stateTasks } = props.document
  return [
    { id: 'character', label: '角色设定', icon: 'users',
      summary: identity.description || identity.personality || identity.scenario ? '编辑简介、性格和场景' : '尚未填写简介' },
    { id: 'greetings', label: '开场与对话', icon: 'message',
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
    <template v-if="design">
      <section class="studio-overview-tab__reading">
        <div class="studio-overview-tab__heading">
          <h3>{{ story ? '故事起点' : document.identity.personality ? '思考与表达' : '角色特征' }}</h3>
          <UiButton variant="link" size="sm" @click="$emit('tab', 'character')">编辑设定</UiButton>
        </div>
        <p>{{ introduction || '还没有内容，可以生成整卡或手动填写。' }}</p>
      </section>
      <section v-if="!story && document.identity.scenario" class="studio-overview-tab__reading">
        <h3>新角色设定</h3>
        <p>{{ displayStudioText(document.identity.scenario, document.identity) }}</p>
      </section>
      <div class="studio-overview-tab__heading">
        <h3>世界书 <span>{{ flattenedLorebookCount }} 条</span></h3>
        <UiButton variant="link" size="sm" @click="$emit('tab', 'lorebook')">编辑条目</UiButton>
      </div>
      <div class="studio-overview-tab__entries">
        <details v-for="entry in document.lorebook.entries" :key="entry.id" class="studio-overview-tab__entry">
          <summary>
            {{ entry.comment || entry.keys[0] || '未命名条目' }}
            <span>{{ !entry.enabled ? '已停用' : entry.constant ? '常驻' : '按需' }}</span>
          </summary>
          <div v-if="!entry.constant && entry.keys.length" class="studio-overview-tab__keys">
            触发词 {{ entry.keys.join('、') }}
            <template v-if="entry.secondary_keys?.length">
              {{ entry.selective ? '并且' : '或' }} {{ entry.secondary_keys.join('、') }}
            </template>
          </div>
          <p>{{ displayStudioText(entry.content, document.identity) }}</p>
        </details>
      </div>
    </template>
    <div v-else class="studio-overview-tab__quick-grid">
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

    <details class="studio-overview-tab__advanced" :open="!design">
      <summary>生成保护与检查</summary>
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
    </details>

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

.studio-overview-tab__heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.studio-overview-tab__reading h3,
.studio-overview-tab__heading h3 {
  margin: 0;
  font-size: 15px;
}

.studio-overview-tab__reading p,
.studio-overview-tab__entry p {
  margin: 8px 0 0;
  font-size: 14px;
  line-height: 1.8;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  color: var(--studio-text-default);
}

.studio-overview-tab__keys {
  margin-top: 8px;
  color: var(--studio-text-muted);
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.studio-overview-tab__entries {
  margin-top: -8px;
}

.studio-overview-tab__entry,
.studio-overview-tab__advanced {
  padding-block: 11px;
  border-top: 1px solid var(--studio-border-default);
  font-size: 13px;
}

.studio-overview-tab summary {
  cursor: pointer;
  overflow-wrap: anywhere;
}

.studio-overview-tab__advanced[open] > summary {
  margin-bottom: 16px;
}

.studio-overview-tab__entry span,
.studio-overview-tab__heading span {
  color: var(--studio-text-muted);
  margin-inline-start: 6px;
  font-size: 12px;
  font-weight: 400;
}

.studio-overview-tab__entry span {
  float: right;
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
