<template>
  <div class="lorebook-tree-branch">
    <details class="lorebook-tree-branch__details" :open="initiallyOpen">
      <summary class="lorebook-tree-branch__summary">
        <div class="lorebook-tree-branch__summary-main">
          <strong>{{ entry.comment || '未命名条目' }}</strong>
          <div class="lorebook-tree-branch__meta-item">
            {{ entry.constant ? '持续提供给角色' : entry.keys.join('、') || '尚未填写关键词' }}
            <span v-if="entry.children.length"> · {{ entry.children.length }} 个子项</span>
          </div>
        </div>
        <span class="lorebook-tree-branch__state">{{ !entry.enabled ? '已停用' : entry.constant ? '常驻' : '按需' }}</span>
      </summary>

      <div class="lorebook-tree-branch__body">
        <UiFormGrid class="lorebook-tree-branch__grid">
          <UiField class="lorebook-tree-branch__field--full" variant="settings" label="条目名称" :control-id="entryControlId('title')">
            <UiInput
              :id="entryControlId('title')"
              :model-value="entry.comment"
              variant="studio"
              @update:model-value="updateStringField('comment', String($event))"
            />
          </UiField>
          <UiField
            v-if="!entry.constant"
            variant="settings"
            label="关键词（逗号分隔）"
            :control-id="entryControlId('keys')"
          >
            <StudioListInput
              :id="entryControlId('keys')"
              :model-value="entry.keys"
              @update:model-value="updateEntry({ keys: $event })"
            />
          </UiField>
          <UiField
            v-if="!entry.constant"
            variant="settings"
            label="辅助词（逗号分隔）"
            :control-id="entryControlId('secondary-keys')"
          >
            <StudioListInput
              :id="entryControlId('secondary-keys')"
              :model-value="entry.secondary_keys"
              @update:model-value="updateEntry({ secondary_keys: $event })"
            />
          </UiField>
          <UiField
            class="lorebook-tree-branch__field--full"
            variant="settings"
            label="内容"
            :control-id="entryControlId('content')"
          >
            <UiTextarea
              :id="entryControlId('content')"
              :model-value="entry.content"
              rows="4"
              variant="studio"
              @update:model-value="updateStringField('content', $event)"
            />
          </UiField>
          <UiField variant="settings" label="优先级" :control-id="entryControlId('priority')">
            <UiNumberField
              :input-id="entryControlId('priority')"
              :model-value="entry.priority"
              aria-label="世界书条目优先级"
              :min="0"
              :step="10"
              variant="studio"
              @update:model-value="updateNumberField('priority', $event ?? 0)"
            />
          </UiField>
          <UiField variant="settings" label="注入位置" :control-id="entryControlId('position')">
            <UiSelect
              :id="entryControlId('position')"
              :model-value="entry.position"
              :options="LOREBOOK_POSITION_OPTIONS"
              variant="studio"
              @change="updateStringField('position', String($event))"
            />
          </UiField>
          <UiField v-if="entry.position === 'at_depth'" variant="settings" label="距最新消息" :control-id="entryControlId('depth')">
            <UiNumberField
              :input-id="entryControlId('depth')"
              :model-value="entry.depth"
              aria-label="世界书条目深度"
              :min="0"
              variant="studio"
              @update:model-value="updateNumberField('depth', $event ?? 0)"
            />
          </UiField>
          <UiField variant="settings" label="概率" :control-id="entryControlId('probability')">
            <UiNumberField
              :input-id="entryControlId('probability')"
              :model-value="entry.probability ?? null"
              aria-label="世界书条目概率"
              :min="0"
              :max="100"
              variant="studio"
              @update:model-value="updateProbability"
            />
          </UiField>
        </UiFormGrid>

        <div class="lorebook-tree-branch__toggles">
          <UiCheckbox
            :model-value="entry.enabled"
            label="启用"
            @change="updateBooleanField('enabled', $event)"
          />
          <UiCheckbox
            :model-value="entry.constant"
            label="常驻"
            @change="updateBooleanField('constant', $event)"
          />
          <UiCheckbox
            v-if="!entry.constant"
            :model-value="entry.selective"
            label="同时匹配辅助词"
            @change="updateBooleanField('selective', $event)"
          />
          <UiCheckbox
            :model-value="entry.prevent_recursion"
            label="不触发其他条目"
            @change="updateBooleanField('prevent_recursion', $event)"
          />
          <UiCheckbox
            v-if="!entry.constant"
            :model-value="entry.use_regex"
            label="用正则匹配"
            @change="updateBooleanField('use_regex', $event)"
          />
        </div>

        <ProductActionRow
          appearance="accent"
          class="lorebook-tree-branch__actions"
          aria-label="世界书条目操作"
        >
          <UiButton variant="secondary" size="sm" @click="$emit('move', -1)" :disabled="index === 0">
            上移
          </UiButton>
          <UiButton
            variant="secondary"
            size="sm"
            @click="$emit('move', 1)"
            :disabled="index >= siblingCount - 1"
          >
            下移
          </UiButton>
          <UiButton variant="secondary" size="sm" @click="addChild">添加子项</UiButton>
          <UiButton variant="secondary" tone="danger" size="sm" @click="$emit('remove')">
            删除
          </UiButton>
        </ProductActionRow>

        <div v-if="entry.children.length > 0" class="lorebook-tree-branch__children">
          <LorebookTreeBranch
            v-for="(child, childIndex) in entry.children"
            :key="child.id"
            :entry="child"
            :index="childIndex"
            :sibling-count="entry.children.length"
            @update:entry="replaceChild(childIndex, $event)"
            @remove="removeChild(childIndex)"
            @move="moveChild(childIndex, $event)"
          />
        </div>
      </div>
    </details>
  </div>
</template>

<script setup lang="ts">
import UiTextarea from '@/components/ui/UiTextarea.vue'
import UiInput from '@/components/ui/UiInput.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiCheckbox from '@/components/ui/UiCheckbox.vue'
import UiField from '@/components/ui/UiField.vue'
import UiFormGrid from '@/components/ui/UiFormGrid.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import type { LorebookEntryNode } from '@/types/characterStudio'
import type { UiSelectOption } from '@/components/ui/selectTypes'
import { moveEntry, newEntry } from './lorebookEntries'
import StudioListInput from './StudioListInput.vue'

const LOREBOOK_POSITION_OPTIONS: UiSelectOption[] = [
  { label: '角色设定前', value: 'before_char' },
  { label: '角色设定后', value: 'after_char' },
  { label: '指定消息位置', value: 'at_depth' },
]

const props = defineProps<{
  entry: LorebookEntryNode
  index: number
  siblingCount: number
}>()

const emit = defineEmits<{
  (e: 'update:entry', value: LorebookEntryNode): void
  (e: 'remove'): void
  (e: 'move', offset: -1 | 1): void
}>()

const initiallyOpen = !props.entry.content

function entryControlId(field: string) {
  return `lorebook-${props.entry.id}-${field}`
}

function updateEntry(patch: Partial<LorebookEntryNode>) {
  emit('update:entry', { ...props.entry, ...patch })
}

function updateStringField(field: 'comment' | 'content' | 'position', value: string) {
  updateEntry({ [field]: value })
}

function updateNumberField(field: 'priority' | 'depth', value: number) {
  updateEntry({ [field]: value })
}

function updateBooleanField(
  field: 'enabled' | 'constant' | 'selective' | 'prevent_recursion' | 'use_regex',
  value: boolean
) {
  updateEntry({ [field]: value })
}

function updateProbability(value: number | null) {
  updateEntry({ probability: value ?? undefined })
}

function addChild() {
  updateEntry({ children: [...props.entry.children, newEntry('新子条目')] })
}

function replaceChild(index: number, value: LorebookEntryNode) {
  updateEntry({
    children: props.entry.children.map((child, childIndex) =>
      childIndex === index ? value : child
    ),
  })
}

function removeChild(index: number) {
  updateEntry({
    children: props.entry.children.filter((_child, childIndex) => childIndex !== index),
  })
}

function moveChild(index: number, offset: -1 | 1) {
  updateEntry({ children: moveEntry(props.entry.children, index, offset) })
}
</script>

<style scoped>
.lorebook-tree-branch {
  border-top: 1px solid var(--studio-border-default);
}

.lorebook-tree-branch__summary {
  list-style: none;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  padding-block: 12px;
  cursor: pointer;
}

.lorebook-tree-branch__summary::-webkit-details-marker {
  display: none;
}

.lorebook-tree-branch__summary::before {
  content: '›';
  font-size: 18px;
  color: var(--studio-text-muted);
}

.lorebook-tree-branch__details[open] > .lorebook-tree-branch__summary::before {
  transform: rotate(90deg);
}

.lorebook-tree-branch__summary-main {
  min-width: 0;
  flex: 1;
  overflow-wrap: anywhere;
}

.lorebook-tree-branch__meta-item,
.lorebook-tree-branch__state {
  color: var(--studio-text-muted);
  font-size: 12px;
}

.lorebook-tree-branch__meta-item {
  margin-top: 4px;
}

.lorebook-tree-branch__actions {
  margin-top: 12px;
}

.lorebook-tree-branch__body {
  padding-bottom: 16px;
}

.lorebook-tree-branch__grid {
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
  gap: 10px;
  margin-bottom: 0;
}

.lorebook-tree-branch__field--full {
  grid-column: 1 / -1;
}

.lorebook-tree-branch__toggles {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  margin-top: 12px;
}

.lorebook-tree-branch__children {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-top: 14px;
  padding-left: 16px;
  border-left: 2px solid var(--studio-border-default);
}
</style>
