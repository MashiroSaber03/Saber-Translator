<template>
  <div class="lorebook-tree-editor">
    <div class="lorebook-tree-editor__head">
      <div class="lorebook-tree-editor__head-copy">
        <h3 class="lorebook-tree-editor__title">设定条目</h3>
        <p class="lorebook-tree-editor__description">
          展开条目可编辑内容和触发条件。
        </p>
      </div>
      <ProductActionRow appearance="accent" aria-label="世界书条目管理">
        <UiButton variant="secondary" size="sm" @click="addRootEntry">添加条目</UiButton>
        <UiButton variant="secondary" size="sm" :disabled="importing" @click="pickWorldbook">
          {{ importing ? '导入中...' : '导入世界书' }}
        </UiButton>
      </ProductActionRow>
    </div>

    <UiFileInput ref="worldbookInput" hidden accept=".json" @files-change="handleWorldbookSelect" />

    <ProductEmptyState
      v-if="entries.length === 0"
      icon-name="book-open"
      role="note"
      size="compact"
      title="暂无世界书条目"
      description="可以添加单条设定，或导入已有世界书。"
    />
    <div v-else class="lorebook-tree-editor__tree-list">
      <LorebookTreeBranch
        v-for="(entry, index) in entries"
        :key="entry.id"
        :entry="entry"
        :index="index"
        :sibling-count="entries.length"
        @update:entry="replaceRootEntry(index, $event)"
        @remove="removeRootEntry(index)"
        @move="moveRootEntry(index, $event)"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import UiFileInput from '@/components/ui/UiFileInput.vue'
import UiButton from '@/components/ui/UiButton.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductEmptyState from '@/components/product/ProductEmptyState.vue'
import { ref } from 'vue'
import type { LorebookEntryNode } from '@/types/characterStudio'
import LorebookTreeBranch from './LorebookTreeBranch.vue'
import { moveEntry, newEntry } from './lorebookEntries'

const props = defineProps<{
  entries: LorebookEntryNode[]
  importing: boolean
}>()

const emit = defineEmits<{
  (e: 'update:entries', value: LorebookEntryNode[]): void
  (e: 'import-worldbook', file: File): void
}>()

const worldbookInput = ref<InstanceType<typeof UiFileInput> | null>(null)

function addRootEntry() {
  emit('update:entries', [...props.entries, newEntry('新条目')])
}

function pickWorldbook() {
  worldbookInput.value?.click()
}

function handleWorldbookSelect(files: File[]) {
  const file = files[0]
  if (!file) return
  emit('import-worldbook', file)
  worldbookInput.value?.clear()
}

function replaceRootEntry(index: number, value: LorebookEntryNode) {
  emit(
    'update:entries',
    props.entries.map((entry, entryIndex) => (entryIndex === index ? value : entry))
  )
}

function removeRootEntry(index: number) {
  emit(
    'update:entries',
    props.entries.filter((_entry, entryIndex) => entryIndex !== index)
  )
}

function moveRootEntry(index: number, offset: -1 | 1) {
  emit('update:entries', moveEntry(props.entries, index, offset))
}
</script>

<style scoped>
.lorebook-tree-editor__head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}

.lorebook-tree-editor__title {
  margin: 0;
  font-size: 14px;
}

.lorebook-tree-editor__description {
  margin: 4px 0 0;
  color: var(--studio-text-muted);
  font-size: 12px;
}
</style>
