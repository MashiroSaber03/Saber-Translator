<template>
  <div class="character-studio-sidebar">
    <div class="character-studio-sidebar__toolbar" :class="{ 'character-studio-sidebar__toolbar--folded': selected }">
      <div class="character-studio-sidebar__actions">
        <ProductSearchField
          :model-value="search"
          class="character-studio-sidebar__search"
          aria-label="搜索角色资源"
          placeholder="搜索角色 / 标签 / 来源"
          :show-icon="false"
          :disabled="workspaceLoading"
          @update:model-value="$emit('update:search', $event)"
          @clear="$emit('update:search', '')"
        />
        <ProductActionRow
          appearance="accent"
          class="character-studio-sidebar__action-row"
          aria-label="角色资源操作"
          justify="start"
        >
          <UiButton
            variant="primary"
            class="character-studio-sidebar__create-action"
            :disabled="creatingManual || importingFile"
            @click="$emit('create-manual')"
          >
            {{ creatingManual ? '新建中...' : '空白新建' }}
          </UiButton>
          <UiButton
            variant="secondary"
            class="character-studio-sidebar__import-action"
            :disabled="creatingManual || importingFile"
            @click="pickImport"
          >
            {{ importingFile ? '导入中...' : '导入' }}
          </UiButton>
        </ProductActionRow>
      </div>

      <ProductSegmentedTabs
        v-model:active-tab="mobilePane"
        class="character-studio-sidebar__tabs"
        aria-label="角色资源分类"
        :tabs="[{ id: 'source', label: '从原作生成' }, { id: 'cards', label: '我的角色卡' }]"
      />
      <UiFileInput
        ref="fileInput"
        hidden
        accept=".json,.png,.jpg,.jpeg,.webp,.gif,.bmp"
        @files-change="handleFileSelect"
      />
    </div>

    <div class="character-studio-sidebar__content">
      <CandidateListPane
        :candidates="candidates"
        :has-timeline="hasTimeline"
        :creating-candidate-id="creatingCandidateId"
        :selected-id="selected?.id"
        class="character-studio-sidebar__candidates"
        :class="{ 'character-studio-sidebar__folded': selected || mobilePane !== 'source' }"
        @create="selected = $event"
      />
      <CardCreationForm
        v-if="selected"
        :key="selected.id"
        :candidate="selected"
        :busy="!!creatingCandidateId"
        @cancel="selected = null"
        @create="$emit('create-from-candidate', $event)"
      />
      <DocumentListPane
        v-else
        class="character-studio-sidebar__selection"
        :class="{ 'character-studio-sidebar__folded': mobilePane !== 'cards' }"
        :documents="documents"
        :current-document-id="currentDocumentId"
        :opening-document-id="openingDocumentId"
        @open="$emit('open-document', $event)"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import UiFileInput from '@/components/ui/UiFileInput.vue'
import UiButton from '@/components/ui/UiButton.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductSearchField from '@/components/product/ProductSearchField.vue'
import ProductSegmentedTabs from '@/components/product/ProductSegmentedTabs.vue'
import { ref } from 'vue'
import type { CharacterStudioCandidate, CharacterStudioSummary, StudioCandidateCreation } from '@/types/characterStudio'
import DocumentListPane from './DocumentListPane.vue'
import CandidateListPane from './CandidateListPane.vue'
import CardCreationForm from './CardCreationForm.vue'

const selected = ref<CharacterStudioCandidate | null>(null)
const mobilePane = ref('source')

defineProps<{
  documents: CharacterStudioSummary[]
  candidates: CharacterStudioCandidate[]
  search: string
  currentDocumentId: string
  hasTimeline: boolean
  workspaceLoading: boolean
  creatingManual: boolean
  importingFile: boolean
  openingDocumentId: string
  creatingCandidateId: string
}>()

const emit = defineEmits<{
  (e: 'update:search', value: string): void
  (e: 'open-document', docId: string): void
  (e: 'create-manual'): void
  (e: 'create-from-candidate', request: StudioCandidateCreation): void
  (e: 'import-file', file: File): void
}>()

const fileInput = ref<InstanceType<typeof UiFileInput> | null>(null)

function pickImport() {
  fileInput.value?.click()
}

function handleFileSelect(files: File[]) {
  const file = files[0]
  if (!file) return
  emit('import-file', file)
  fileInput.value?.clear()
}
</script>

<style scoped>
.character-studio-sidebar {
  --studio-text-strong: var(--color-text-heading);
  --studio-text-default: var(--color-text-default);
  --studio-text-subtle: var(--color-text-supporting);
  --studio-border-default: var(--color-border-default);
  --studio-border-strong: var(--color-border-default);
  --studio-surface-soft: var(--color-surface-page);
  --studio-surface-tint: color-mix(in srgb, var(--color-action-brand) 8%, var(--color-surface-card));

  display: flex;
  flex-direction: column;
  min-width: 0;
  height: 100%;
  background: var(--color-surface-card);
}

.character-studio-sidebar__toolbar {
  padding: 14px 22px;
  border-bottom: 1px solid var(--color-border-default);
}

.character-studio-sidebar__actions {
  display: flex;
  align-items: center;
  gap: 14px;
  justify-content: space-between;
  flex-wrap: wrap;
}

.character-studio-sidebar__search {
  --product-search-field-radius: 8px;
  --product-search-field-background: var(--color-surface-page);
  --product-search-field-border: 1px solid var(--color-border-default);

  width: min(390px, 100%);
}

.character-studio-sidebar__content {
  flex: 1;
  min-height: 0;
  display: grid;
  grid-template-columns: minmax(320px, 39%) minmax(0, 1fr);
}

.character-studio-sidebar__candidates,
.character-studio-sidebar__selection {
  min-height: 0;
  min-width: 0;
  overflow: auto;
  padding: 22px;
}

.character-studio-sidebar__candidates {
  background: var(--color-surface-page);
  border-right: 1px solid var(--color-border-default);
}

.character-studio-sidebar .character-studio-sidebar__tabs {
  display: none;
}

@media (--breakpoint-md-down) {
  .character-studio-sidebar .character-studio-sidebar__tabs {
    display: flex;
    margin-top: 10px;
  }

  .character-studio-sidebar__content {
    display: block;
    overflow: auto;
  }

  .character-studio-sidebar__candidates,
  .character-studio-sidebar__selection {
    overflow: visible;
    padding: 16px;
  }

  .character-studio-sidebar__toolbar--folded,
  .character-studio-sidebar .character-studio-sidebar__folded {
    display: none;
  }

  .character-studio-sidebar__toolbar {
    padding: 12px 16px;
  }
}
</style>
