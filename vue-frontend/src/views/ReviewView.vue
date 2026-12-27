<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { pageTranslationStatus } from '@/adapters/v2ContentAdapter'
import { ApiClientError } from '@/api/client'
import { getChapterReview, savePageReviewFeedback, type V2ChapterReview } from '@/api/v2/content'
import ProductEmptyState from '@/components/product/ProductEmptyState.vue'
import ReaderImage from '@/components/reader/ReaderImage.vue'
import AppShell from '@/components/ui/AppShell.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiTextarea from '@/components/ui/UiTextarea.vue'

type ReviewRow = V2ChapterReview['items'][number] & {
  draft: string
  saving: boolean
  error: string
}

const props = defineProps<{ chapterId: string }>()
const chapter = ref<Omit<V2ChapterReview, 'items'>>()
const sourceLabel = computed(() => chapter.value?.continuation ? '画稿底图' : '原图')
const resultLabel = computed(() => chapter.value?.continuation ? '排字成品' : '精翻图')
const rows = ref<ReviewRow[]>([])
const loadError = ref('')
let generation = 0

function dirty(row: ReviewRow) {
  return row.draft !== (row.feedback?.text ?? '')
}

const saving = computed(() => rows.value.some(row => row.saving))
const unsaved = computed(() => rows.value.filter(dirty))
const noteCount = computed(() => rows.value.filter(row => row.feedback?.text.trim()).length)
const status = computed(() => {
  if (unsaved.value.some(row => row.error)) return '有意见未保存'
  if (saving.value) return '正在保存…'
  if (!unsaved.value.length && noteCount.value) return `已保存 ${noteCount.value} 页意见`
  return '离开输入框自动保存'
})

async function load() {
  if (saving.value || unsaved.value.length) return
  const id = ++generation
  try {
    const { items, ...summary } = await getChapterReview(props.chapterId)
    if (id !== generation || unsaved.value.length) return
    chapter.value = summary
    rows.value = items.map(item => ({
      ...item, draft: item.feedback?.text ?? '', saving: false, error: '',
    }))
    loadError.value = ''
  } catch {
    if (id === generation) loadError.value = '无法读取审稿内容，请确认服务可用、章节仍在书架中。'
  }
}

async function save(row: ReviewRow) {
  if (row.saving || !dirty(row)) return
  // A refresh from switching tabs must not replace edits made while it was loading.
  generation++
  row.saving = true
  row.error = ''
  try {
    while (dirty(row)) {
      row.feedback = await savePageReviewFeedback(row.page.id, {
        baseRevision: row.feedback?.revision ?? 0,
        documentRevision: row.page.documentRevision,
        text: row.draft,
      })
    }
  } catch (error) {
    row.error = error instanceof Error ? error.message : '保存失败，请重试'
    if (error instanceof ApiClientError && error.status === 409) {
      row.error += '。请先复制本页意见，再刷新页面。'
    }
  } finally {
    row.saving = false
  }
}

function saveAll() {
  unsaved.value.forEach(save)
}

watch(() => props.chapterId, () => {
  saveAll()
  chapter.value = undefined
  rows.value = []
  loadError.value = ''
  void load()
}, { immediate: true })

onMounted(() => {
  window.addEventListener('focus', load)
  window.addEventListener('pagehide', saveAll)
})
onBeforeUnmount(() => {
  window.removeEventListener('focus', load)
  window.removeEventListener('pagehide', saveAll)
  saveAll()
})
</script>

<template>
  <AppShell class="review" chrome="fixed" header-height="60px">
    <template #header>
      <header class="review__header">
        <div class="width bar">
          <h1><UiIcon class="review__icon" name="book-open" :size="21" />漫画审稿</h1>
          <template v-if="chapter">
            <div class="chapter">
              <strong>{{ chapter.bookTitle }}</strong>
              <span v-if="chapter.chapterTitle !== chapter.bookTitle">{{ chapter.chapterTitle }}</span>
              <span>共 {{ rows.length }} 页</span>
            </div>
            <span class="status" role="status">{{ status }}</span>
            <UiButton variant="primary" size="sm" @mousedown.prevent @click="saveAll">
              <UiIcon name="save" :size="16" />保存意见
            </UiButton>
          </template>
        </div>
      </header>
      <div v-if="rows.length" class="width grid labels">
        <span>{{ sourceLabel }}</span>
        <span>{{ resultLabel }}</span>
        <span>修改意见</span>
      </div>
    </template>

    <main class="width">
      <ProductEmptyState v-if="loadError" title="审稿页加载失败" :description="loadError">
        <template #actions><UiButton @click="load">重新加载</UiButton></template>
      </ProductEmptyState>
      <ProductEmptyState v-else-if="!chapter" title="正在读取画稿…" />
      <ProductEmptyState v-else-if="!rows.length" title="本章暂无页面" />
      <article
        v-for="row in rows"
        :key="row.page.id"
        class="grid page"
        :aria-label="`第 ${row.page.ordinal} 页`"
        :style="{ '--ratio': `${row.page.width ?? 2} / ${row.page.height ?? 3}` }"
      >
        <div class="art">
          <ReaderImage :src="row.page.sourceUrl" :alt="`第 ${row.page.ordinal} 页${sourceLabel}`" loading="lazy" full-size-link />
        </div>
        <div class="art">
          <ReaderImage
            v-if="pageTranslationStatus(row.page) === 'completed' && row.page.translatedUrl"
            :src="row.page.translatedUrl"
            :alt="`第 ${row.page.ordinal} 页${resultLabel}`"
            loading="lazy"
            full-size-link
          />
          <div v-else class="missing">
            <UiIcon name="image" :size="24" />
            <span>{{ pageTranslationStatus(row.page) === 'processing' ? '正在更新' : '暂无可用' }}{{ resultLabel }}</span>
            <UiButton size="sm" @click="load">刷新</UiButton>
          </div>
        </div>
        <div class="note">
          <div class="note__heading">
            <label :for="`note-${row.page.id}`">第 {{ row.page.ordinal }} 页</label>
            <span v-if="row.saving">保存中…</span>
            <span v-else-if="dirty(row)">未保存</span>
            <span v-else-if="row.feedback?.text && row.feedback.documentRevision !== row.page.documentRevision">
              留言后已更新页面
            </span>
            <span v-else-if="row.feedback?.text"><UiIcon name="check" :size="15" />已保存</span>
          </div>
          <UiTextarea
            :id="`note-${row.page.id}`"
            v-model="row.draft"
            class="note__input"
            :rows="6"
            :maxlength="10000"
            :error="dirty(row) && !!row.error"
            placeholder="写下这页需要修改的地方…"
            @blur="save(row)"
          />
          <p v-if="dirty(row) && row.error" class="error" role="alert">{{ row.error }}</p>
          <p v-if="row.page.ordinal === 1" class="hint">写完后，告诉 Agent「按我的意见返修」。</p>
        </div>
      </article>
    </main>
  </AppShell>
</template>

<style scoped>
.review {
  --toolbar: 60px;
  --labels: 42px;
  --gutter: clamp(12px, 1.4vw, 24px);

  background: var(--color-surface-page);
  color: var(--color-text-strong);
  font-size: 14px;
}

.width {
  width: min(100% - 2 * var(--gutter), 1840px);
  margin-inline: auto;
}

.review__header {
  background: var(--color-surface-base);
  border-bottom: 1px solid var(--color-border-muted);
}

.bar, h1, .chapter, .note__heading, .note__heading span {
  display: flex;
  align-items: center;
  gap: 12px;
}

.bar {
  height: var(--toolbar);
}

h1 {
  margin: 0;
  font-size: 18px;
  gap: 8px;
  white-space: nowrap;
}

.review__icon {
  color: var(--color-text-brand);
}

.chapter {
  min-width: 0;
  padding-left: 16px;
  border-left: 1px solid var(--color-border-default);
  color: var(--color-text-secondary);
}

.chapter > * {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.chapter strong {
  color: var(--color-text-strong);
}

.chapter :last-child {
  flex: none;
}

.status {
  margin-left: auto;
  white-space: nowrap;
  font-size: 13px;
  color: var(--color-text-secondary);
}

.grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr)) clamp(248px, 21vw, 340px);
  gap: var(--gutter);
}

.labels {
  height: var(--labels);
  align-items: center;
  font-weight: 600;
  background: var(--color-surface-page);
}

.labels span:not(:last-child) {
  text-align: center;
}

.page {
  padding-bottom: var(--gutter);
  align-items: start;
}

.art {
  width: 100%;
  aspect-ratio: var(--ratio);
  background: var(--color-surface-base);
  box-shadow: 0 1px 5px var(--shadow-soft);
}

.missing {
  display: grid;
  height: 100%;
  place-content: center;
  justify-items: center;
  gap: 10px;
  color: var(--color-text-secondary);
}

.note {
  position: sticky;
  top: calc(var(--toolbar) + var(--labels) + 1px);
  padding: 16px;
  border: 1px solid var(--color-border-muted);
  border-radius: var(--radius-lg);
  background: var(--color-surface-base);
}

.note__heading {
  justify-content: space-between;
  margin-bottom: 10px;
  font-size: 16px;
  font-weight: 600;
}

.note__heading span {
  gap: 4px;
  color: var(--color-text-secondary);
  font-size: 12px;
  font-weight: 400;
}

.note__input {
  display: block;
  font-size: 14px;
  line-height: 1.65;
  resize: vertical;
}

.hint, .error {
  margin: 10px 0 0;
  color: var(--color-text-secondary);
  font-size: 13px;
}

.error {
  color: var(--color-text-danger);
}

@media (--breakpoint-md-down) {
  .chapter, .labels span:last-child {
    display: none;
  }

  .grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .note {
    position: static;
    grid-column: 1 / -1;
    padding: 12px;
  }

  .note__input {
    height: 100px;
  }
}

@media (--breakpoint-xs-down) {
  .status {
    font-size: 12px;
    white-space: normal;
    line-height: 1.25;
  }

  h1 {
    font-size: 15px;
  }

  .bar {
    gap: 6px;
  }
}
</style>
