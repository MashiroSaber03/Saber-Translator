<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { onBeforeRouteLeave, onBeforeRouteUpdate, useRoute, useRouter } from 'vue-router'
import { getBookDetail } from '@/api/bookshelf'
import type { V2ContinuationTypesettingChapter } from '@/api/v2/continuation'
import { usePublicUserAccess } from '@/composables/usePublicUserAccess'
import { readWorkspaceMemory, writeWorkspaceMemory } from '@/composables/continuation/workspaceMemory'
import { useAuthStore } from '@/stores/authStore'
import ContinuationPanel from '@/components/insight/ContinuationPanel.vue'
import ProductEmptyState from '@/components/product/ProductEmptyState.vue'
import ProductThemeToggle from '@/components/product/ProductThemeToggle.vue'
import AppShell from '@/components/ui/AppShell.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import type { BookData } from '@/types'
import { showToast } from '@/utils/toast'

const props = defineProps<{ bookId: string }>()
const route = useRoute()
const router = useRouter()
const auth = useAuthStore()
const access = usePublicUserAccess()
const canTypeset = computed(() => access.featureAllowed('editMode') && access.featureAllowed('translation'))
const workspace = ref<InstanceType<typeof ContinuationPanel> | null>(null)
const book = ref<BookData | null>(null)
const bookError = ref('')
const failedCover = ref<string>()

const memoryKey = computed(() => `saber:continuation:${auth.user?.id ?? 'local'}:${props.bookId}`)
const positionKey = computed(() => `${memoryKey.value}:position`)
const rememberedPosition = computed(() => readWorkspaceMemory<{ stage?: string; page?: number }>(positionKey.value))
const stage = computed(() => typeof route.query.stage === 'string' ? route.query.stage : (rememberedPosition.value?.stage ?? ''))
const selectedPage = computed<number | undefined>({
  get: () => typeof route.query.page === 'string' ? Number(route.query.page) : rememberedPosition.value?.page,
  set: (page) => {
    void router.replace({ query: { ...route.query, page: page === undefined ? undefined : String(page) } })
  },
})

watch([() => route.query.stage, () => route.query.page], ([nextStage, nextPage]) => {
  if (route.name !== 'manga-continuation' || (nextStage === undefined && nextPage === undefined)) return
  writeWorkspaceMemory(positionKey.value, { stage: stage.value, page: selectedPage.value })
}, { immediate: true })

const returnLocation = computed(() => ({
  name: 'insight',
  query: props.bookId ? { book: props.bookId, tab: 'experimental' } : {},
}))

const saveBeforeNavigation = () => workspace.value?.persistDraft() ?? true
onBeforeRouteLeave(saveBeforeNavigation)
onBeforeRouteUpdate((to, from) => to.query.book === from.query.book || saveBeforeNavigation())

watch(() => props.bookId, async (bookId, _previous, onCleanup) => {
  book.value = null
  bookError.value = ''
  if (!bookId) return
  let active = true
  onCleanup(() => { active = false })
  try {
    const result = await getBookDetail(bookId)
    if (active) book.value = result
  } catch (error) {
    if (active) bookError.value = error instanceof Error ? error.message : '请从漫画分析重新打开这本书。'
  }
}, { immediate: true })

function selectStage(next: string, page?: number) {
  const nextPage = page ?? selectedPage.value
  const ordinal = nextPage === undefined ? undefined : String(nextPage)
  if (route.query.stage !== next || ordinal !== route.query.page) {
    void router.replace({ query: { ...route.query, stage: next, page: ordinal } })
  }
}

function prepareAnalysis(tab: 'overview' | 'timeline') {
  void router.push({ name: 'insight', query: { book: props.bookId, tab } })
}

function openTypesetting(chapter: V2ContinuationTypesettingChapter) {
  if (chapter.pendingDialoguePages?.length) {
    showToast(`第 ${chapter.pendingDialoguePages.join('、')} 页有对白待定位，可在「原文」查看。`, 'warning')
  }
  void router.push({
    name: 'translate',
    query: {
      book: chapter.bookId,
      chapter: chapter.chapterId,
      continuation: props.bookId,
      page: selectedPage.value,
      initialPageId: chapter.pageId ?? undefined,
    },
  })
}
</script>

<template>
  <AppShell class="manga-continuation-view" viewport-mode="immersive">
    <template #header>
      <header class="manga-continuation-view__header">
        <div class="manga-continuation-view__identity">
          <UiButton class="manga-continuation-view__back" variant="ghost" size="sm" @click="router.push(returnLocation)">
            <UiIcon name="arrow-left" :size="16" />
            <span>返回分析</span>
          </UiButton>
          <div class="manga-continuation-view__cover" aria-hidden="true">
            <UiIcon name="book-open" :size="18" />
            <img
              v-if="book?.cover && book.cover !== failedCover"
              :key="book.cover"
              :src="book.cover"
              alt=""
              @error="failedCover = book.cover"
            >
          </div>
          <div class="manga-continuation-view__name">
            <p>漫画续写</p>
            <h1 :title="book?.title">{{ book?.title || '续写工作台' }}</h1>
          </div>
        </div>
        <ProductThemeToggle class="manga-continuation-view__theme" />
      </header>
    </template>

    <ContinuationPanel
      v-if="book"
      :key="book.id"
      ref="workspace"
      :book-id="book.id"
      :stage="stage"
      :draft-storage-key="`${memoryKey}:preliminary`"
      :can-typeset="canTypeset"
      v-model:selected-page="selectedPage"
      @stage-change="selectStage"
      @prepare-analysis="prepareAnalysis"
      @open-typesetting="openTypesetting"
    />
    <ProductEmptyState
      v-else
      class="manga-continuation-view__state"
      :title="bookError ? '无法打开书籍' : (bookId ? '正在打开续写草稿' : '请选择要续写的漫画')"
      :description="bookError || (bookId ? undefined : '从漫画分析的「实验性功能」进入。')"
    />
  </AppShell>
</template>

<style scoped>
.manga-continuation-view {
  background: var(--color-surface-quiet);
}

.manga-continuation-view__header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  min-height: 63px;
  padding: 8px 132px 8px clamp(12px, 1.5vw, 24px);
  border-bottom: 1px solid var(--color-border-muted);
  background: var(--color-surface-base);
}

.manga-continuation-view__identity {
  display: flex;
  align-items: center;
  gap: 11px;
  min-width: 0;
}

.manga-continuation-view__back {
  flex: none;
  margin-inline-end: 2px;
}

.manga-continuation-view__cover {
  position: relative;
  display: grid;
  flex: 0 0 32px;
  place-items: center;
  width: 32px;
  height: 41px;
  overflow: hidden;
  border: 1px solid var(--color-border-muted);
  border-radius: 6px;
  background: var(--color-focus-brand-soft);
  color: var(--color-text-brand);
}

.manga-continuation-view__cover img {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.manga-continuation-view__name {
  min-width: 0;
}

.manga-continuation-view__name h1 {
  overflow: hidden;
  margin: 0;
  color: var(--color-text-heading);
  font-size: 1.17rem;
  font-weight: 720;
  line-height: 1.25;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.manga-continuation-view__name p {
  margin: 0 0 2px;
  color: var(--color-text-secondary);
  font-size: .74rem;
  line-height: 1.2;
}

.manga-continuation-view__state {
  margin: clamp(12px, 3vw, 36px);
}

@media (--breakpoint-sm-down) {
  .manga-continuation-view__header {
    min-height: 56px;
    padding-inline-end: 60px;
  }

  .manga-continuation-view__identity {
    gap: 8px;
  }

  .manga-continuation-view__cover {
    flex-basis: 27px;
    width: 27px;
    height: 35px;
  }

  .manga-continuation-view__theme {
    display: none;
  }
}
</style>
