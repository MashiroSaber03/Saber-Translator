<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import ProductSegmentedTabs from '@/components/product/ProductSegmentedTabs.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import UiProgressBar from '@/components/ui/UiProgressBar.vue'
import type { PageContent } from '@/api/continuation'
import { adoptedVersion, hasNewVersion, pageStatus, pageThumbnail } from './pagePresentation'
import ContinuationComposition from './ContinuationComposition.vue'

const props = defineProps<{
  pages: PageContent[]
  selected?: number
  imageSize: string
  mode: 'story' | 'storyboard' | 'delivery'
  totalPages: number
  drawerOpen: boolean
  loading?: boolean
}>()

const emit = defineEmits<{
  select: [ordinal: number]
  close: []
}>()

const list = ref<HTMLElement | null>(null)
const filter = ref('all')
const filters = [
  { id: 'all', label: '全部' },
  { id: 'pending', label: '待出图' },
  { id: 'review', label: '有新版' },
]
const visiblePages = computed(() => {
  if (props.mode === 'delivery') return props.pages
  if (filter.value === 'pending') return props.pages.filter(page => !page.image_url)
  if (filter.value === 'review') return props.pages.filter(hasNewVersion)
  return props.pages
})
const drawn = computed(() => props.pages.filter(page => page.image_url).length)

watch([() => props.selected, () => props.drawerOpen, visiblePages], () => {
  const viewport = list.value
  const selected = viewport?.querySelector('[aria-current="page"]')
  if (!viewport || !selected) return
  const bounds = viewport.getBoundingClientRect()
  const entry = selected.getBoundingClientRect()
  if (entry.top < bounds.top) viewport.scrollTop += entry.top - bounds.top
  else if (entry.bottom > bounds.bottom) viewport.scrollTop += entry.bottom - bounds.bottom
}, { flush: 'post' })
</script>

<template>
  <nav class="continuation-pages" aria-label="续写页面">
    <div class="continuation-pages__header">
      <div class="continuation-pages__heading">
        <h2>{{ mode === 'delivery' ? '出稿页面' : '页面列表' }}</h2>
        <span v-if="!loading && pages.length" class="continuation-pages__count">
          {{ mode === 'delivery' ? '已采用' : '已出图' }} <b>{{ drawn }} / {{ totalPages }}</b>
        </span>
        <UiIconButton
          class="continuation-pages__close"
          variant="plain"
          size="sm"
          label="关闭页面列表"
          @click="emit('close')"
        >
          <UiIcon name="x" :size="16" />
        </UiIconButton>
      </div>
      <UiProgressBar
        v-if="pages.length"
        class="continuation-pages__progress"
        :value="drawn"
        :max="totalPages"
        :label="mode === 'delivery' ? '已采用页数' : '已出图页数'"
        tone="brand"
      />
      <ProductSegmentedTabs
        v-if="pages.length && mode !== 'delivery'"
        v-model:active-tab="filter"
        class="continuation-pages__filters"
        :tabs="filters"
        aria-label="筛选续写页面"
      />
    </div>
    <div ref="list" class="continuation-pages__list">
      <UiButton
        v-for="page in visiblePages"
        :key="page.page_number"
        variant="toolbar"
        class="continuation-pages__item"
        :aria-current="mode !== 'story' && selected === page.page_number ? 'page' : undefined"
        @click="emit('select', page.page_number)"
      >
        <span class="continuation-pages__thumbnail" aria-hidden="true">
          <img v-if="pageThumbnail(page)" :src="pageThumbnail(page)" alt="" loading="lazy" decoding="async">
          <ContinuationComposition
            v-else-if="page.panels?.some(panel => panel.frame)"
            class="continuation-pages__sketch"
            :panels="page.panels"
            :size="imageSize"
            disabled
          />
          <UiIcon v-else name="image" :size="18" />
        </span>
        <span class="continuation-pages__item-details">
          <strong>
            第 {{ page.page_number }} 页
            <small v-if="page.image_versions.length > 1 && adoptedVersion(page)">已采用 v{{ adoptedVersion(page)?.version }}</small>
          </strong>
          <small class="continuation-pages__excerpt" v-if="page.story_text" :title="page.story_text">{{ page.story_text }}</small>
          <small class="continuation-pages__state" :data-tone="pageStatus(page).tone">{{ pageStatus(page).label }}</small>
        </span>
      </UiButton>
      <p v-if="!visiblePages.length" class="continuation-pages__empty">
        {{ loading ? '正在打开草稿…' : (pages.length ? '没有符合筛选的页面。' : '生成逐页分镜后，页面会列在这里。') }}
      </p>
    </div>
  </nav>
</template>

<style scoped>
.continuation-pages {
  display: flex;
  flex: 1 1 auto;
  flex-direction: column;
  min-height: 0;
  background: var(--color-surface-app);
}

.continuation-pages__header {
  flex: none;
  padding: 0 14px 10px;
}

.continuation-pages__heading {
  display: flex;
  align-items: center;
  gap: 6px;
  min-height: var(--continuation-pane-header-height);
  padding-inline: 2px;
}

.continuation-pages__heading h2 {
  margin: 0;
  color: var(--color-text-heading);
  font-size: .96rem;
  font-weight: 650;
}

.continuation-pages__count,
.continuation-pages__empty {
  color: var(--color-text-secondary);
  font-size: .78rem;
}

.continuation-pages__count {
  margin-inline-start: auto;
  white-space: nowrap;
}

.continuation-pages__count b {
  margin-inline-start: 2px;
  color: var(--color-text-heading);
  font-variant-numeric: tabular-nums;
}

.continuation-pages__progress {
  --ui-progress-bar-height: 3px;
  --ui-progress-bar-track: var(--color-border-muted);

  margin-block: -6px 11px;
}

.continuation-pages__item {
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  border: 1px solid transparent;
  border-radius: 8px;
  color: var(--color-text-default);
  text-align: start;
  cursor: pointer;
}

.continuation-pages__item:hover {
  background: var(--color-surface-interactive-hover);
}

.continuation-pages__item[aria-current] {
  border-color: var(--color-focus-brand-subtle);
  background: var(--color-focus-brand-soft);
}

.continuation-pages__filters {
  --product-segmented-tabs-background: var(--color-surface-neutral-muted);
  --product-segmented-tabs-tab-padding: 5px 6px;
  --product-segmented-tabs-tab-font-size: .75rem;
  --product-segmented-tabs-active-text: var(--color-text-brand);
}

.continuation-pages__list {
  display: grid;
  align-content: start;
  flex: 1 1 auto;
  gap: 4px;
  min-height: 0;
  padding: 1px 9px 12px 12px;
  overflow-y: auto;
  scrollbar-gutter: stable;
}

.continuation-pages__item {
  padding: 6px;
}

.continuation-pages__thumbnail {
  display: grid;
  flex: 0 0 43px;
  place-items: center;
  width: 43px;
  height: 56px;
  overflow: hidden;
  border: 1px solid var(--color-border-muted);
  border-radius: 5px;
  background: var(--color-surface-muted);
  color: var(--color-text-secondary);
}

.continuation-pages__thumbnail img {
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.continuation-pages__sketch {
  width: 100%;
  height: 100%;
  pointer-events: none;
  box-shadow: none;
}

.continuation-pages__item-details strong small {
  color: var(--color-text-secondary);
  font-weight: 400;
}

.continuation-pages__item-details {
  display: grid;
  gap: 2px;
  min-width: 0;
  font-size: .86rem;
}

.continuation-pages__item-details small {
  color: var(--color-text-secondary);
  font-size: .73rem;
}

.continuation-pages__excerpt {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.continuation-pages__state {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  justify-self: start;
}

.continuation-pages__state::before {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: currentcolor;
  content: '';
}

.continuation-pages__state[data-tone="success"]::before {
  background: var(--color-action-success);
}

.continuation-pages__state[data-tone="warning"]::before {
  background: var(--color-status-warning);
}

.continuation-pages__state[data-tone="primary"] {
  color: var(--color-text-brand);
}

.continuation-pages__state[data-tone="danger"] {
  color: var(--color-text-danger);
}

.continuation-pages__empty {
  margin: 8px 7px;
  line-height: 1.5;
}

.continuation-pages__close {
  display: none;
}

@media (--breakpoint-lg-down) {
  .continuation-pages__close {
    display: inline-flex;
  }

  .continuation-pages__heading {
    flex-wrap: wrap;
  }
}
</style>
