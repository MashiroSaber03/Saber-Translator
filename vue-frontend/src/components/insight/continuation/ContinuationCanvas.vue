<script setup lang="ts">
import { computed, ref, watch, watchEffect } from 'vue'
import ProductEmptyState from '@/components/product/ProductEmptyState.vue'
import ProductSegmentedTabs from '@/components/product/ProductSegmentedTabs.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import type { PageContent } from '@/api/continuation'
import type { V2ContinuationArtworkBox, V2ContinuationPanel } from '@/api/v2/continuation'
import ContinuationComposition from './ContinuationComposition.vue'
import { adoptedVersion, pageStatus, pageThumbnail, type ContinuationImageVersion } from './pagePresentation'

const props = defineProps<{
  pages: PageContent[]
  page?: PageContent
  candidate?: ContinuationImageVersion
  canAdopt: boolean
  selectingRegion?: boolean
  storyboard: boolean
  canEditComposition: boolean
  imageSize: string
}>()

const emit = defineEmits<{
  select: [ordinal: number]
  adopt: [version: number]
  'close-compare': []
  'panels-change': [panels: V2ContinuationPanel[]]
}>()

const overview = defineModel<boolean>('overview', { default: false })
const region = defineModel<V2ContinuationArtworkBox>('region')
const currentImage = ref<HTMLImageElement>()
const imageBounds = ref({ left: 0, top: 0, width: 0, height: 0 })
const draftRegion = ref<V2ContinuationArtworkBox>()
let selectionStart: [number, number] | undefined
let pointer: number | undefined
const actualSize = ref(false)
const mobilePreview = ref('candidate')
const mobilePreviews = [
  { id: 'current', label: '当前画面' },
  { id: 'candidate', label: '候选画面' },
]
const pageIndex = computed(() => props.pages.findIndex(page => page.page_number === props.page?.page_number))
const activeVersion = computed(() => props.page && adoptedVersion(props.page))
const compositionSelected = ref(false)
const hasComposition = computed(() => props.storyboard && Boolean(props.page?.panels?.length))
const showComposition = computed(() => hasComposition.value && !props.candidate && !props.selectingRegion
  && (compositionSelected.value || !props.page?.image_url))

watch(() => props.candidate?.version, () => { mobilePreview.value = 'candidate' })
watchEffect(onCleanup => {
  const image = currentImage.value
  if (!image || !props.selectingRegion) return
  const measure = () => {
    imageBounds.value = { left: image.offsetLeft, top: image.offsetTop, width: image.offsetWidth, height: image.offsetHeight }
  }
  const observer = new ResizeObserver(measure)
  observer.observe(image)
  measure()
  onCleanup(() => observer.disconnect())
})

const regionStyle = computed(() => {
  const box = draftRegion.value ?? region.value
  if (!box) return undefined
  const bounds = imageBounds.value
  return {
    left: `${bounds.left + bounds.width * box[0] / 1000}px`,
    top: `${bounds.top + bounds.height * box[1] / 1000}px`,
    width: `${bounds.width * (box[2] - box[0]) / 1000}px`,
    height: `${bounds.height * (box[3] - box[1]) / 1000}px`,
  }
})

function point(event: PointerEvent): [number, number] {
  const rect = (event.currentTarget as HTMLImageElement).getBoundingClientRect()
  const normalize = (value: number, extent: number) => Math.round(Math.min(1, Math.max(0, value / extent)) * 1000)
  return [normalize(event.clientX - rect.left, rect.width), normalize(event.clientY - rect.top, rect.height)]
}

function startSelection(event: PointerEvent) {
  if (!props.selectingRegion || event.button !== 0 || !event.isPrimary) return
  event.preventDefault()
  selectionStart = point(event)
  pointer = event.pointerId
  region.value = undefined
  const image = event.currentTarget as HTMLImageElement
  image.setPointerCapture(pointer)
}

function moveSelection(event: PointerEvent) {
  if (!selectionStart || pointer !== event.pointerId) return
  const [sx, sy] = selectionStart
  const [x, y] = point(event)
  draftRegion.value = [Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)]
}

function endSelection(event: PointerEvent) {
  if (pointer !== event.pointerId) return
  if (event.type === 'pointerup') {
    moveSelection(event)
    const box = draftRegion.value
    if (box && box[2] - box[0] >= 5 && box[3] - box[1] >= 5) region.value = box
  }
  selectionStart = undefined
  pointer = undefined
  draftRegion.value = undefined
}

function movePage(offset: number) {
  const next = props.pages[pageIndex.value + offset]
  if (next) emit('select', next.page_number)
}

function handleViewportKey(event: KeyboardEvent) {
  if (actualSize.value || event.target !== event.currentTarget) return
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
  event.preventDefault()
  movePage(event.key === 'ArrowLeft' ? -1 : 1)
}
</script>

<template>
  <section class="continuation-canvas" aria-label="续写画布">
    <header class="continuation-canvas__toolbar">
      <div class="continuation-canvas__page-controls">
        <UiIconButton label="上一页" variant="plain" size="sm" :disabled="pageIndex <= 0" @click="movePage(-1)">
          <UiIcon name="chevron-left" :size="17" />
        </UiIconButton>
        <div class="continuation-canvas__page-label">
          <strong>{{ overview ? '整章总览' : (page ? `第 ${page.page_number} 页` : '分镜画布') }}</strong>
          <small v-if="!overview && page && pages.length > 1">{{ pageIndex + 1 }} / {{ pages.length }}</small>
        </div>
        <UiIconButton
          label="下一页"
          variant="plain"
          size="sm"
          :disabled="pageIndex < 0 || pageIndex >= pages.length - 1"
          @click="movePage(1)"
        >
          <UiIcon name="chevron-right" :size="17" />
        </UiIconButton>
      </div>
      <div class="continuation-canvas__view-controls">
        <UiButton
          v-if="hasComposition && page?.image_url && !overview && !candidate && !selectingRegion"
          variant="ghost"
          size="xs"
          :aria-pressed="showComposition"
          @click="compositionSelected = !compositionSelected"
        >
          {{ showComposition ? '当前画面' : '构图草图' }}
        </UiButton>
        <UiButton
          v-if="page?.image_url && !showComposition && !overview && !selectingRegion"
          variant="ghost"
          size="xs"
          :aria-pressed="actualSize"
          @click="actualSize = !actualSize"
        >
          <UiIcon :name="actualSize ? 'maximize' : 'scan-line'" :size="14" />
          {{ actualSize ? '适合窗口' : '原始尺寸' }}
        </UiButton>
        <template v-if="candidate && !overview">
          <UiButton variant="primary" size="xs" :disabled="!canAdopt" @click="emit('adopt', candidate.version)">
            <UiIcon name="check" :size="14" />采用第 {{ candidate.version }} 版
          </UiButton>
          <UiIconButton label="结束对照" variant="plain" size="sm" @click="emit('close-compare')">
            <UiIcon name="x" :size="15" />
          </UiIconButton>
        </template>
        <UiButton
          v-else-if="pages.length && !selectingRegion"
          :variant="overview ? 'secondary' : 'ghost'"
          size="xs"
          :aria-pressed="overview"
          @click="overview = !overview"
        >
          <UiIcon :name="overview ? 'image' : 'columns'" :size="14" />
          {{ overview ? '返回当前页' : '整章总览' }}
        </UiButton>
      </div>
    </header>

    <ProductSegmentedTabs
      v-if="candidate && !overview"
      v-model:active-tab="mobilePreview"
      :tabs="mobilePreviews"
      aria-label="对照画面"
      class="continuation-canvas__comparison-switch"
    />

    <div v-if="overview && pages.length" class="continuation-canvas__overview">
      <UiButton
        v-for="entry in pages"
        :key="entry.page_number"
        variant="toolbar"
        class="continuation-canvas__overview-page"
        :aria-current="entry.page_number === page?.page_number ? 'page' : undefined"
        @click="emit('select', entry.page_number)"
      >
        <span class="continuation-canvas__overview-thumb">
          <img v-if="pageThumbnail(entry)" :src="pageThumbnail(entry)" alt="" loading="lazy" decoding="async">
          <UiIcon v-else name="image" :size="25" />
        </span>
        <span class="continuation-canvas__overview-caption">
          <strong>第 {{ entry.page_number }} 页</strong>
          <small>{{ pageStatus(entry).label }}</small>
        </span>
      </UiButton>
    </div>
    <div
      v-else-if="showComposition && page?.panels?.length"
      class="continuation-canvas__viewport continuation-canvas__viewport--composition"
      tabindex="0"
      aria-label="构图草图，可用左右方向键翻页"
      @keydown="handleViewportKey"
    >
      <figure>
        <ContinuationComposition
          :key="page.page_number"
          :panels="page.panels"
          :size="imageSize"
          :disabled="!canEditComposition"
          @change="emit('panels-change', $event)"
        />
      </figure>
      <div class="continuation-canvas__guide-caption">
        <span>{{ canEditComposition ? '拖动格线、人物或气泡调整构图' : '本页构图草图' }}</span>
        <slot name="empty-actions" />
      </div>
    </div>
    <div
      v-else-if="page?.image_url"
      class="continuation-canvas__viewport"
      :class="{ 'continuation-canvas__viewport--compare': candidate }"
      :data-preview="mobilePreview"
      tabindex="0"
      aria-label="页面预览，可用左右方向键翻页"
      @keydown="handleViewportKey"
    >
      <figure data-version="current">
        <figcaption v-if="candidate">
          <span>当前画面</span><strong>第 {{ activeVersion?.version }} 版</strong>
        </figcaption>
        <div class="continuation-canvas__sheet" :class="{ 'continuation-canvas__sheet--actual': actualSize && !selectingRegion }">
          <img
            ref="currentImage"
            :src="page.image_url"
            :alt="`第 ${page.page_number} 页当前画面`"
            :class="{ 'continuation-canvas__selection-target': selectingRegion }"
            decoding="async"
            draggable="false"
            @pointerdown="startSelection"
            @pointermove="moveSelection"
            @pointerup="endSelection"
            @pointercancel="endSelection"
            @lostpointercapture="endSelection"
          >
          <div v-if="selectingRegion && regionStyle" class="continuation-canvas__selection" :style="regionStyle" />
        </div>
      </figure>
      <figure v-if="candidate" data-version="candidate">
        <figcaption>
          <span>候选画面</span><strong>第 {{ candidate.version }} 版</strong>
        </figcaption>
        <div class="continuation-canvas__sheet" :class="{ 'continuation-canvas__sheet--actual': actualSize }">
          <img :src="candidate.assetUrl" :alt="`第 ${candidate.version} 版画面`" decoding="async">
        </div>
      </figure>
    </div>
    <ProductEmptyState
      v-else
      class="continuation-canvas__empty"
      icon-name="image"
      variant="inverse"
      :title="page ? '本页还没有画面' : '还没有逐页分镜'"
      :description="page ? '生成的画面和候选版本会显示在这里。' : '先生成逐页分镜，再选择页面出图。'"
    >
      <template #actions><slot name="empty-actions" /></template>
    </ProductEmptyState>
  </section>
</template>

<style scoped>
.continuation-canvas {
  --continuation-canvas-readout: color-mix(in srgb, var(--color-text-inverse) 77%, transparent);

  display: flex;
  flex: 1 1 auto;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  background:
    radial-gradient(ellipse at 50% 0%, var(--color-overlay-inverse-subtle), transparent 75%),
    radial-gradient(var(--color-overlay-inverse-subtle) 1px, transparent 1px) 0 0 / 19px 19px,
    var(--color-surface-inverse-canvas);
}

.continuation-canvas__toolbar,
.continuation-canvas__page-controls,
.continuation-canvas__view-controls {
  display: flex;
  align-items: center;
  gap: 6px;
}

.continuation-canvas__toolbar {
  flex-wrap: wrap;
  justify-content: space-between;
  min-height: var(--continuation-pane-header-height);
  padding: 6px 14px;
  border-bottom: 1px solid var(--color-border-muted);
  background: var(--color-surface-base);
}

.continuation-canvas__page-label {
  display: flex;
  align-items: baseline;
  gap: 9px;
}

.continuation-canvas__page-label strong {
  color: var(--color-text-heading);
  font-size: .93rem;
}

.continuation-canvas__page-label small {
  color: var(--color-text-secondary);
  font-size: .75rem;
  font-variant-numeric: tabular-nums;
}

.continuation-canvas__comparison-switch {
  display: none;
}

.continuation-canvas__viewport {
  --continuation-caption-height: 0px;

  display: grid;
  flex: 1 1 auto;
  grid-template-columns: minmax(0, 1fr);
  grid-template-rows: minmax(0, 1fr);
  gap: 12px;
  min-height: 0;
  padding: clamp(12px, 2vw, 26px);
}

.continuation-canvas__viewport--compare {
  --continuation-caption-height: 39px;

  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: clamp(8px, 1.6vw, 24px);
}

.continuation-canvas__viewport--composition {
  grid-template-rows: minmax(0, 1fr) auto;
}

.continuation-canvas__guide-caption {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  color: var(--continuation-canvas-readout);
  font-size: .77rem;
}

.continuation-canvas__viewport:focus-visible {
  outline: 2px solid var(--color-action-primary);
  outline-offset: -3px;
}

.continuation-canvas__viewport figure {
  display: flex;
  flex-direction: column;
  justify-content: center;
  min-width: 0;
  min-height: 0;
  margin: 0;
  container-type: size;
}

.continuation-canvas__viewport figcaption {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: var(--continuation-caption-height);
  gap: 8px;
  padding: 0 0 12px;
  color: var(--continuation-canvas-readout);
  font-size: .77rem;
}

.continuation-canvas__viewport figcaption strong {
  padding: 3px 7px;
  border: 1px solid var(--color-overlay-inverse-soft);
  border-radius: 4px;
  background: var(--color-overlay-inverse-subtle);
  color: var(--color-text-inverse);
  font-weight: 600;
}

.continuation-canvas__sheet {
  position: relative;
  width: 100%;
  min-height: 0;
}

.continuation-canvas__selection-target {
  cursor: crosshair;
  touch-action: none;
}

.continuation-canvas__selection {
  position: absolute;
  box-sizing: border-box;
  border: 2px solid var(--color-action-primary);
  background: color-mix(in srgb, var(--color-action-primary) 20%, transparent);
  pointer-events: none;
}

.continuation-canvas__sheet img {
  display: block;
  max-width: 100%;
  max-height: calc(100cqh - var(--continuation-caption-height));
  margin-inline: auto;
  border-radius: 1px;
  background: var(--color-text-inverse);
  box-shadow: 0 9px 28px var(--color-overlay-scrim);
  object-fit: contain;
}

.continuation-canvas__sheet--actual {
  flex: 1 1 auto;
  overflow: auto;
}

.continuation-canvas__sheet--actual img {
  max-width: none;
  max-height: none;
}

.continuation-canvas__overview {
  display: grid;
  flex: 1 1 auto;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 142px), 1fr));
  align-content: start;
  gap: 14px;
  min-height: 0;
  overflow-y: auto;
  padding: clamp(12px, 2vw, 24px);
}

.continuation-canvas__overview-page {
  display: grid;
  gap: 8px;
  min-width: 0;
  padding: 8px;
  border: 1px solid var(--color-overlay-inverse-soft);
  border-radius: 8px;
  background: var(--color-overlay-inverse-subtle);
  color: var(--color-text-inverse);
  text-align: start;
  cursor: pointer;
}

.continuation-canvas__overview-page:hover,
.continuation-canvas__overview-page[aria-current] {
  border-color: var(--color-action-primary-soft);
  background: var(--color-overlay-inverse-raised);
}

.continuation-canvas__overview-thumb {
  display: grid;
  place-items: center;
  aspect-ratio: 2 / 3;
  overflow: hidden;
  border-radius: 3px;
  background: var(--color-surface-inverse-canvas);
  color: var(--continuation-canvas-readout);
}

.continuation-canvas__overview-thumb img {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
}

.continuation-canvas__overview-caption {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 4px;
  padding: 1px 2px;
  font-size: .8rem;
}

.continuation-canvas__overview-caption small {
  color: var(--continuation-canvas-readout);
  font-size: .73rem;
}

.continuation-canvas__empty {
  --product-empty-state-padding: 20px;

  flex: 1 1 auto;
  min-height: 0;
}

@media (--breakpoint-sm-down) {
  .continuation-canvas__toolbar {
    gap: 3px 5px;
    min-height: 44px;
    padding: 4px 8px;
  }

  .continuation-canvas__page-controls,
  .continuation-canvas__view-controls {
    gap: 2px;
  }

  .continuation-canvas__page-label small {
    display: none;
  }

  .continuation-canvas__comparison-switch {
    --product-segmented-tabs-tab-padding: 4px 7px;
    --product-segmented-tabs-tab-font-size: .76rem;

    display: flex;
    flex: none;
    align-self: center;
    margin-top: 10px;
  }

  .continuation-canvas__viewport--compare {
    grid-template-columns: minmax(0, 1fr);
  }

  .continuation-canvas__viewport--compare[data-preview="current"] figure[data-version="candidate"],
  .continuation-canvas__viewport--compare[data-preview="candidate"] figure[data-version="current"] {
    display: none;
  }
}
</style>
