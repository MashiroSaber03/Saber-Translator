<script setup lang="ts">
import type { LayerStyleSelection } from '@/api/v2/content'
import { computed, ref, watch } from 'vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import type { BubbleColorField, BubbleCoords, BubbleState } from '@/types/bubble'
import type { ImageData } from '@/types/image'
import type { BrushMode } from '@/composables/useBrush'
import { showToast } from '@/utils/toast'
import type { MaskOverlay } from '@/utils/maskPreview'
import BubbleEditor from './BubbleEditor.vue'
import BubbleOverlay from './BubbleOverlay.vue'
import { buildDrawingRectStyle } from './bubbleOverlayGeometry'
import type { TextStyleTemplate } from './textStyleClipboard'
import type { FontStyleSnapshot, RunStylePatch } from './richTextDocument'

type ViewMode = 'dual' | 'original' | 'translated'
type LayoutMode = 'horizontal' | 'vertical'
type ViewportName = 'original' | 'translated'

const props = defineProps<{
  viewMode: ViewMode
  fontMatchActive?: boolean
  layoutMode: LayoutMode
  currentImage: ImageData | null | undefined
  bubbles: BubbleState[]
  selectedBubble: BubbleState | null | undefined
  selectedBubbleIndex: number
  selectedIndices: number[]
  bubbleNumbers?: number[]
  readingOrderPicked?: number
  scale: number
  originalScale: number
  isDrawingMode: boolean
  brushMode: BrushMode
  currentImageWidth: number
  currentImageHeight: number
  currentDrawingRect: [number, number, number, number] | null
  originalTransformStyle: Record<string, string>
  translatedTransformStyle: Record<string, string>
  isOcrLoading: boolean
  isTranslateLoading: boolean
  isBusy: boolean
  isPickingColor?: boolean
  maskOverlay?: MaskOverlay | null
  maskMode?: boolean
  showCleanPreview?: boolean
  originalTextOpacity?: number
  translatedTextOpacity?: number
}>()

const drawingRectStyle = computed(() => buildDrawingRectStyle(props.currentDrawingRect))
const selectedBubbles = computed(() =>
  props.selectedIndices.flatMap(index => props.bubbles[index] ?? []))
const originalTextLoaded = ref(false)
const translatedTextLoaded = ref(false)
const textPreviewFailed = ref(false)
const textPreviewAttempt = ref(0)
const canSplitText = computed(() => !!props.currentImage?.translatedAssetUrl && !!props.currentImage?.cleanAssetUrl)
const originalTextOverlayUrl = computed(() => {
  const image = props.currentImage
  if (props.viewMode === 'original' || !image?.sourceAssetUrl || image.documentRevision === undefined) return ''
  const showingTranslation = !!image.translatedAssetUrl && !(props.showCleanPreview && image.cleanAssetUrl)
  if (showingTranslation && image.renderedRevision !== image.documentRevision) return ''
  const protectTranslation = showingTranslation && !canSplitText.value
  return `/api/v2/pages/${encodeURIComponent(image.id)}/original-text-overlay`
    + `?revision=${image.documentRevision}&protectTranslation=${protectTranslation}`
})
const translatedTextOverlayUrl = computed(() => {
  const image = props.currentImage
  if (props.viewMode === 'original' || !canSplitText.value || !image
    || image.documentRevision === undefined || image.renderedRevision !== image.documentRevision) return ''
  return `/api/v2/pages/${encodeURIComponent(image.id)}/translated-text-overlay?revision=${image.documentRevision}`
})
watch(originalTextOverlayUrl, () => { originalTextLoaded.value = false; textPreviewFailed.value = false })
watch(translatedTextOverlayUrl, () => { translatedTextLoaded.value = false; textPreviewFailed.value = false })

function onOriginalTextLoad(event: Event): void {
  const url = (event.target as HTMLImageElement).getAttribute('src')
  if (url === originalTextOverlayUrl.value) originalTextLoaded.value = true
}

function onOriginalTextError(event: Event): void {
  if ((event.target as HTMLImageElement).getAttribute('src') !== originalTextOverlayUrl.value) return
  originalTextLoaded.value = false
  textPreviewFailed.value = true
  showToast('原文预览加载失败，可将透明度归零后重试', 'error')
}

function onTranslatedTextLoad(event: Event): void {
  if ((event.target as HTMLImageElement).getAttribute('src') === translatedTextOverlayUrl.value)
    translatedTextLoaded.value = true
}

function onTranslatedTextError(event: Event): void {
  if ((event.target as HTMLImageElement).getAttribute('src') !== translatedTextOverlayUrl.value) return
  translatedTextLoaded.value = false
  textPreviewFailed.value = true
  showToast('译文预览加载失败，请点击图片标题栏重试', 'error')
}

function retryTextPreview(): void {
  originalTextLoaded.value = translatedTextLoaded.value = textPreviewFailed.value = false
  textPreviewAttempt.value += 1
}

const processedImageUrl = computed(
  () => (props.showCleanPreview || (translatedTextLoaded.value && !props.isPickingColor)
    ? props.currentImage?.cleanAssetUrl : null)
    || props.currentImage?.translatedAssetUrl
    || props.currentImage?.cleanAssetUrl
    || props.currentImage?.sourceAssetUrl
    || '',
)

const processedImageLabel = computed(() =>
  props.showCleanPreview && props.currentImage?.cleanAssetUrl
    ? '修复图 (无译文)'
    : props.currentImage?.translatedAssetUrl
      ? '翻译图 (中文)'
      : props.currentImage?.cleanAssetUrl
        ? '消字图'
        : '结果图',
)

const emit = defineEmits<{
  wheelPanel: [event: WheelEvent, viewport: ViewportName]
  mouseDownPanel: [event: MouseEvent, viewport: ViewportName]
  imageLoad: [viewport: ViewportName]
  fitToScreen: []
  startDividerDrag: [event: MouseEvent]
  startPanelResize: [event: MouseEvent]
  bubbleSelect: [index: number]
  bubbleMultiSelect: [index: number]
  bubbleDragEnd: [index: number, newCoords: BubbleCoords]
  bubbleResizeEnd: [index: number, newCoords: BubbleCoords]
  bubbleRotateEnd: [index: number, angle: number]
  bubbleUpdate: [updates: Partial<BubbleState>]
  formatText: [style: RunStylePatch, reset?: boolean]
  restoreFonts: [originals: FontStyleSnapshot[]]
  openFontMatchingSettings: []
  fitText: []
  moveText: [dx: number, dy: number]
  applyStyle: [scope: 'selected' | 'page', template?: TextStyleTemplate]
  applyLayerStyle: [selection: LayerStyleSelection]
  openStyleImitation: []
  ocrRecognize: [index: number]
  reTranslate: [index: number]
  pickColor: [field: BubbleColorField]
}>()

const originalViewportRef = ref<HTMLElement | null>(null)
const originalWrapperRef = ref<HTMLElement | null>(null)
const originalImageRef = ref<HTMLImageElement | null>(null)
const originalPanelRef = ref<HTMLElement | null>(null)
const translatedViewportRef = ref<HTMLElement | null>(null)
const translatedWrapperRef = ref<HTMLElement | null>(null)
const translatedImageRef = ref<HTMLImageElement | null>(null)
const translatedPanelRef = ref<HTMLElement | null>(null)
const editPanelRef = ref<HTMLElement | null>(null)
const bubbleEditorRef = ref<InstanceType<typeof BubbleEditor>>()
const originalPanelCollapsed = ref(false)
const translatedPanelCollapsed = ref(false)
const originalMaskRef = ref<HTMLCanvasElement | null>(null)
const translatedMaskRef = ref<HTMLCanvasElement | null>(null)

watch([() => props.maskOverlay, originalMaskRef, translatedMaskRef], ([overlay]) => {
  if (!overlay) return
  for (const canvas of [originalMaskRef.value, translatedMaskRef.value]) {
    if (!canvas) continue
    const source = overlay.canvas
    if (canvas.width !== source.width) canvas.width = source.width
    if (canvas.height !== source.height) canvas.height = source.height
    const context = canvas.getContext('2d')
    if (context) {
      context.globalCompositeOperation = 'copy'
      context.drawImage(source, 0, 0)
    }
  }
}, { flush: 'post' })

defineExpose({
  focusText: () => bubbleEditorRef.value?.focusText(),
  applyPickedColor: (field: string, value: string) => bubbleEditorRef.value?.applyPickedColor(field, value) ?? false,
  originalViewportRef,
  originalWrapperRef,
  originalImageRef,
  originalPanelRef,
  translatedViewportRef,
  translatedWrapperRef,
  translatedImageRef,
  translatedPanelRef,
  translatedPanelCollapsed,
  editPanelRef,
})
</script>

<template>
  <div
    class="edit-image-comparison"
    :class="[
      `edit-image-comparison--layout-${layoutMode}`,
      { 'edit-image-comparison--drawing': isDrawingMode },
      { 'edit-image-comparison--brush-active': !!brushMode },
      { 'edit-image-comparison--color-picking': isPickingColor },
    ]"
    :data-brush-mode="brushMode || undefined"
  >
    <div class="edit-image-comparison__canvas-region">
      <div
        ref="originalPanelRef"
        v-show="viewMode !== 'translated'"
        class="edit-image-comparison__image-panel edit-image-comparison__image-panel--original"
        :class="{ 'edit-image-comparison__image-panel--collapsed': viewMode === 'translated' || originalPanelCollapsed }"
      >
        <div class="edit-image-comparison__panel-header">
          <span class="edit-image-comparison__panel-title">
            <span class="edit-image-comparison__panel-title-icon" aria-hidden="true">📖</span>
            <span>原图 (日文)</span>
          </span>
          <UiIconButton
            class="edit-image-comparison__panel-toggle"
            :label="originalPanelCollapsed ? '展开原图面板' : '折叠原图面板'"
            title="折叠/展开"
            variant="inverse"
            size="xs"
            @click="originalPanelCollapsed = !originalPanelCollapsed"
          >
            <UiIcon :name="originalPanelCollapsed ? 'plus' : 'minus'" size="14" />
          </UiIconButton>
        </div>
        <div
          ref="originalViewportRef"
          class="edit-image-comparison__viewport"
          @wheel.prevent="emit('wheelPanel', $event, 'original')"
          @mousedown="emit('mouseDownPanel', $event, 'original')"
          @dblclick="emit('fitToScreen')"
        >
          <div
            ref="originalWrapperRef"
            class="edit-image-comparison__canvas-wrapper"
            :style="originalTransformStyle"
          >
            <img
              v-if="currentImage?.sourceAssetUrl"
              ref="originalImageRef"
              class="edit-image-comparison__image"
              :src="currentImage.sourceAssetUrl"
              alt="原图"
              @load="emit('imageLoad', 'original')"
            >
            <canvas v-if="maskOverlay && !isPickingColor" ref="originalMaskRef" class="edit-image-comparison__mask" aria-label="原图修复范围覆盖层" />
            <BubbleOverlay
              v-if="currentImage?.sourceAssetUrl"
              v-show="!isPickingColor && !maskMode"
              :bubbles="bubbles"
              :selected-index="selectedBubbleIndex"
              :bubble-numbers="bubbleNumbers"
              :reading-order-picked="readingOrderPicked"
              :selected-indices="selectedIndices"
              :scale="originalScale"
              :disabled="isBusy || isPickingColor"
              :is-brush-mode="!!brushMode"
              :image-width="currentImageWidth"
              :image-height="currentImageHeight"
              @select="emit('bubbleSelect', $event)"
              @multi-select="emit('bubbleMultiSelect', $event)"
              @drag-end="(index, newCoords) => emit('bubbleDragEnd', index, newCoords)"
              @resize-end="(index, newCoords) => emit('bubbleResizeEnd', index, newCoords)"
              @rotate-end="(index, angle) => emit('bubbleRotateEnd', index, angle)"
            />
            <div
              v-if="currentDrawingRect && !isPickingColor"
              class="edit-image-comparison__drawing-rect"
              :style="drawingRectStyle"
            ></div>
          </div>
        </div>
      </div>

      <div
        v-if="viewMode === 'dual'"
        class="edit-image-comparison__divider"
        :class="{ 'edit-image-comparison__divider--vertical': layoutMode === 'vertical' }"
        @mousedown="emit('startDividerDrag', $event)"
      >
        <span class="edit-image-comparison__divider-handle">⋮</span>
      </div>

      <div
        ref="translatedPanelRef"
        v-show="viewMode !== 'original'"
        class="edit-image-comparison__image-panel edit-image-comparison__image-panel--translated"
        :class="{ 'edit-image-comparison__image-panel--collapsed': viewMode === 'original' || translatedPanelCollapsed }"
      >
        <div class="edit-image-comparison__panel-header">
          <span class="edit-image-comparison__panel-title">
            <span class="edit-image-comparison__panel-title-icon" aria-hidden="true">📝</span>
            <span>{{ processedImageLabel }}</span>
          </span>
          <UiIconButton
            v-if="textPreviewFailed"
            label="重新加载文字预览"
            title="重新加载文字预览"
            variant="inverse"
            size="xs"
            @click="retryTextPreview"
          >
            <UiIcon name="refresh" size="14" />
          </UiIconButton>
          <UiIconButton
            class="edit-image-comparison__panel-toggle"
            :label="translatedPanelCollapsed ? '展开翻译图面板' : '折叠翻译图面板'"
            title="折叠/展开"
            variant="inverse"
            size="xs"
            @click="translatedPanelCollapsed = !translatedPanelCollapsed"
          >
            <UiIcon :name="translatedPanelCollapsed ? 'plus' : 'minus'" size="14" />
          </UiIconButton>
        </div>
        <div
          ref="translatedViewportRef"
          class="edit-image-comparison__viewport"
          @wheel.prevent="emit('wheelPanel', $event, 'translated')"
          @mousedown="emit('mouseDownPanel', $event, 'translated')"
          @dblclick="emit('fitToScreen')"
        >
          <div
            ref="translatedWrapperRef"
            class="edit-image-comparison__canvas-wrapper"
            :style="translatedTransformStyle"
          >
            <img
              v-if="processedImageUrl"
              ref="translatedImageRef"
              class="edit-image-comparison__image"
              :src="processedImageUrl"
              :width="currentImageWidth || undefined"
              :height="currentImageHeight || undefined"
              :alt="processedImageLabel"
              @load="emit('imageLoad', 'translated')"
            >
            <img
              v-if="originalTextOverlayUrl && ((originalTextOpacity ?? 0) > 0 || originalTextLoaded)"
              v-show="(originalTextOpacity ?? 0) > 0 && originalTextLoaded && !isPickingColor && (!canSplitText || showCleanPreview || translatedTextLoaded)"
              :key="`${originalTextOverlayUrl}:${textPreviewAttempt}`"
              class="edit-image-comparison__source-overlay"
              :src="originalTextOverlayUrl"
              :style="{ opacity: (originalTextOpacity ?? 0) / 100 }"
              alt=""
              aria-hidden="true"
              draggable="false"
              @load="onOriginalTextLoad"
              @error="onOriginalTextError"
            >
            <img
              v-if="translatedTextOverlayUrl && ((!showCleanPreview && ((originalTextOpacity ?? 0) > 0 || (translatedTextOpacity ?? 100) < 100)) || translatedTextLoaded)"
              v-show="translatedTextLoaded && !showCleanPreview && !isPickingColor"
              :key="`${translatedTextOverlayUrl}:${textPreviewAttempt}`"
              class="edit-image-comparison__translated-overlay"
              :src="translatedTextOverlayUrl"
              :style="{ opacity: (translatedTextOpacity ?? 100) / 100 }"
              alt=""
              aria-hidden="true"
              draggable="false"
              @load="onTranslatedTextLoad"
              @error="onTranslatedTextError"
            >
            <canvas v-if="maskOverlay && !isPickingColor" ref="translatedMaskRef" class="edit-image-comparison__mask" aria-label="结果图修复范围覆盖层" />
            <BubbleOverlay
              v-if="processedImageUrl"
              v-show="!isPickingColor && !maskMode"
              :bubbles="bubbles"
              :selected-index="selectedBubbleIndex"
              :bubble-numbers="bubbleNumbers"
              :reading-order-picked="readingOrderPicked"
              :selected-indices="selectedIndices"
              :scale="scale"
              :disabled="isBusy || isPickingColor"
              :is-brush-mode="!!brushMode"
              :image-width="currentImageWidth"
              :image-height="currentImageHeight"
              @select="emit('bubbleSelect', $event)"
              @multi-select="emit('bubbleMultiSelect', $event)"
              @drag-end="(index, newCoords) => emit('bubbleDragEnd', index, newCoords)"
              @resize-end="(index, newCoords) => emit('bubbleResizeEnd', index, newCoords)"
              @rotate-end="(index, angle) => emit('bubbleRotateEnd', index, angle)"
            />
            <div
              v-if="currentDrawingRect && !isPickingColor"
              class="edit-image-comparison__drawing-rect edit-image-comparison__drawing-rect--translated"
              :style="drawingRectStyle"
            ></div>
          </div>
        </div>
      </div>
    </div>

    <div ref="editPanelRef" class="edit-image-comparison__editor-panel">
      <slot name="editor-header" />
      <div
        class="edit-image-comparison__editor-resize-handle edit-image-comparison__editor-resize-handle--vertical"
        @mousedown="emit('startPanelResize', $event)"
      >
        ⋮⋮⋮
      </div>
      <slot name="editor">
        <BubbleEditor
          ref="bubbleEditorRef"
          :bubble="selectedBubble ?? null"
          :bubble-index="selectedBubbleIndex"
          :is-ocr-loading="isOcrLoading"
          :is-translate-loading="isTranslateLoading"
          :disabled="isBusy"
          :font-match-active="fontMatchActive"
          @update="emit('bubbleUpdate', $event)"
          :selected-count="selectedIndices.length || 1"
          :selected-bubbles="selectedBubbles"
          @format-text="(style, reset) => emit('formatText', style, reset)"
          @restore-fonts="emit('restoreFonts', $event)"
          @open-font-matching-settings="emit('openFontMatchingSettings')"
          @fit-text="emit('fitText')"
          @move-text="(dx, dy) => emit('moveText', dx, dy)"
          @apply-style="(scope, template) => emit('applyStyle', scope, template)"
          @apply-layer-style="emit('applyLayerStyle', $event)"
          @open-style-imitation="emit('openStyleImitation')"
          @ocr-recognize="emit('ocrRecognize', $event)"
          @re-translate="emit('reTranslate', $event)"
          @pick-color="emit('pickColor', $event)"
        />
      </slot>
    </div>
  </div>
</template>

<style scoped>
.edit-image-comparison__mask { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: var(--z-canvas); }

.edit-image-comparison__source-overlay,
.edit-image-comparison__translated-overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}

.edit-image-comparison {
  --edit-image-comparison-panel-background: var(--color-surface-inverse-panel);
  --edit-image-comparison-panel-header-background: var(--color-overlay-scrim-subtle);
  --edit-image-comparison-panel-divider-border: var(--color-overlay-inverse-subtle);
  --edit-image-comparison-original-title-text: var(--color-status-error-bright);
  --edit-image-comparison-translated-title-text: var(--color-action-success-bright);
  --edit-image-comparison-viewport-background: var(--color-surface-inverse-canvas);
  --edit-image-comparison-divider-background: var(--color-surface-inverse-depth);
  --edit-image-comparison-divider-handle-text: var(--color-text-muted);
  --edit-image-comparison-drawing-rect-border: var(--color-status-info-bright);
  --edit-image-comparison-drawing-rect-background: color-mix(in srgb, var(--color-status-info-bright) 10%, transparent);
  --edit-image-comparison-repair-mode-background: color-mix(in srgb, var(--color-status-success) 5%, transparent);
  --edit-image-comparison-restore-mode-background: color-mix(in srgb, var(--color-status-info) 5%, transparent);

  display: flex;
  flex: 1;
  flex-direction: row;
  gap: 0;
  min-height: 0;
  transition: flex-direction 0.3s ease;
}

.edit-image-comparison__canvas-region {
  display: flex;
  flex: 1 1 auto;
  gap: 0;
  min-width: 0;
  min-height: 0;
  overflow: hidden;
  padding: 8px;
}

.edit-image-comparison__image-panel {
  display: flex;
  flex: var(--panel-flex, 1) 1 0;
  flex-direction: column;
  min-width: 150px;
  overflow: hidden;
  border-radius: 8px;
  background: var(--edit-image-comparison-panel-background);
  transition: flex 0.3s ease;
}

.edit-image-comparison__image-panel--collapsed {
  flex: 0 0 40px;
  min-width: 40px;
  min-height: 40px;
}

.edit-image-comparison__panel-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 12px;
  border-bottom: 1px solid var(--edit-image-comparison-panel-divider-border);
  background: var(--edit-image-comparison-panel-header-background);
}

.edit-image-comparison__panel-title {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--color-text-inverse);
  font-size: 13px;
  font-weight: 500;
}

.edit-image-comparison__panel-title-icon {
  font-size: 14px;
  line-height: 1;
}

.edit-image-comparison__image-panel--original .edit-image-comparison__panel-title {
  color: var(--edit-image-comparison-original-title-text);
}

.edit-image-comparison__image-panel--translated .edit-image-comparison__panel-title {
  color: var(--edit-image-comparison-translated-title-text);
}

.edit-image-comparison__panel-toggle {
  --ui-button-icon-width: 24px;
  --ui-button-icon-height: 24px;

  color: var(--color-text-inverse);
}

@media (--breakpoint-md-up) {
  .edit-image-comparison--layout-horizontal .edit-image-comparison__image-panel--collapsed .edit-image-comparison__panel-header {
    align-items: flex-start;
  }

  .edit-image-comparison--layout-horizontal .edit-image-comparison__image-panel--collapsed .edit-image-comparison__panel-title {
    display: block;
    flex: 0 0 13px;
    width: 13px;
    min-width: 13px;
    line-height: 1.45;
    white-space: normal;
    word-break: break-all;
  }

  .edit-image-comparison--layout-horizontal .edit-image-comparison__image-panel--collapsed .edit-image-comparison__panel-title-icon {
    display: block;
    margin-bottom: 2px;
  }
}

.edit-image-comparison__viewport {
  position: relative;
  flex: 1;
  overflow: hidden;
  background-color: var(--edit-image-comparison-viewport-background);
  cursor: grab;
}

.edit-image-comparison__viewport:active {
  cursor: grabbing;
}

.edit-image-comparison--color-picking .edit-image-comparison__viewport {
  cursor: crosshair;
}

.edit-image-comparison__viewport:focus {
  outline: 2px solid var(--color-border-accent);
  outline-offset: -2px;
}

.edit-image-comparison__canvas-wrapper {
  position: absolute;
  top: 0;
  left: 0;
  transform-origin: 0 0;
  will-change: transform;
}

.edit-image-comparison__image,
.edit-image-comparison__source-overlay,
.edit-image-comparison__translated-overlay {
  display: block;
  max-width: none;
  image-rendering: inherit;
  pointer-events: none;
  user-select: none;
  -webkit-user-drag: none;
}

.edit-image-comparison__divider {
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  width: 8px;
  background: var(--edit-image-comparison-divider-background);
  cursor: col-resize;
  transition: background 0.2s;
}

.edit-image-comparison__divider:hover {
  background: var(--color-surface-accent);
}

.edit-image-comparison__divider-handle {
  color: var(--edit-image-comparison-divider-handle-text);
  font-size: 12px;
  writing-mode: vertical-lr;
  user-select: none;
}

.edit-image-comparison__divider:hover .edit-image-comparison__divider-handle {
  color: var(--color-text-inverse);
}

.edit-image-comparison__divider--vertical {
  width: 100%;
  height: 8px;
  cursor: ns-resize;
}

.edit-image-comparison__divider--vertical .edit-image-comparison__divider-handle {
  writing-mode: horizontal-tb;
}

.edit-image-comparison__editor-panel {
  flex-direction: column;
  display: flex;
  flex: 0 0 420px;
  position: relative;
  padding-left: 10px;
  min-width: 340px;
  min-height: 0;
  max-width: 65%;
  overflow: hidden;
  border-left: 1px solid var(--color-border-muted);
  background: var(--color-surface-card);
  transition: flex 0.3s ease, max-height 0.3s ease, border 0.3s ease;
}

.edit-image-comparison__editor-resize-handle {
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  background: var(--color-surface-app);
  color: var(--color-text-muted);
  font-size: 10px;
  letter-spacing: 0;
  transition: background 0.2s;
}

.edit-image-comparison__editor-resize-handle--vertical {
  position: absolute;
  inset: 0 auto 0 0;
  width: 10px;
  cursor: ew-resize;
  writing-mode: vertical-rl;
}

.edit-image-comparison__editor-resize-handle:hover {
  background: var(--color-surface-accent);
  color: var(--color-text-inverse);
}

.edit-image-comparison--drawing .edit-image-comparison__viewport,
.edit-image-comparison--drawing .edit-image-comparison__canvas-wrapper {
  cursor: crosshair;
}

.edit-image-comparison__drawing-rect {
  position: absolute;
  z-index: var(--z-local-popover);
  border: 2px dashed var(--edit-image-comparison-drawing-rect-border);
  background: var(--edit-image-comparison-drawing-rect-background);
  pointer-events: none;
}

.edit-image-comparison--brush-active .edit-image-comparison__viewport {
  cursor: none;
}

.edit-image-comparison--brush-active[data-brush-mode="repair"] .edit-image-comparison__viewport {
  background: var(--edit-image-comparison-repair-mode-background);
}

.edit-image-comparison--brush-active[data-brush-mode="restore"] .edit-image-comparison__viewport {
  background: var(--edit-image-comparison-restore-mode-background);
}

.edit-image-comparison--brush-active .edit-image-comparison__canvas-wrapper {
  pointer-events: auto;
}

.edit-image-comparison__image-panel--collapsed .edit-image-comparison__viewport {
  display: none;
}

.edit-image-comparison--layout-vertical {
  flex-direction: column;
}

.edit-image-comparison--layout-vertical .edit-image-comparison__canvas-region {
  flex-direction: column;
}

.edit-image-comparison--layout-vertical .edit-image-comparison__image-panel:not(.edit-image-comparison__image-panel--collapsed) {
  min-height: 150px;
}

.edit-image-comparison--layout-vertical .edit-image-comparison__editor-panel {
  padding: 10px 0 0;
  flex: 0 0 auto;
  flex-direction: column;
  width: 100%;
  min-width: 100%;
  min-height: 200px;
  max-width: 100%;
  max-height: 45%;
  border-top: 1px solid var(--color-border-muted);
  border-left: none;
}

.edit-image-comparison--layout-vertical .edit-image-comparison__editor-resize-handle--vertical {
  width: 100%;
  height: 10px;
  cursor: ns-resize;
  writing-mode: horizontal-tb;
}

@media (--breakpoint-md-down) {
  .edit-image-comparison {
    flex-direction: column;
  }

  .edit-image-comparison__canvas-region {
    flex-direction: column;
  }

  .edit-image-comparison__divider {
    width: 100%;
    height: 8px;
    cursor: ns-resize;
  }

  .edit-image-comparison__divider-handle {
    writing-mode: horizontal-tb;
  }

  .edit-image-comparison__editor-panel {
    padding: 10px 0 0;
    flex: 0 0 auto;
    flex-direction: column;
    width: 100%;
    min-width: 0;
    min-height: 200px;
    max-width: none;
    max-height: 45%;
    border-top: 1px solid var(--color-border-muted);
    border-left: none;
  }

  .edit-image-comparison__editor-resize-handle--vertical {
    width: 100%;
    height: 10px;
    cursor: ns-resize;
    writing-mode: horizontal-tb;
  }
}
</style>
