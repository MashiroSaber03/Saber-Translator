<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiFileInput from '@/components/ui/UiFileInput.vue'

import UiIconButton from '@/components/ui/UiIconButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import { cropReference, toPng, type ReferenceSelection, type Region } from './referenceImage'

const props = defineProps<{ disabled?: boolean; initial?: ReferenceSelection; adjustable?: boolean }>()
const emit = defineEmits<{ change: [ready: boolean]; busy: [capturing: boolean] }>()
const upload = ref<InstanceType<typeof UiFileInput>>()
const preview = ref<HTMLImageElement>()
const viewport = ref<HTMLElement>()
const reference = ref('')
const capturing = ref(false)
const error = ref('')
type Point = { x: number; y: number }
const zoom = ref(1)
let source: string | Blob | undefined
const region = ref<Region>()
watch(zoom, scale => {
  const box = viewport.value
  const area = region.value
  if (!box || !area || scale === 1) return
  box.scrollLeft = (area.x + area.w / 2) * box.scrollWidth - box.clientWidth / 2
  box.scrollTop = (area.y + area.h / 2) * box.scrollHeight - box.clientHeight / 2
}, { flush: 'post' })
const regionStyle = computed(() => region.value && ({
  left: region.value.x * 100 + '%', top: region.value.y * 100 + '%',
  width: region.value.w * 100 + '%', height: region.value.h * 100 + '%',
}))
let drag: { start: Point; move?: Region; previous?: Region } | undefined
let stream: MediaStream | undefined
let disposed = false

function releaseReference(): void {
  if (source instanceof Blob) URL.revokeObjectURL(reference.value)
  source = undefined
  zoom.value = 1
  reference.value = ''
  region.value = undefined
  drag = undefined
}

function load(selection: ReferenceSelection): void {
  releaseReference()
  error.value = ''
  source = selection.source
  reference.value = typeof source === 'string' ? source : URL.createObjectURL(source)
  region.value = selection.region
  emit('change', Boolean(region.value))
}

onMounted(() => { if (props.initial) load(props.initial) })

function uploadReference(files: File[]): void {
  const [file] = files
  upload.value?.clear()
  if (file) load({ source: file, region: { x: 0, y: 0, w: 1, h: 1 } })
}

function stopCapture(): void {
  stream?.getTracks().forEach(track => track.stop())
  stream = undefined
}

async function captureScreen(): Promise<void> {
  if (!navigator.mediaDevices?.getDisplayMedia) {
    error.value = '当前浏览器或页面地址不支持截图，请上传图片'
    return
  }
  capturing.value = true
  emit('busy', true)
  error.value = ''
  let video: HTMLVideoElement | undefined
  try {
    const capture = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false })
    if (disposed) { capture.getTracks().forEach(track => track.stop()); return }
    stream = capture
    video = document.createElement('video')
    video.muted = true
    video.playsInline = true
    video.srcObject = capture
    await video.play()
    if (disposed) return
    if (!video.videoWidth || !video.videoHeight) throw new Error('empty frame')
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const context = canvas.getContext('2d')
    if (!context) throw new Error('canvas unavailable')
    context.drawImage(video, 0, 0)
    const image = await toPng(canvas)
    if (!disposed) load({ source: image })
  } catch (cause) {
    if (!disposed) error.value = cause instanceof DOMException && cause.name === 'NotAllowedError'
      ? '截图已取消或授权被拒绝，可以上传图片'
      : '当前无法截图，请上传图片'
  } finally {
    if (video) { video.pause(); video.srcObject = null }
    stopCapture()
    if (!disposed) { capturing.value = false; emit('busy', false) }
  }
}

function pointer(event: PointerEvent): Point {
  const box = (event.currentTarget as HTMLElement).getBoundingClientRect()
  const clamp = (coordinate: number) => Math.max(0, Math.min(1, coordinate))
  return { x: clamp((event.clientX - box.left) / box.width), y: clamp((event.clientY - box.top) / box.height) }
}

function beginCrop(event: PointerEvent): void {
  if (capturing.value || event.button !== 0) return
  const target = event.currentTarget as HTMLElement
  target.setPointerCapture(event.pointerId)
  const previous = region.value
  const start = pointer(event)
  const kind = (event.target as HTMLElement).dataset.corner
  if (props.adjustable && previous && kind) {
    start.x = previous.x + (kind.includes('w') ? previous.w : 0)
    start.y = previous.y + (kind.includes('n') ? previous.h : 0)
  }
  const move = !kind && (event.target as HTMLElement).dataset.move ? previous : undefined
  drag = { start, move, previous }
  if (!move && !kind) region.value = undefined
  emit('change', false)
}

function moveCrop(event: PointerEvent): void {
  if (!drag) return
  const { x, y } = pointer(event)
  const { start, move } = drag
  region.value = move ? {
    ...move, x: Math.min(1 - move.w, Math.max(0, move.x + x - start.x)),
    y: Math.min(1 - move.h, Math.max(0, move.y + y - start.y)),
  } : { x: Math.min(x, start.x), y: Math.min(y, start.y), w: Math.abs(x - start.x), h: Math.abs(y - start.y) }
}

function endCrop(event: PointerEvent): void {
  moveCrop(event)
  drag = undefined
  const area = region.value
  const image = preview.value
  if (!area || !image || area.w * image.naturalWidth < 2 || area.h * image.naturalHeight < 2) region.value = undefined
  emit('change', Boolean(region.value))
}

async function read(): Promise<Blob> {
  const image = preview.value
  const area = region.value
  if (!image || !area || drag) throw new Error('请框选参考文字')
  await image.decode()
  if (disposed || region.value !== area) throw new Error('参考选区已变更')
  if (typeof source === 'string' && area.w * area.h >= 0.9) throw new Error('请只框选一段原文，避免提交整页')
  return cropReference(image, area)
}

function cancelDrag(): void {
  if (!drag) return
  region.value = drag.previous
  drag = undefined
  emit('change', Boolean(region.value))
}

function badImage(): void {
  releaseReference()
  error.value = '无法读取参考图片，请重新选取'
  emit('change', false)
}

onBeforeUnmount(() => { disposed = true; stopCapture(); releaseReference() })
defineExpose({ read, load, selection: () => source && { source, region: region.value } })
</script>

<template>
  <div class="reference-image-input">
    <div ref="viewport" class="reference-image-input__preview" :class="{ 'reference-image-input__preview--zoom': zoom > 1 }">
      <div
        v-if="reference"
        class="reference-image-input__image" :style="zoom > 1 ? { width: zoom * 100 + '%' } : undefined"
        @pointerdown.prevent="!disabled && beginCrop($event)"
        @pointermove="moveCrop"
        @pointerup="drag && endCrop($event)"
        @pointercancel="cancelDrag" @lostpointercapture="cancelDrag"
      >
        <img ref="preview" :src="reference" alt="参考图片" draggable="false" @error="badImage">
        <span
          v-if="regionStyle && region" class="reference-image-input__region" :style="regionStyle"
          :data-move="adjustable && (region.w < 1 || region.h < 1) ? 'true' : undefined"
        >
          <template v-if="adjustable">
            <span v-for="corner in ['nw', 'ne', 'sw', 'se']" :key="corner" :data-corner="corner" />
          </template>
        </span>
      </div>
      <span v-else>选择一张参考文字图片</span>
    </div>
    <p v-if="reference" class="reference-image-input__hint">{{ region ? adjustable ? '拖动选区或四角调整，框外拖动可重选' : '可拖动重新框选文字' : '请拖动框选参考文字' }}</p>
    <div v-if="!disabled" class="reference-image-input__actions">
      <template v-if="reference && adjustable">
        <UiIconButton label="缩小原图" size="sm" :disabled="zoom <= 1 || capturing" @click="zoom--"><UiIcon name="minus" size="14" /></UiIconButton>
        <UiIconButton label="放大原图" size="sm" :disabled="zoom >= 5 || capturing" @click="zoom++"><UiIcon name="plus" size="14" /></UiIconButton>
      </template>
      <UiFileInput ref="upload" accept="image/png,image/jpeg,image/webp,image/bmp,image/gif" hidden @files-change="uploadReference" />
      <UiButton size="sm" variant="secondary" :disabled="capturing" @click="upload?.click()">{{ reference ? '更换图片' : '上传图片' }}</UiButton>
      <UiButton size="sm" variant="secondary" :disabled="capturing" @click="captureScreen">{{ capturing ? '正在截图…' : '截图' }}</UiButton>
      <slot name="actions" />
    </div>
    <p v-if="error" class="reference-image-input__error" role="alert">{{ error }}</p>
  </div>
</template>

<style scoped>
.reference-image-input { display: grid; min-width: 0; gap: 8px; grid-template-columns: minmax(0, 1fr); }

.reference-image-input__preview {
  display: grid;
  place-items: center;
  min-height: 82px;
  padding: 4px;
  border: 1px solid var(--color-border-muted);
  border-radius: 8px;
  background: var(--color-surface-subtle);
  color: var(--color-text-supporting);
  font-size: 13px;
}
.reference-image-input__image { position: relative; overflow: hidden; cursor: crosshair; touch-action: none; }
.reference-image-input__image img { display: block; max-width: 100%; max-height: min(42dvh, 280px); }

.reference-image-input__region {
  position: absolute;
  box-sizing: border-box;
  border: 2px solid var(--color-action-brand);
  box-shadow: 0 0 0 999px var(--color-overlay-scrim-subtle);
  pointer-events: none;
}
.reference-image-input__region[data-move] { pointer-events: auto; cursor: move; }

.reference-image-input__region [data-corner] {
  position: absolute;
  width: 11px;
  height: 11px;
  border-radius: 3px;
  background: var(--color-action-brand);
  border: 1px solid var(--color-surface-base);
  pointer-events: auto;
  cursor: nwse-resize;
}
.reference-image-input__region [data-corner^="n"] { top: -6px; }
.reference-image-input__region [data-corner^="s"] { bottom: -6px; }
.reference-image-input__region [data-corner$="w"] { left: -6px; }
.reference-image-input__region [data-corner$="e"] { right: -6px; }
.reference-image-input__region [data-corner="ne"], .reference-image-input__region [data-corner="sw"] { cursor: nesw-resize; }

.reference-image-input__preview--zoom {
  display: block;
  place-items: start;
  overflow: auto;
  max-height: min(42dvh, 320px);
}
.reference-image-input__preview--zoom img { width: 100%; max-height: none; }
.reference-image-input__actions { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
.reference-image-input__hint, .reference-image-input__error { margin: 0; font-size: 12px; line-height: 1.5; }
.reference-image-input__hint { color: var(--color-text-supporting); }
.reference-image-input__error { color: var(--color-status-error); }
</style>
