<script setup lang="ts">
import { computed, ref } from 'vue'
import type { V2ContinuationArtworkBox as Box, V2ContinuationPanel as Panel } from '@/api/v2/continuation'

const props = defineProps<{ panels: Panel[]; size: string; disabled: boolean }>()
const emit = defineEmits<{ change: [panels: Panel[]] }>()

type Target = { panel: number; kind: 'edge' | 'figure' | 'bubble'; index: number }
const sheet = ref<SVGSVGElement>()
const draft = ref<Panel[]>()
let drag: { target: Target; pointer: number; point: [number, number]; box: Box } | undefined

const panels = computed(() => draft.value ?? props.panels)
const ratio = computed(() => {
  const [width, height] = props.size.split('x')
  return Number(width) / Number(height)
})
const names = computed(() => [...new Set(panels.value.flatMap(panel => panel.figures?.map(figure => figure.character) ?? []))])
const label = (name: string) => {
  const index = names.value.indexOf(name)
  return index < 26 ? String.fromCharCode(65 + index) : `A${index + 1}`
}

function rect([left, top, right, bottom]: Box) {
  return { x: left, y: top, width: right - left, height: bottom - top }
}

function ellipse(box: Box, centerY = .5, rx = .5, ry = .5) {
  const { x, y, width, height } = rect(box)
  return { cx: x + width / 2, cy: y + height * centerY, rx: width * rx, ry: height * ry }
}

function figureBody(box: Box) {
  const { x, y, width, height } = rect(box)
  return [[.28, .37], [.72, .37], [1, .61], [.88, 1], [.12, 1], [0, .61]]
    .map(([dx = 0, dy = 0]) => `${x + dx * width},${y + dy * height}`).join(' ')
}

function edges([left, top, right, bottom]: Box) {
  return [
    { x1: left, x2: left, y1: top, y2: bottom },
    { x1: left, x2: right, y1: top, y2: top },
    { x1: right, x2: right, y1: top, y2: bottom },
    { x1: left, x2: right, y1: bottom, y2: bottom },
  ]
}

function point(event: PointerEvent): [number, number] {
  const bounds = sheet.value!.getBoundingClientRect()
  return [1000 * (event.clientX - bounds.left) / bounds.width, 1000 * (event.clientY - bounds.top) / bounds.height]
}

function start(event: PointerEvent, target: Target, box: Box) {
  if (props.disabled || drag || event.button !== 0 || !event.isPrimary) return
  event.preventDefault()
  sheet.value!.setPointerCapture(event.pointerId)
  drag = { target, pointer: event.pointerId, point: point(event), box }
}

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value))

function move(event: PointerEvent) {
  if (!drag || drag.pointer !== event.pointerId) return
  const { target, box, point: origin } = drag
  const [x, y] = point(event)
  const dx = Math.round(x - origin[0])
  const dy = Math.round(y - origin[1])
  const [left, top, right, bottom] = box
  let changed: Box
  if (target.kind === 'edge') {
    changed = [...box]
    const limits = [[0, right - 20], [0, bottom - 20], [left + 20, 1000], [top + 20, 1000]] as const
    const [min, max] = limits[target.index]!
    changed[target.index] = clamp(box[target.index]! + (target.index % 2 === 0 ? dx : dy), min, max)
  } else {
    const shiftX = clamp(dx, -left, 1000 - right)
    const shiftY = clamp(dy, -top, 1000 - bottom)
    changed = [left + shiftX, top + shiftY, right + shiftX, bottom + shiftY]
  }

  draft.value = props.panels.map((panel, index) => {
    if (index !== target.panel) return panel
    if (target.kind === 'edge') return { ...panel, frame: changed }
    if (target.kind === 'figure') {
      return { ...panel, figures: panel.figures?.map((figure, i) => i === target.index ? { ...figure, box: changed } : figure) }
    }
    return { ...panel, dialogue: panel.dialogue.map((line, i) => i === target.index ? { ...line, box: changed } : line) }
  })
}

function end(event: PointerEvent) {
  if (!drag || drag.pointer !== event.pointerId) return
  if (event.type === 'pointerup' && !props.disabled && draft.value) {
    move(event)
    emit('change', draft.value)
  }
  drag = undefined
  draft.value = undefined
}
</script>

<template>
  <svg
    ref="sheet" class="composition" :class="{ 'composition--editable': !disabled }"
    viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-label="本页构图草图"
    :style="{ '--composition-ratio': ratio }"
    @pointermove="move" @pointerup="end" @pointercancel="end" @lostpointercapture="end"
  >
    <template v-for="(panel, i) in panels" :key="i">
      <g v-if="panel.frame">
        <rect v-bind="rect(panel.frame)" fill="none" stroke="#202020" stroke-width="4" />
        <text :x="panel.frame[0] + 12" :y="panel.frame[1] + 36" class="composition__label">P{{ i + 1 }}</text>
        <line
          v-for="(edge, index) in edges(panel.frame)" :key="index" v-bind="edge"
          class="composition__edge" :class="{ 'composition__edge--horizontal': index % 2 }"
          :aria-label="`第 ${i + 1} 格${['左', '上', '右', '下'][index]}边`"
          @pointerdown="start($event, { panel: i, kind: 'edge', index }, panel.frame!)"
        />
      </g>
    </template>
    <template v-for="(panel, i) in panels" :key="i">
      <g
        v-for="(figure, index) in panel.figures" :key="index" class="composition__piece"
        :aria-label="`第 ${i + 1} 格人物 ${figure.character}`"
        @pointerdown="start($event, { panel: i, kind: 'figure', index }, figure.box)"
      >
        <title>{{ figure.character }}</title>
        <polygon :points="figureBody(figure.box)" fill="#d94449" />
        <ellipse v-bind="ellipse(figure.box, .24, .26, .24)" fill="#d94449" />
        <text
          v-if="figure.facing === 'left' || figure.facing === 'right'"
          :x="figure.facing === 'left' ? figure.box[0] : figure.box[2]"
          :y="ellipse(figure.box, .24).cy" fill="#823138" class="composition__center"
        >{{ figure.facing === 'left' ? '◂' : '▸' }}</text>
        <text :x="ellipse(figure.box).cx" :y="ellipse(figure.box, .68).cy" fill="white" class="composition__center">
          {{ label(figure.character) }}
        </text>
      </g>
    </template>
    <template v-for="(panel, i) in panels" :key="i">
      <g v-for="(line, index) in panel.dialogue" :key="index">
        <g
          v-if="line.box" class="composition__piece" :aria-label="`第 ${i + 1} 格气泡 ${index + 1}`"
          @pointerdown="start($event, { panel: i, kind: 'bubble', index }, line.box!)"
        >
          <title>{{ line.speaker ? `${line.speaker}：` : '' }}{{ line.text }}</title>
          <ellipse v-bind="ellipse(line.box)" fill="#d6f0ff" stroke="#2183bf" stroke-width="4" />
          <text :x="ellipse(line.box).cx" :y="ellipse(line.box).cy" fill="#19577d" class="composition__center">
            {{ i + 1 }}.{{ index + 1 }}
          </text>
        </g>
      </g>
    </template>
  </svg>
</template>

<style scoped>
.composition {
  width: min(100%, calc(100cqh * var(--composition-ratio)));
  aspect-ratio: var(--composition-ratio);
  margin: auto;
  background: white;
  box-shadow: 0 9px 28px var(--color-overlay-scrim);
  font-size: 29px;
  font-weight: 600;
  user-select: none;
}

.composition__center {
  text-anchor: middle;
  dominant-baseline: central;
  pointer-events: none;
}

.composition__edge {
  stroke: transparent;
  stroke-width: 22;
}

.composition--editable {
  touch-action: none;
}

.composition--editable .composition__piece {
  cursor: move;
}

.composition--editable .composition__edge {
  cursor: ew-resize;
}

.composition--editable .composition__edge--horizontal {
  cursor: ns-resize;
}

.composition--editable .composition__edge:hover {
  stroke: color-mix(in srgb, var(--color-action-primary) 48%, transparent);
}
</style>
