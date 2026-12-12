<script setup lang="ts">
import { ref } from 'vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'

defineProps<{
  rows: { id: string; text: string }[]
  pickedCount: number
  busy: boolean
}>()

const emit = defineEmits<{
  reorder: [id: string, index: number]
  restart: []
  save: []
  cancel: []
}>()

const draggedId = ref<string | null>(null)
const dropIndex = ref<number | null>(null)

function startDrag(id: string, event: DragEvent): void {
  if (!event.dataTransfer) return
  draggedId.value = id
  event.dataTransfer.effectAllowed = 'move'
  event.dataTransfer.setData('text/plain', id)
}

function endDrag(): void {
  draggedId.value = null
  dropIndex.value = null
}

function dropAt(index: number): void {
  if (draggedId.value) emit('reorder', draggedId.value, index)
  endDrag()
}
</script>

<template>
  <section class="reading-order-panel" aria-label="文本框阅读顺序">
    <h3>重排序</h3>
    <p>按阅读顺序点选画布上的框，也可以拖动列表或修改序号。</p>
    <div class="reading-order-panel__progress">
      <span role="status">已点选 {{ pickedCount }} / {{ rows.length }}</span>
      <UiButton size="xs" variant="secondary" :disabled="busy || !pickedCount" @click="emit('restart')">重新点选</UiButton>
    </div>
    <ol class="reading-order-panel__list" aria-label="本页文本框">
      <li
        v-for="(row, index) in rows"
        :key="row.id"
        class="reading-order-panel__row"
        :class="{ 'reading-order-panel__row--drop': dropIndex === index && draggedId !== row.id }"
        @dragover.prevent="draggedId && (dropIndex = index)"
        @drop.prevent="dropAt(index)"
      >
        <span
          class="reading-order-panel__drag"
          :draggable="!busy"
          title="拖动排序"
          @dragstart="startDrag(row.id, $event)"
          @dragend="endDrag"
        ><UiIcon name="grip-vertical" :size="16" /></span>
        <UiNumberField
          :aria-label="'第 ' + (index + 1) + ' 项的序号'"
          :model-value="index + 1"
          :min="1"
          :max="rows.length"
          :disabled="busy"
          size="xs"
          @commit="emit('reorder', row.id, Math.round($event) - 1)"
        />
        <span class="reading-order-panel__text" :title="row.text">{{ row.text.trim() || '无原文' }}</span>
      </li>
    </ol>
    <div class="reading-order-panel__actions">
      <UiButton size="sm" variant="secondary" :disabled="busy" @click="emit('cancel')">取消</UiButton>
      <UiButton size="sm" variant="primary" :disabled="busy" @click="emit('save')">保存顺序</UiButton>
    </div>
  </section>
</template>

<style scoped>
.reading-order-panel { display: flex; flex-direction: column; min-height: 0; flex: 1; gap: 10px; padding: 16px; }
.reading-order-panel h3 { margin: 0; font-size: 15px; }
.reading-order-panel p { margin: 0; color: var(--color-text-secondary); font-size: 12px; }
.reading-order-panel__progress { display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: 12px; color: var(--color-text-secondary); }
.reading-order-panel__list { flex: 0 1 auto; min-height: 0; margin: 0; padding: 0; overflow: auto; list-style: none; }
.reading-order-panel__row { display: grid; grid-template-columns: 20px max-content minmax(0, 1fr); align-items: center; gap: 6px; padding: 6px 2px; border-bottom: 1px solid var(--color-border-muted); }
.reading-order-panel__row--drop { background: var(--color-surface-quiet); }
.reading-order-panel__drag { display: flex; justify-content: center; align-items: center; height: 26px; cursor: grab; color: var(--color-text-secondary); }
.reading-order-panel__text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 13px; }
.reading-order-panel__actions { display: flex; justify-content: flex-end; gap: 8px; }
</style>
