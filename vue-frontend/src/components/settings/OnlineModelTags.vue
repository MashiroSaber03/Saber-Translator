<script setup lang="ts">
import { computed } from 'vue'
import { ONLINE_MODEL_LABELS, type OnlineModelTag } from '../../config/onlineModels'

const props = defineProps<{ tags: readonly OnlineModelTag[]; perRow?: number }>()
const labels = Object.entries(ONLINE_MODEL_LABELS) as [OnlineModelTag, string][]
const rows = computed(() => {
  const visible = labels.filter(([tag]) => props.tags.includes(tag))
  if (!props.perRow) return visible.length ? [visible] : []
  const limit = props.perRow
  return Array.from({ length: Math.ceil(visible.length / limit) }, (_, row) =>
    visible.slice(row * limit, (row + 1) * limit),
  )
})
</script>

<template>
  <span v-if="rows.length" class="online-model-tags">
    <span v-for="(row, index) in rows" :key="index" class="online-model-tags__row">
      <span v-for="[tag, label] in row" :key="tag" class="online-model-tags__tag">{{ label }}</span>
    </span>
  </span>
</template>

<style scoped>
.online-model-tags {
  display: inline-grid;
  gap: 4px;
}

.online-model-tags__row {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.online-model-tags__tag {
  padding: 2px 5px;
  border-radius: 4px;
  background: var(--color-surface-neutral-muted, var(--s-inset));
  color: var(--color-text-secondary, var(--s-muted));
  font-size: 12px;
  line-height: 1.35;
  white-space: nowrap;
}
</style>
