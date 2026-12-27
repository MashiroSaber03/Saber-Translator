<script setup lang="ts">
import { computed } from 'vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import { BLOCK_POSITIONS, type BlockAlign, type BlockPosition, type LogicalAlign, type TextDirection } from '@/types/bubble'

const props = defineProps<{
  modelValue: BlockAlign
  direction: TextDirection
  inlineAlign: LogicalAlign
  disabled?: boolean
}>()
defineEmits<{ change: [value: BlockPosition] }>()

const labels = ['左上', '靠上', '右上', '靠左', '居中', '靠右', '左下', '靠下', '右下']
const selected = computed(() => {
  const { modelValue, direction, inlineAlign } = props
  if (modelValue !== 'start' && modelValue !== 'center' && modelValue !== 'end') return modelValue
  // Legacy frames follow the paragraph on one axis. Only a click changes the stored value.
  const index = { start: 0, center: 1, end: 2 }
  const along = index[inlineAlign]
  const across = index[modelValue]
  if (direction === 'auto' && (along !== 1 || across !== 1)) return null
  return BLOCK_POSITIONS[direction === 'vertical' ? 3 * along + 2 - across : 3 * across + along]
})
</script>

<template>
  <div class="block-align" role="group" aria-label="整块对齐">
    <UiIconButton
      v-for="(position, index) in BLOCK_POSITIONS"
      :key="position"
      size="xs"
      variant="plain"
      :label="'文本块' + labels[index]"
      :active="selected === position"
      :pressed="selected === position"
      :disabled="disabled"
      @click="$emit('change', position)"
    >
      <span class="block-align__dot" />
    </UiIconButton>
    <span v-if="!selected" class="block-align__hint">随排版方向</span>
  </div>
</template>

<style scoped>
.block-align {
  display: grid;
  grid-template-columns: repeat(3, 24px);
  width: fit-content;
  padding: 2px;
  border: 1px solid var(--color-border-default);
  border-radius: 9px;
}

.block-align__dot {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: currentcolor;
}

[aria-pressed="true"] .block-align__dot {
  width: 10px;
  height: 10px;
  border-radius: 2px;
}

.block-align__hint {
  grid-column: 1 / -1;
  color: var(--color-text-supporting);
  text-align: center;
  font-size: 11px;
}
</style>
