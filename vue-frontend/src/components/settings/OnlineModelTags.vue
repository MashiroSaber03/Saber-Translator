<script setup lang="ts">
import { ONLINE_MODEL_LABELS, type OnlineModelOperation } from '../../config/onlineModels'

defineProps<{ operation: OnlineModelOperation }>()
</script>

<template>
  <span class="online-model-tags">{{ ONLINE_MODEL_LABELS[operation] }}</span>
</template>

<style scoped>
.online-model-tags {
  justify-self: start;
  padding: 2px 5px;
  border-radius: 4px;
  background: var(--color-surface-neutral-muted, var(--s-inset));
  color: var(--color-text-secondary, var(--s-muted));
  font-size: 12px;
  line-height: 1.35;
  white-space: nowrap;
}
</style>
