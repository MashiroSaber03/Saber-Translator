<script setup lang="ts">
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import type { ContinuationImageVersion } from './pagePresentation'

defineProps<{
  versions: ContinuationImageVersion[]
  candidate?: ContinuationImageVersion
}>()

const emit = defineEmits<{
  compare: [version: number]
}>()
</script>

<template>
  <section class="continuation-versions" aria-label="画面版本">
    <UiButton
      v-for="version in versions"
      :key="version.version"
      variant="toolbar"
      class="continuation-versions__item"
      :aria-pressed="!version.active ? version.version === candidate?.version : undefined"
      :disabled="version.active"
      @click="emit('compare', version.version)"
    >
      <img :src="version.thumbnailUrl || version.assetUrl" alt="" loading="lazy">
      <span>
        <strong>第 {{ version.version }} 版{{ version.automaticRepair ? ' · 自动重绘' : '' }}</strong>
        <small>{{ version.active ? '当前采用' : (version.version === candidate?.version ? '对照中' : '与当前画面对照') }}</small>
      </span>
      <UiIcon :name="version.active ? 'check' : 'columns'" :size="16" />
    </UiButton>
  </section>
</template>

<style scoped>
.continuation-versions {
  display: grid;
  gap: 9px;
}

.continuation-versions__item {
  display: grid;
  grid-template-columns: 45px minmax(0, 1fr) auto;
  align-items: center;
  gap: 10px;
  padding: 8px 11px 8px 8px;
  border: 1px solid var(--color-border-muted);
  border-radius: 8px;
  color: var(--color-text-default);
  text-align: start;
}

.continuation-versions__item:disabled {
  background: var(--color-surface-quiet);
}

.continuation-versions__item svg {
  color: var(--color-text-secondary);
}

.continuation-versions__item:disabled svg {
  color: var(--color-action-success);
}

.continuation-versions__item:not(:disabled) {
  cursor: pointer;
}

.continuation-versions__item:not(:disabled):hover,
.continuation-versions__item[aria-pressed="true"] {
  border-color: var(--color-border-brand);
  background: var(--color-focus-brand-soft);
}

.continuation-versions__item img {
  width: 45px;
  height: 58px;
  border-radius: 5px;
  object-fit: cover;
}

.continuation-versions__item span {
  display: grid;
  gap: 3px;
  font-size: .85rem;
}

.continuation-versions__item small {
  color: var(--color-text-secondary);
  font-size: .75rem;
}
</style>
