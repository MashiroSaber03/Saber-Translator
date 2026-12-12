<script setup lang="ts">
defineProps<{
  title: string
  description?: string
  ariaLabel?: string
}>()
</script>

<template>
  <section class="studio-editor-section-panel" :aria-label="ariaLabel || title">
    <div class="studio-editor-section-panel__head">
      <div>
        <h3 class="studio-editor-section-panel__title">{{ title }}</h3>
        <p v-if="description" class="studio-editor-section-panel__description">{{ description }}</p>
      </div>
      <slot name="actions" />
    </div>

    <slot />
  </section>
</template>

<style scoped>
.studio-editor-section-panel {
  min-width: 0;
}

.studio-editor-section-panel__head {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  align-items: center;
}

.studio-editor-section-panel__title {
  margin: 0;
  font-size: 15px;
  color: var(--color-text-heading);
}

.studio-editor-section-panel__description {
  margin: 3px 0 0;
  color: var(--studio-text-muted);
  font-size: 13px;
  line-height: 1.7;
}
</style>
