<template>
  <section class="studio-preview-workspace-panel">
    <slot />
  </section>
</template>

<style scoped>
.studio-preview-workspace-panel {
  display: flex;
  flex: 1 1 auto;
  flex-direction: column;
  width: 100%;
  min-height: 0;
}
</style>
