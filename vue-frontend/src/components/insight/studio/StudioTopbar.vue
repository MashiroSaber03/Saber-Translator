<template>
  <header class="studio-topbar">
    <div class="studio-topbar__left">
      <ProductHeaderAction
        class="studio-topbar__action" label="返回分析" icon-name="chevron-left" collapse-label-on-mobile
        @click="$emit('back')"
      />
      <div class="studio-topbar__title-block">
        <h1 class="studio-topbar__title">角色工坊</h1>
        <span v-if="bookTitle" class="studio-topbar__book" :title="bookTitle">{{ bookTitle }}</span>
      </div>
      <span v-if="busy && busyLabel" class="studio-topbar__status" role="status">{{ busyLabel }}</span>
    </div>

    <div class="studio-topbar__right">
      <ProductHeaderAction
        class="studio-topbar__action" label="角色资源" icon-name="users" collapse-label-on-mobile
        @click="$emit('open-resource')"
      />
      <ProductHeaderAction
        class="studio-topbar__action" label="导出区" icon-name="download" collapse-label-on-mobile
        :disabled="!hasDocument || busy"
        @click="$emit('open-export')"
      />
      <ProductHeaderAction
        class="studio-topbar__action"
        icon-name="check" collapse-label-on-mobile
        :disabled="!hasDocument || busy"
        :label="validatePending ? '诊断中...' : '诊断'"
        @click="$emit('validate')"
      />
      <ProductHeaderAction
        variant="solid"
        class="studio-topbar__action studio-topbar__action--primary"
        :disabled="!hasDocument || busy"
        :label="savePending ? '保存中...' : '保存'"
        @click="$emit('save')"
      />
    </div>
  </header>
</template>

<script setup lang="ts">
import ProductHeaderAction from '@/components/product/ProductHeaderAction.vue'
defineProps<{
  bookTitle: string
  hasDocument: boolean
  busy: boolean
  busyLabel: string
  savePending: boolean
  validatePending: boolean
}>()

defineEmits<{
  (e: 'back'): void
  (e: 'save'): void
  (e: 'validate'): void
  (e: 'open-resource'): void
  (e: 'open-export'): void
}>()
</script>

<style scoped>
.studio-topbar {
  --product-header-action-context-surface: transparent;
  --product-header-action-context-text: var(--studio-text-default);
  --product-header-action-context-hover-surface: var(--studio-surface-tint);
  --product-header-action-context-solid-surface: var(--color-action-primary-fill);
  --product-header-action-context-solid-shadow: none;

  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 10px 156px 10px 20px;
  border-bottom: 1px solid var(--studio-border-default);
  background: var(--color-surface-card);
}

.studio-topbar__left,
.studio-topbar__right {
  display: flex;
  align-items: center;
  min-width: 0;
  gap: 6px;
}

.studio-topbar__right {
  flex: none;
}

.studio-topbar__title-block {
  min-width: 0;
  padding-inline-start: 12px;
  border-inline-start: 1px solid var(--studio-border-strong);
}

.studio-topbar__title {
  margin: 0;
  font-size: 17px;
  line-height: 1.35;
}

.studio-topbar__book,
.studio-topbar__status {
  display: block;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
  color: var(--studio-text-muted);
  font-size: 12px;
}

.studio-topbar__action {
  --product-header-action-font-size: 13px;
  --product-header-action-min-height: 32px;
  --product-header-action-radius: 7px;
}

.studio-topbar__action--primary {
  padding-inline: 18px;
}

@media (--breakpoint-lg-down) {
  .studio-topbar {
    flex-wrap: wrap;
  }

  .studio-topbar__left {
    flex: 1 1 180px;
  }
}

@media (--breakpoint-md-down) {
  .studio-topbar {
    padding: 8px 56px 8px 10px;
  }

  .studio-topbar__left {
    flex-basis: 120px;
  }
}
</style>
