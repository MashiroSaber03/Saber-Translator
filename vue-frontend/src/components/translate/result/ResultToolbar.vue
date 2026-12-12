<script setup lang="ts">
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiField from '@/components/ui/UiField.vue'
import UiInput from '@/components/ui/UiInput.vue'

withDefaults(defineProps<{
  failedImageCount: number
  hasProcessedImage: boolean
  hasUpscaledImage?: boolean
  showUpscaled?: boolean
  imageSize: number
  isEditMode: boolean
  editModeAvailable?: boolean
  processedImageLabel: string
  showOriginal: boolean
}>(), {
  editModeAvailable: true,
})

defineEmits<{
  (e: 'retryFailed'): void
  (e: 'toggleEditMode'): void
  (e: 'toggleImageView'): void
  (e: 'toggleUpscaled'): void
  (e: 'updateImageSize', value: string | number | boolean): void
}>()
</script>

<template>
  <ProductActionRow
    class="result-toolbar"
    aria-label="图片查看操作"
    variant="toolbar"
    justify="center"
  >
    <UiButton
      v-if="hasProcessedImage"
      size="sm"
      variant="secondary"
      @click="$emit('toggleImageView')"
    >
      {{ showOriginal ? `查看${processedImageLabel}` : '查看原图' }}
    </UiButton>

    <UiButton
      v-if="hasUpscaledImage"
      size="sm"
      variant="secondary"
      :aria-pressed="showUpscaled"
      @click="$emit('toggleUpscaled')"
    >
      {{ showUpscaled ? '返回结果' : '查看超分图' }}
    </UiButton>

    <UiButton
      v-if="editModeAvailable"
      size="sm"
      :aria-pressed="isEditMode"
      variant="primary"
      @click="$emit('toggleEditMode')"
    >
      {{ isEditMode ? '退出编辑' : '切换编辑模式' }}
    </UiButton>

    <UiField
      class="result-toolbar__image-size"
      variant="settings"
      layout="inline"
      label="图片大小"
      control-id="imageSize"
    >
      <UiInput
        id="imageSize"
        type="range"
        min="50"
        max="200"
        :model-value="imageSize"
        class="result-toolbar__slider"
        @update:model-value="$emit('updateImageSize', $event)"
      />
      <span class="result-toolbar__image-size-value">{{ imageSize }}%</span>
    </UiField>

    <UiButton
      v-if="failedImageCount > 0"
      size="sm"
      variant="danger"
      title="重新翻译仍失败的图片"
      @click="$emit('retryFailed')"
    >
      重新翻译失败图片 ({{ failedImageCount }})
    </UiButton>
  </ProductActionRow>
</template>

<style scoped>
.result-toolbar {
  width: 100%;
  margin-bottom: 10px;
  gap: 8px;
}

.result-toolbar__image-size {
  display: flex;
  align-items: center;
  gap: 6px;
}

.result-toolbar__slider {
  width: clamp(80px, 9vw, 128px);
  cursor: pointer;
}

.result-toolbar__image-size-value {
  min-width: 38px;
  color: var(--color-text-secondary);
  font-size: 13px;
  font-variant-numeric: tabular-nums;
  text-align: right;
}
</style>
