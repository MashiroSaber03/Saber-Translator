<template>
  <UiInput
    variant="studio"
    :model-value="draft ?? modelValue?.join(', ')"
    @update:model-value="edit(String($event))"
    @blur="draft = null"
  />
</template>

<script setup lang="ts">
import { ref } from 'vue'
import UiInput from '@/components/ui/UiInput.vue'

defineProps<{ modelValue?: string[] }>()
const emit = defineEmits<{ 'update:modelValue': [items: string[]] }>()
const draft = ref<string | null>(null)

// Keep the trailing separator while editing, even when autosave echoes the parsed list.
function edit(value: string) {
  draft.value = value
  emit('update:modelValue', value.split(/[,，]/).map(item => item.trim()).filter(Boolean))
}
</script>
