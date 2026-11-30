<script setup lang="ts">
import { isInpaintMethod, type InpaintMethod } from '@/types/bubble'
import { INPAINT_MODEL_KEYS } from '@/utils/localModelAvailability'
import { inpaintMethodOptions } from '@/utils/textStyleForm'
import ModelPicker from './ModelPicker.vue'

withDefaults(defineProps<{
  modelValue: InpaintMethod
  inputId?: string
  label?: string
  size?: 'md' | 'sm'
  disabled?: boolean
}>(), { label: '背景修复方式' })
const emit = defineEmits<{ 'update:modelValue': [method: InpaintMethod] }>()
</script>

<template>
  <ModelPicker
    :input-id="inputId" :label="label" :size="size" :disabled="disabled"
    :local-provider="modelValue" :local-options="inpaintMethodOptions"
    :local-model-keys="INPAINT_MODEL_KEYS"
    @local="value => { if (isInpaintMethod(value)) emit('update:modelValue', value) }"
  />
</template>
