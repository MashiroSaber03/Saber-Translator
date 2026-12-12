<script setup lang="ts">
import { onMounted, ref, useId } from 'vue'
import UiField from '@/components/ui/UiField.vue'
import type { UiSelectOption } from '@/components/ui/selectTypes'
import type { OnlineModelChoice, OnlineModelRole } from '@/config/onlineModels'
import { useOnlineModelsStore } from '@/stores/onlineModelsStore'
import type { ManagedModelKeys } from '@/utils/localModelAvailability'
import OnlineModelEditor from './OnlineModelEditor.vue'
import ModelPicker from './ModelPicker.vue'

withDefaults(defineProps<{
  role?: OnlineModelRole
  modelId?: string
  localProvider?: string
  localOptions?: readonly UiSelectOption[]
  localModelKeys?: ManagedModelKeys
  label?: string
  inputId?: string
  disabled?: boolean
}>(), { label: '模型' })

const emit = defineEmits<{ select: [model: OnlineModelChoice]; local: [provider: string] }>()
const store = useOnlineModelsStore()
const id = useId()
const adding = ref(false)

onMounted(() => void store.load())

function useCreatedModel(model: OnlineModelChoice) {
  adding.value = false
  emit('select', model)
}
</script>

<template>
  <UiField :label="label" :control-id="inputId ?? id" variant="settings">
    <ModelPicker
      :role="role" :input-id="inputId ?? id" :label="label"
      :models="store.choices" :model-id="modelId"
      :local-provider="localProvider" :local-options="localOptions" :local-model-keys="localModelKeys"
      :disabled="disabled"
      :loading="store.loading" :error="store.error"
      @open="role && store.load()" @retry="store.load(true)"
      @select="emit('select', $event)" @local="emit('local', String($event))"
      @add="adding = true"
    />
    <OnlineModelEditor v-if="adding && role" :role="role" @close="adding = false" @saved="useCreatedModel" />
  </UiField>
</template>
