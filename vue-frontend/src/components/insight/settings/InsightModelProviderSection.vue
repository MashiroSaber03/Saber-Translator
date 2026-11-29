<script setup lang="ts">
import UiButton from '@/components/ui/UiButton.vue'
import OnlineModelSelect from '@/components/settings/OnlineModelSelect.vue'
import UiField from '@/components/ui/UiField.vue'
import UiModelPicker from '@/components/ui/UiModelPicker.vue'
import type { UiSelectOption } from '@/components/ui/selectTypes'
import type { OnlineModelChoice, OnlineModelRole } from '@/config/onlineModels'

defineProps<{
  role: OnlineModelRole
  inputId: string
  modelId?: string
  localProvider?: string
  localOptions: UiSelectOption[]
  modelInputId: string
  modelOptions: UiSelectOption[]
  modelCount: number
  fetching: boolean
  testing: boolean
}>()
const model = defineModel<string>('model', { required: true })
defineEmits<{
  select: [model: OnlineModelChoice]
  local: [provider: string]
  'model-change': [model: string]
  fetch: []
  test: []
}>()
</script>

<template>
  <OnlineModelSelect
    :role="role" :input-id="inputId" :model-id="modelId"
    :local-provider="localProvider" :local-options="localOptions"
    @select="$emit('select', $event)" @local="$emit('local', $event)"
  />
  <template v-if="localProvider">
    <UiField variant="settings" label="本地模型名称" :control-id="modelInputId">
      <UiModelPicker
        :input-id="modelInputId" :model-value="model"
        fetch-variant="primary" :fetching="fetching" :fetch-disabled="fetching"
        :options="modelOptions" :model-count="modelCount"
        @update:model-value="model = String($event)"
        @change="$emit('model-change', String($event))"
        @fetch="$emit('fetch')"
      />
    </UiField>
    <UiButton class="insight-model-test" variant="secondary" :disabled="testing" @click="$emit('test')">
      {{ testing ? '测试中…' : '测试连接' }}
    </UiButton>
  </template>
</template>

<style scoped>
.insight-model-test {
  order: 100;
}
</style>
