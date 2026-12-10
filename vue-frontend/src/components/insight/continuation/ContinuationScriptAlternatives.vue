<script setup lang="ts">
import { computed, ref } from 'vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiField from '@/components/ui/UiField.vue'
import UiInput from '@/components/ui/UiInput.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import UiTextarea from '@/components/ui/UiTextarea.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import type { V2ContinuationScriptAlternative } from '@/api/v2/continuation'
import ContinuationDialogShell from './ContinuationDialogShell.vue'

const props = defineProps<{
  current: string
  alternatives: V2ContinuationScriptAlternative[]
  busy: boolean
  error: string
}>()
const emit = defineEmits<{
  save: [alternatives: V2ContinuationScriptAlternative[]]
  apply: [content: string]
  close: []
}>()

const name = ref('')
const selectedName = ref(props.alternatives[0]?.name ?? '')
const selected = computed(() => props.alternatives.find(item => item.name === selectedName.value))
const options = computed(() => props.alternatives.map(item => ({ value: item.name, label: item.name })))
const duplicate = computed(() => props.alternatives.some(item => item.name === name.value.trim()))
const canSave = computed(() => Boolean(name.value.trim() && props.current.trim() && !duplicate.value))

function saveCurrent() {
  if (!canSave.value) return
  const next = { name: name.value.trim(), content: props.current }
  selectedName.value = next.name
  emit('save', [...props.alternatives, next])
}

function removeSelected() {
  const remaining = props.alternatives.filter(item => item !== selected.value)
  selectedName.value = remaining[0]?.name ?? ''
  emit('save', remaining)
}
</script>

<template>
  <ContinuationDialogShell title="备选脚本" width-variant="wide" :dismissible="!busy" @close="emit('close')">
    <div class="continuation-alternatives">
      <ProductStatusBanner v-if="error" tone="danger" role="alert">{{ error }}</ProductStatusBanner>
      <div class="continuation-alternatives__save">
        <UiField
          class="continuation-alternatives__name"
          label="备选名称"
          control-id="continuation-alternative-name"
          :error="duplicate ? '名称已使用' : undefined"
        >
          <UiInput
            id="continuation-alternative-name"
            :model-value="name"
            :disabled="busy"
            placeholder="例如，旅行途中改道"
            @update:model-value="name = String($event)"
          />
        </UiField>
        <UiButton variant="secondary" :disabled="busy || !canSave" @click="saveCurrent">
          保存当前为备选
        </UiButton>
      </div>
      <UiField v-if="options.length" label="选择要对照的脚本" control-id="continuation-alternative-choice">
        <UiSelect
          id="continuation-alternative-choice"
          :model-value="selectedName"
          :options="options"
          :disabled="busy"
          @update:model-value="selectedName = String($event)"
        />
      </UiField>
      <div class="continuation-alternatives__compare" :data-comparing="Boolean(selected)">
        <UiField label="当前脚本" control-id="continuation-current-script">
          <UiTextarea id="continuation-current-script" :model-value="current" :rows="8" readonly />
        </UiField>
        <UiField v-if="selected" :label="selected.name" control-id="continuation-alternative-script">
          <UiTextarea id="continuation-alternative-script" :model-value="selected.content" :rows="8" readonly />
        </UiField>
      </div>
    </div>
    <template #footer>
      <UiButton v-if="selected" variant="ghost" :disabled="busy" @click="removeSelected">
        删除这份备选
      </UiButton>
      <UiButton
        v-if="selected"
        variant="primary"
        :disabled="busy || selected.content === current"
        @click="emit('apply', selected.content)"
      >
        带入脚本正文
      </UiButton>
    </template>
  </ContinuationDialogShell>
</template>

<style scoped>
.continuation-alternatives,
.continuation-alternatives__compare {
  display: grid;
  gap: 12px;
}

.continuation-alternatives__save {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: end;
  gap: 10px;
}

.continuation-alternatives__name {
  margin-bottom: 0;
}

.continuation-alternatives__compare[data-comparing='true'] {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}

@media (--breakpoint-sm-down) {
  .continuation-alternatives__compare[data-comparing='true'] {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
