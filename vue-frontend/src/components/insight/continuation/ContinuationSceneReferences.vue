<script setup lang="ts">
import { ref } from 'vue'
import type { V2ContinuationSceneReference } from '@/api/v2/continuation'
import UiButton from '@/components/ui/UiButton.vue'
import UiField from '@/components/ui/UiField.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import UiInput from '@/components/ui/UiInput.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import ContinuationReferencePicker from './ContinuationReferencePicker.vue'

defineProps<{ bookId: string; disabled?: boolean }>()
const emit = defineEmits<{ error: [message: string]; save: [] }>()
const references = defineModel<V2ContinuationSceneReference[]>({ required: true })
const kind = ref<V2ContinuationSceneReference['kind']>('location')
const name = ref('')
const scene = ref('')
const selection = ref<string[]>([])
const editing = ref<V2ContinuationSceneReference>()
const kinds = [{ label: '地点', value: 'location' }, { label: '道具', value: 'prop' }]
const assetUrl = (assetId: string) => `/api/v2/assets/${encodeURIComponent(assetId)}`
const referenceKey = (reference: V2ContinuationSceneReference) => JSON.stringify([
  reference.kind, reference.scene.toLowerCase(), reference.name.toLowerCase(),
])

function add() {
  const assetId = selection.value[0]
  const title = name.value.trim()
  if (!assetId || !title) return
  const entry = { kind: kind.value, name: title, scene: scene.value.trim(), assetId }
  const key = referenceKey(entry)
  const previousKey = editing.value && referenceKey(editing.value)
  if (previousKey && previousKey !== key && references.value.some(item => referenceKey(item) === key)) {
    emit('error', '同一场景下已有同名参考')
    return
  }
  const index = references.value.findIndex(item => referenceKey(item) === (previousKey ?? key))
  references.value = index < 0
    ? [...references.value, entry]
    : references.value.map((item, offset) => offset === index ? entry : item)
  resetForm()
  emit('save')
}

function edit(reference: V2ContinuationSceneReference) {
  editing.value = reference
  kind.value = reference.kind
  name.value = reference.name
  scene.value = reference.scene
  selection.value = [reference.assetId]
}

function resetForm() {
  editing.value = undefined
  name.value = ''
  selection.value = []
}

function remove(index: number) {
  if (editing.value && referenceKey(references.value[index]!) === referenceKey(editing.value)) resetForm()
  references.value = references.value.filter((_, i) => i !== index)
  emit('save')
}
</script>

<template>
  <details class="continuation-scene-references">
    <summary>场景与道具参考<span v-if="references.length">（{{ references.length }}）</span></summary>
    <div v-for="(reference, index) in references" :key="referenceKey(reference)" class="continuation-scene-references__row">
      <UiButton variant="toolbar" size="sm" :disabled="disabled" class="continuation-scene-references__item" @click="edit(reference)">
        <img :src="assetUrl(reference.assetId)" alt="" loading="lazy">
        <span><strong>{{ reference.name }}</strong><small>{{ reference.kind === 'location' ? '地点' : '道具' }} · {{ reference.scene || '整话' }}</small></span>
      </UiButton>
      <UiIconButton :label="`移除${reference.name}参考`" variant="plain" size="sm" :disabled="disabled" @click="remove(index)">
        <UiIcon name="x" :size="14" />
      </UiIconButton>
    </div>
    <div class="continuation-scene-references__fields">
      <UiField variant="settings" label="参考类别" control-id="continuation-scoped-kind">
        <UiSelect id="continuation-scoped-kind" v-model="kind" :options="kinds" size="sm" :disabled="disabled" />
      </UiField>
      <UiField variant="settings" label="参考名称" control-id="continuation-scoped-name">
        <UiInput id="continuation-scoped-name" v-model="name" size="sm" :disabled="disabled" placeholder="如盖章册" />
      </UiField>
    </div>
    <UiField variant="settings" label="适用场景" control-id="continuation-scoped-scene">
      <UiInput id="continuation-scoped-scene" v-model="scene" size="sm" :disabled="disabled" placeholder="与分镜同名，留空适用于整话" />
    </UiField>
    <div class="continuation-scene-references__row">
      <img v-if="selection[0]" :src="assetUrl(selection[0])" alt="待保存的参考图">
      <ContinuationReferencePicker v-model="selection" :book-id="bookId" :max-count="1" original-asset-only :disabled="disabled" @error="emit('error', $event)" />
      <UiButton variant="secondary" size="sm" :disabled="disabled || !name.trim() || !selection.length" @click="add">保存这项参考</UiButton>
      <UiButton v-if="editing" variant="link" size="sm" :disabled="disabled" @click="resetForm">取消编辑</UiButton>
    </div>
  </details>
</template>

<style scoped>
.continuation-scene-references {
  display: grid;
  gap: 8px;
  border-block: 1px solid var(--color-border-muted);
  padding-block: 10px;
}

.continuation-scene-references summary {
  cursor: pointer;
  font-weight: 600;
}

.continuation-scene-references__row,
.continuation-scene-references__fields,
.continuation-scene-references__item {
  display: flex;
  align-items: center;
  gap: 8px;
}

.continuation-scene-references__row {
  flex-wrap: wrap;
  margin-block: 6px;
}

.continuation-scene-references__fields > :last-child,
.continuation-scene-references__item {
  flex: 1;
}

.continuation-scene-references__item {
  justify-content: start;
  min-width: 0;
  text-align: start;
}

.continuation-scene-references__item span {
  display: grid;
  min-width: 0;
}

.continuation-scene-references__item small {
  color: var(--color-text-secondary);
}

.continuation-scene-references img {
  width: 32px;
  height: 42px;
  border-radius: 4px;
  object-fit: cover;
}
</style>
