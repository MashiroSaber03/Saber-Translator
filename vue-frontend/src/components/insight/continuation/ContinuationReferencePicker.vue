<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import {
  getAvailableImages,
  getOriginalReferenceImages,
  loadMoreAvailableCharacterForms,
  type AvailableImages,
} from '@/api/continuation'
import type { V2ContinuationProject } from '@/api/v2/continuation'
import ReferenceImageSelector from './ReferenceImageSelector.vue'

const props = defineProps<{ bookId: string; project?: V2ContinuationProject | null; maxCount: number; disabled?: boolean; sourceOnly?: boolean; originalAssetOnly?: boolean }>()
const selected = defineModel<string[]>({ default: () => [] })
const sourcePage = defineModel<number>('sourcePage')
const emit = defineEmits<{ error: [message: string] }>()
const visible = ref(false)
const references = ref<AvailableImages>()
const loading = ref(false)
const loadingOlder = ref(false)
const loadingForms = ref(false)
let requestId = 0
const buttonLabel = computed(() => props.sourceOnly ? '选择承接页' : (props.originalAssetOnly ? '选择原作参考图' : '画风参考'))

async function open() {
  reset()
  const id = requestId
  loading.value = true
  try {
    const result = props.project ? await getAvailableImages(props.project) : {
      ...await getOriginalReferenceImages(props.bookId),
      continuation_images: [], character_forms: [], character_forms_cursor: null,
    }
    if (id !== requestId) return
    references.value = result
    visible.value = true
  } catch {
    if (id === requestId) emit('error', '加载参考图失败')
  } finally {
    if (id === requestId) loading.value = false
  }
}

function confirm(tokens: string[]) {
  if (props.sourceOnly) sourcePage.value = tokens.length ? Number(tokens[0]) : undefined
  else selected.value = tokens
}

async function loadOlder() {
  const current = references.value
  if (!current?.original_cursor || loadingOlder.value) return
  const id = requestId
  loadingOlder.value = true
  try {
    const older = await getOriginalReferenceImages(props.bookId, Math.max(0, current.original_cursor - 100))
    if (id !== requestId) return
    const visibleTokens = new Set(current.original_images.map(image => image.token))
    current.original_images = [
      ...older.original_images.filter(image => !visibleTokens.has(image.token)),
      ...current.original_images,
    ]
    current.original_cursor = older.original_cursor
  } catch {
    if (id === requestId) emit('error', '加载更早的原作参考失败')
  } finally {
    if (id === requestId) loadingOlder.value = false
  }
}

async function loadForms() {
  const current = references.value
  if (!props.project || !current || current.character_forms_cursor === null || loadingForms.value) return
  const id = requestId
  loadingForms.value = true
  try {
    const next = await loadMoreAvailableCharacterForms(props.project, current.character_forms_cursor)
    if (id !== requestId) return
    current.character_forms.push(...next.character_forms)
    current.character_forms_cursor = next.next_cursor
  } catch {
    if (id === requestId) emit('error', '加载更多角色参考失败')
  } finally {
    if (id === requestId) loadingForms.value = false
  }
}

function reset() {
  requestId += 1
  visible.value = false
  references.value = undefined
  loading.value = false
  loadingOlder.value = false
  loadingForms.value = false
}

watch([() => props.bookId, () => props.project], reset)
onBeforeUnmount(reset)
</script>

<template>
  <UiButton
    variant="secondary"
    size="sm"
    :aria-label="sourceOnly ? '选择原作承接页' : buttonLabel"
    :title="buttonLabel"
    :disabled="disabled || loading"
    @click="open"
  >
    <UiIcon name="camera" :size="15" />
    <span :class="{ 'continuation-reference-picker__label': !sourceOnly && !originalAssetOnly }">
      {{ loading ? '正在加载…' : buttonLabel }}
    </span>
  </UiButton>
  <ReferenceImageSelector
    v-if="references"
    v-model:visible="visible"
    :max-count="maxCount"
    :source-only="sourceOnly"
    :single-asset="originalAssetOnly"
    :original-images="references.original_images"
    :continuation-images="references.continuation_images"
    :character-forms="references.character_forms"
    :initial-selection="sourceOnly ? (sourcePage ? [String(sourcePage)] : []) : selected"
    :has-older-original-images="references.original_cursor > 0"
    :loading-older-original-images="loadingOlder"
    :has-more-character-forms="references.character_forms_cursor !== null"
    :loading-more-character-forms="loadingForms"
    @confirm="confirm"
    @load-older-originals="loadOlder"
    @load-more-character-forms="loadForms"
  />
</template>

<style scoped>
@media (--breakpoint-sm-down) {
  .continuation-reference-picker__label {
    display: none;
  }
}
</style>
