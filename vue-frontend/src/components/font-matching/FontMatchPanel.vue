<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { useImageStore } from '@/stores/imageStore'
import { useBubbleStore } from '@/stores/bubbleStore'
import { useSettingsStore } from '@/stores/settings'
import ReferenceImageInput from '@/components/common/ReferenceImageInput.vue'
import type { ReferenceSelection } from '@/components/common/referenceImage'
import UiButton from '@/components/ui/UiButton.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import FontBuildProgress from './FontBuildProgress.vue'
import { automaticReference } from './sourceRegion'
import { useFontComparison } from './useFontComparison'
import { matchSummaryLabel, modelLabel, useFontProfiles } from './useFontProfiles'

const props = defineProps<{
  target: 'bubble' | 'page' | 'defaults'
  targetLabel: string
  fontId: string
  selectedText?: string
}>()
const emit = defineEmits<{ apply: [id: string]; close: []; openSettings: [] }>()
const images = useImageStore()
const bubbles = useBubbleStore()
const settings = useSettingsStore()
const page = computed(() => images.currentImage)
const url = computed(() => page.value?.sourceAssetUrl ?? '')
const sourceIndex = ref<number>()
const changedSource = ref(false)
const original = shallowRef<ReferenceSelection>()
const selection = shallowRef<ReferenceSelection>()
const reference = shallowRef<Blob>()
const thumbnail = ref('')
const input = ref<InstanceType<typeof ReferenceImageInput>>()
const editing = ref(false)
const valid = ref(false)
const capturing = ref(false)
const loading = ref(true)
const cropError = ref('')
let disposed = false

const { busy, error, match, stop, progress, candidates, compared, recommended, selected, verify } = useFontComparison()
const { config, coverage, task, busy: managing, error: profileError, refresh, manage, control } = useFontProfiles(saved => {
  if (!disposed && !editing.value && !changedSource.value && !busy.value && !candidates.value.length && saved.profiles?.ready) start()
})

const selectedIndices = computed(() => bubbles.selectedIndices)
const primary = computed(() => bubbles.selectedIndex >= 0 ? bubbles.selectedIndex : undefined)
const targetBubbles = computed(() => props.target === 'page' ? bubbles.bubbles :
  selectedIndices.value.map(i => bubbles.bubbles[i]).filter(b => !!b))
const previewText = computed(() => {
  if (props.selectedText !== undefined) return props.selectedText
  const sample = bubbles.selectedBubble ?? bubbles.bubbles[sourceIndex.value ?? -1]
  if (props.target === 'defaults') return sample?.translatedText ?? ''
  const texts = targetBubbles.value.map(b => b.translatedText)
  return [...new Set([sample?.translatedText, ...texts])].filter(Boolean).join('\n')
})
const current = computed(() => {
  if (!selected.value || selected.value !== props.fontId) return false
  if (props.target !== 'page') return true
  const faces = new Set(targetBubbles.value.flatMap(b => b.richText?.runs.map(r => r.style.postscript_name || r.style.font_family) ?? []))
  return faces.size <= 1 && targetBubbles.value.every(b => b.fontFamily === props.fontId)
})
const canStart = computed(() => !!(config.value?.ready && reference.value && !task.value && !busy.value && !managing.value))
const incomplete = computed(() => (coverage.value?.pending ?? 0) + (coverage.value?.failed ?? 0) > 0)
const referenceLabel = computed(() => {
  if (selection.value?.source instanceof Blob) return '自选参考图'
  if (selection.value !== original.value || sourceIndex.value === undefined) return '原图选区'
  const id = bubbles.bubbles[sourceIndex.value]?.backendBubbleId
  const order = id ? page.value?.readingOrder?.indexOf(id) ?? -1 : -1
  return `原文 · 第 ${(order >= 0 ? order : sourceIndex.value) + 1} 框`
})

// Do not let late results follow the selection, page or saved model to a new target.
watch(() => JSON.stringify([
  page.value?.id, url.value, primary.value, selectedIndices.value, props.selectedText,
  settings.fontMatchingProvider, settings.fontMatchingOcrEngine, settings.fontMatchingPreferredFontIds,
  settings.providerConfigs.fontMatching[settings.fontMatchingProvider],
  targetBubbles.value.map(b => [b.backendBubbleId ?? b.clientMutationId, b.translatedText, b.fontFamily, b.sourceRegion]),
]), () => emit('close'), { flush: 'sync' })

function setImage(blob: Blob, next: ReferenceSelection) {
  if (thumbnail.value) URL.revokeObjectURL(thumbnail.value)
  thumbnail.value = URL.createObjectURL(blob)
  reference.value = blob
  selection.value = next
  editing.value = false
  cropError.value = ''
}

async function locate(index?: number) {
  const fallback = url.value ? { source: url.value } : undefined
  try {
    const found = await automaticReference(url.value, bubbles.bubbles, index)
    if (disposed) return
    if (found) {
      sourceIndex.value = found.index
      original.value = { source: url.value, region: found.region }
      setImage(found.blob, original.value)
      return
    }
  } catch {
    if (disposed) return
    cropError.value = '原图暂不可用，可以上传图片或截图'
  }
  original.value = selection.value = fallback
  editing.value = true
}

function start(partial = false) {
  const data = coverage.value
  if (!reference.value || !data || !canStart.value || !data.ready || (incomplete.value && !partial)) return
  changedSource.value = false
  void match(reference.value, previewText.value, data.revision, partial)
}

async function initialize() {
  loading.value = true
  await Promise.all([refresh(), locate(primary.value)])
  if (disposed) return
  loading.value = false
  start()
}
onMounted(initialize)
onBeforeUnmount(() => {
  disposed = true
  if (thumbnail.value) URL.revokeObjectURL(thumbnail.value)
})

function modify() {
  if (busy.value) stop()
  cropError.value = ''
  editing.value = true
}

async function changeSource() {
  const options = selectedIndices.value
  const next = options[(options.indexOf(sourceIndex.value ?? primary.value ?? -1) + 1) % options.length]
  if (next === undefined) return
  stop()
  candidates.value = []
  reference.value = undefined
  loading.value = true
  sourceIndex.value = next
  changedSource.value = true
  await locate(next)
  if (disposed) return
  loading.value = false
}

async function confirmCrop() {
  const control = input.value
  const next = control?.selection()
  if (!control || !next) return
  try {
    const blob = await control.read()
    if (disposed || input.value !== control) return
    candidates.value = []
    setImage(blob, next)
    start()
  } catch (cause) {
    cropError.value = cause instanceof Error ? cause.message : '请重新框选文字'
  }
}

async function retry() {
  // A retry covers the previously approved model and font set only.
  const revision = error.value && coverage.value?.revision
  stop()
  const saved = await refresh()
  if (!disposed && revision && saved?.profiles?.revision === revision) start(incomplete.value)
}
</script>

<template>
  <div class="match-head">
    <strong>匹配字体</strong>
    <UiIconButton label="关闭匹配" variant="plain" size="sm" @click="emit('close')"><UiIcon name="x" size="16" /></UiIconButton>
  </div>
  <p v-if="loading" class="match-hint" role="status">正在读取原图与字体档案…</p>
  <template v-else-if="config && !config.ready">
    <p class="match-hint">{{ config.message }}</p>
    <UiButton size="sm" variant="primary" @click="emit('openSettings')">前往设置</UiButton>
  </template>
  <template v-else-if="editing && config">
    <p v-if="config?.serviceHost" class="match-hint">{{ modelLabel(config) }} · 仅发送选区裁图和字体样张</p>
    <ReferenceImageInput
      ref="input" :initial="selection" adjustable
      @change="valid = $event" @busy="capturing = $event"
    >
      <template v-if="original" #actions>
        <UiButton size="xs" variant="ghost" :disabled="capturing" @click="input?.load(original)">恢复默认</UiButton>
        <UiButton v-if="!reference && selectedIndices.length > 1" size="xs" variant="link" :disabled="capturing" @click="changeSource">换一个框</UiButton>
      </template>
    </ReferenceImageInput>
    <p v-if="cropError" class="match-error" role="alert">{{ cropError }}</p>
    <div class="match-footer">
      <UiButton size="sm" @click="reference ? editing = false : emit('close')">取消</UiButton>
      <UiButton variant="primary" size="sm" :disabled="!valid || capturing" @click="confirmCrop">
        {{ incomplete || !coverage?.ready ? '使用选区' : reference ? '重新匹配' : '开始匹配' }}
      </UiButton>
    </div>
  </template>
  <template v-else-if="reference">
    <div class="match-reference">
      <img :src="thumbnail" alt="参考文字裁图">
      <div class="match-source">
        <span>{{ referenceLabel }}</span>
        <UiButton
          v-if="selectedIndices.length > 1" size="xs" variant="link"
          :disabled="managing" @click="changeSource"
        >
          换一个框
        </UiButton>
      </div>
      <UiButton size="xs" :disabled="managing" @click="modify">修改</UiButton>
    </div>
    <p v-if="config?.ready" class="match-hint">{{ matchSummaryLabel(config) }}</p>
    <FontBuildProgress v-if="task" :task="task" :disabled="managing" @control="control" />
    <div v-else-if="busy && !candidates.length" class="match-head">
      <span role="status">{{ progress }}</span>
      <UiButton size="xs" variant="ghost" @click="emit('close')">取消匹配</UiButton>
    </div>
    <template v-else-if="candidates.length">
      <div class="match-list" role="group" aria-label="匹配结果">
        <UiButton
          v-for="item in candidates" :key="item.fontId" class="match-option"
          variant="ghost" :disabled="!!item.problem || busy" :aria-pressed="selected === item.fontId"
          @click="selected = item.fontId"
        >
          <span class="match-option__info">
            <span class="match-option__title">
              <strong v-if="item === recommended" class="match-option__tag">推荐</strong>
              <span class="match-option__name" :title="item.name">{{ item.name }}</span>
            </span>
            <span v-if="item.problem" class="match-error">{{ item.problem }}</span>
            <img v-else :src="'data:image/png;base64,' + item.png" :alt="item.name + ' 字体预览'">
          </span>
          <UiIcon v-if="selected === item.fontId" name="check" size="16" />
        </UiButton>
      </div>
      <div class="match-footer">
        <span class="match-hint">{{ targetLabel }} · 匹配 {{ compared }} 款</span>
        <UiButton variant="primary" size="sm" :disabled="!selected || current" :loading="busy" @click="verify(id => emit('apply', id))">
          {{ current ? '已是当前字体' : '应用字体' }}
        </UiButton>
      </div>
    </template>
    <template v-else-if="coverage && (incomplete || !coverage.ready)">
      <p class="match-hint">可用 {{ coverage.ready }} / {{ coverage.total - coverage.unsupported }} 款<span v-if="coverage.unsupported">，另有 {{ coverage.unsupported }} 款不支持</span>。建档后可复用。</p>
      <UiButton v-if="incomplete" variant="primary" size="sm" :loading="managing" @click="changedSource = false; manage('update')">
        {{ coverage.ready ? '补充建立并匹配' : '建立档案并匹配' }}
      </UiButton>
      <UiButton v-if="coverage.ready" variant="ghost" size="sm" :disabled="!canStart" @click="start(true)">仅使用已建档的 {{ coverage.ready }} 款</UiButton>
      <UiButton v-if="!incomplete" size="sm" @click="emit('openSettings')">暂无可匹配字体，前往设置</UiButton>
    </template>
    <UiButton v-else-if="!error && !profileError" size="sm" variant="primary" @click="start()">
      {{ changedSource ? '重新匹配' : '开始匹配' }}
    </UiButton>
  </template>
  <div v-if="(profileError || error) && (!editing || !config)" class="match-head">
    <span class="match-error" role="alert">{{ profileError || error }}</span>
    <UiButton v-if="!busy && !candidates.length" size="xs" @click="retry">重试</UiButton>
  </div>
</template>

<style scoped>
.match-head, .match-footer, .match-reference, .match-option__title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}
.match-head, .match-reference { justify-content: space-between; }
.match-head > strong { font-size: 15px; }
.match-footer { justify-content: flex-end; }
.match-footer .match-hint { flex: 1; }
.match-reference { padding: 8px; border-radius: 8px; background: var(--color-surface-subtle); }
.match-reference img { width: 90px; height: 64px; object-fit: contain; border-radius: 4px; }
.match-source { flex: 1; display: grid; gap: 4px; justify-items: start; }
.match-hint, .match-error { margin: 0; font-size: 12px; line-height: 1.5; overflow-wrap: anywhere; }
.match-hint { color: var(--color-text-supporting); }
.match-error { color: var(--color-status-error); }
.match-list { display: grid; grid-template-columns: minmax(0, 1fr); gap: 6px; }

.match-option {
  --ui-button-padding: 8px 10px;
  --ui-button-border: 1px solid var(--color-border-muted);

  min-width: 0;
  color: var(--color-text-default);
  text-align: left;
}

.match-option[aria-pressed="true"] {
  --ui-button-border: 1px solid var(--color-action-brand);

  color: var(--color-action-brand);
  background: color-mix(in srgb, var(--color-action-brand) 6%, var(--color-surface-base));
}
.match-option__info { flex: 1; min-width: 0; display: grid; gap: 6px; }
.match-option__title { min-width: 0; font-size: 12px; }
.match-option__tag { color: var(--color-action-brand); }
.match-option__name { white-space: nowrap; text-overflow: ellipsis; overflow: hidden; }

.match-option img {
  display: block;
  height: 32px;
  width: 100%;
  object-fit: contain;
  object-position: left;
  mix-blend-mode: multiply;
}

[data-theme="dark"] .match-option img {
  filter: invert(1);
  mix-blend-mode: screen;
}
</style>
