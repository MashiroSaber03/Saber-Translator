<script setup lang="ts">
import OnlineModelSelect from './OnlineModelSelect.vue'
import { onlineModelProvider, onlineSelection, type OnlineModelChoice } from '@/config/onlineModels'
import { listV2Fonts } from '@/api/v2/settings'
import { computed, watch, ref } from 'vue'
import FontBuildProgress from '@/components/font-matching/FontBuildProgress.vue'
import { modelLabel, useFontProfiles } from '@/components/font-matching/useFontProfiles'
import UiButton from '@/components/ui/UiButton.vue'
import UiCombobox from '@/components/ui/UiCombobox.vue'
import UiField from '@/components/ui/UiField.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import UiProgressBar from '@/components/ui/UiProgressBar.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import ProductFormSection from '@/components/product/ProductFormSection.vue'
import { useSettingsStore } from '@/stores/settings'
import { VALEN_MODEL_KEYS } from '@/utils/localModelAvailability'

const MAX_PREFERRED_FONTS = 8

const props = defineProps<{ active: boolean; saving: boolean }>()
const emit = defineEmits<{ openModels: [tab: 'more' | 'online-models'] }>()
const settings = useSettingsStore()
const provider = computed(() => settings.fontMatchingProvider)
const config = computed(() => settings.providerConfigs.fontMatching[provider.value] ?? {})
const localOptions = Object.keys(VALEN_MODEL_KEYS).map(model => ({ value: model, label: model }))
const ocrAssistOptions = [
  { value: 'none', label: '关闭（仅使用决策模型）' },
  { value: 'paddleocr_vl', label: 'PaddleOCR-VL（推荐，多语言）' },
  { value: 'manga_ocr', label: 'MangaOCR（日语专用，轻量）' },
  { value: '48px_ocr', label: '48px OCR' },
  { value: 'paddle_ocr', label: 'PaddleOCR PP-OCRv6（多语言）' },
]

const { config: saved, coverage, task, busy, error, refresh, disconnect, manage, control } = useFontProfiles()
const more = ref(false)
const building = computed(() => task.value?.status === 'running' || task.value?.status === 'queued')
const actionLabel = computed(() => {
  const data = coverage.value
  if (!data || !data.updatedAt) return '建立字体风格档案'
  if (data.pending) return `补充建立档案（${data.pending + data.failed}）`
  if (data.failed) return `重试失败项（${data.failed}）`
  return '更新档案'
})

const selectedPreferredFonts = computed(() => {
  const byId = new Map(settings.fontCatalog.map(font => [font.id, font.displayName]))
  return settings.fontMatchingPreferredFontIds.map(id => ({
    id,
    label: byId.get(id) ?? id,
  }))
})

const availablePreferredFontOptions = computed(() => {
  const chosen = new Set(settings.fontMatchingPreferredFontIds)
  return settings.fontCatalog
    .filter(font => !chosen.has(font.id))
    .map(font => ({ value: font.id, label: font.displayName }))
})

async function loadFontsIfNeeded(): Promise<void> {
  if (settings.fontCatalog.length > 0) return
  try {
    const fonts = await listV2Fonts()
    settings.hydrateResourceCatalogs(fonts, settings.promptCatalog)
  } catch {
    // Ignore transient load failures; selected IDs stay visible and editable.
  }
}

watch(() => props.active, active => {
  if (active) void loadFontsIfNeeded()
}, { immediate: true })

watch(
  () => [
    props.active,
    props.saving,
    provider.value,
    config.value.modelName,
    config.value.onlineModelId,
    settings.fontMatchingOcrEngine,
    JSON.stringify(settings.fontMatchingPreferredFontIds),
  ],
  () => {
    more.value = false
    if (props.active && !props.saving) void refresh()
    else disconnect()
  },
  { immediate: true },
)

function addPreferredFont(value: string | number): void {
  const id = String(value).trim()
  if (!id || settings.fontMatchingPreferredFontIds.length >= MAX_PREFERRED_FONTS) return
  if (settings.fontMatchingPreferredFontIds.includes(id)) return
  settings.fontMatchingPreferredFontIds = [...settings.fontMatchingPreferredFontIds, id]
}

function removePreferredFont(id: string): void {
  settings.fontMatchingPreferredFontIds = settings.fontMatchingPreferredFontIds.filter(item => item !== id)
}

function selectOcrEngine(value: string | number): void {
  settings.fontMatchingOcrEngine = String(value)
}

function selectLocal(modelName: string): void {
  settings.providerConfigs.fontMatching.valen = { modelName, customBaseUrl: '' }
  settings.fontMatchingProvider = 'valen'
}

function selectOnlineModel(model: OnlineModelChoice): void {
  const id = onlineModelProvider(model.connection.provider)
  settings.providerConfigs.fontMatching[id] = onlineSelection(model)
  settings.fontMatchingProvider = id
}

</script>

<template>
  <ProductFormSection class="font-matching-section">
    <template #title>字体匹配</template>
    <OnlineModelSelect
      role="font_matching" label="决策模型" input-id="fontMatchProvider"
      :model-id="provider === 'valen' ? undefined : config.onlineModelId"
      :local-provider="provider === 'valen' ? config.modelName : undefined"
      :local-options="localOptions" :local-model-keys="VALEN_MODEL_KEYS"
      @select="selectOnlineModel" @local="selectLocal"
    />
    <UiField
      variant="settings"
      label="同字形比对 OCR"
      control-id="fontMatchOcrEngine"
      hint="先用本地 OCR 读字并用本机字库实时叠图比对，自动识别日漫混排体；缺字或花字时自动回退决策模型"
    >
      <UiSelect
        id="fontMatchOcrEngine"
        :model-value="settings.fontMatchingOcrEngine"
        :options="ocrAssistOptions"
        @change="selectOcrEngine"
      />
    </UiField>
    <UiField
      variant="settings"
      label="首选主力字族"
      control-id="fontMatchPreferredFontAdd"
      hint="命中同类风格（如标黑、标宋）时优先归并至所选字族并保留对应字重，不干扰特色字体；任选字族内一款字重即可涵盖全套字重（最多 8 项）"
    >
      <div class="preferred-fonts">
        <div v-if="selectedPreferredFonts.length" class="preferred-fonts__list" role="list" aria-label="已选首选主力字族">
          <span
            v-for="item in selectedPreferredFonts"
            :key="item.id"
            class="preferred-fonts__chip"
            role="listitem"
          >
            <span class="preferred-fonts__name" :title="item.label">{{ item.label }}</span>
            <UiIconButton
              size="xs"
              variant="plain"
              :label="'移除 ' + item.label"
              @click="removePreferredFont(item.id)"
            >
              <UiIcon name="x" size="14" />
            </UiIconButton>
          </span>
        </div>
        <UiCombobox
          input-id="fontMatchPreferredFontAdd"
          aria-label="添加首选主力字族"
          :model-value="''"
          :options="availablePreferredFontOptions"
          placeholder="添加首选主力字族（如黑体-简繁、宋体-简繁）..."
          :disabled="settings.fontMatchingPreferredFontIds.length >= MAX_PREFERRED_FONTS || !availablePreferredFontOptions.length"
          @change="addPreferredFont"
        />
      </div>
    </UiField>
  </ProductFormSection>

  <ProductFormSection class="font-matching-section">
    <template #title>字体风格档案</template>
    <div class="font-profiles">
      <template v-if="saved && coverage">
        <div class="font-profiles__line">
          <strong>{{ modelLabel(saved) }}</strong>
          <span v-if="!building">{{ coverage.ready }} / {{ coverage.total - coverage.unsupported }} 款可用</span>
        </div>
        <FontBuildProgress v-if="task" :task="task" :disabled="busy" @control="control" />
        <UiProgressBar v-else :value="coverage.ready" :max="coverage.total - coverage.unsupported" label="已建档字体" />
        <div v-if="!building" class="font-profiles__line font-profiles__hint">
          <span>待补 {{ coverage.pending }} · 失败 {{ coverage.failed }} · 不支持 {{ coverage.unsupported }}</span>
          <span>{{ coverage.updatedAt ? '更新于 ' + new Date(coverage.updatedAt).toLocaleString() : '尚未建档' }}</span>
        </div>
        <p class="font-profiles__hint">
          {{ task ? '关闭设置后可在任务中心查看进度。' : '每个模型单独建档，切回可复用。新增或更换字体后只需补充缺少的档案。' }}
          {{ saved.serviceHost ? '在线匹配会向上方服务发送选区裁图和候选样张。' : '本地离线处理。' }}
        </p>
        <details v-if="!building && coverage.issues.length" class="font-profiles__hint">
          <summary>查看未建档原因（{{ coverage.issues.length }}）</summary>
          <ul>
            <li v-for="(issue, index) in coverage.issues" :key="index">{{ issue.name }} · {{ issue.message }}</li>
          </ul>
        </details>
        <div v-if="!task && coverage.total" class="font-profiles__buttons">
          <UiButton
            variant="primary" size="sm" :loading="busy"
            @click="coverage.pending || coverage.failed ? manage('update') : refresh()"
          >
            {{ actionLabel }}
          </UiButton>
          <UiButton v-if="coverage.pending && coverage.failed" size="sm" :disabled="busy" @click="manage('retry')">重试失败项</UiButton>
          <UiButton v-if="coverage.updatedAt" size="sm" variant="ghost" :aria-expanded="more" :disabled="busy" @click="more = !more">
            {{ more ? '收起' : '更多' }}
          </UiButton>
          <template v-if="more">
            <UiButton size="sm" :disabled="busy" @click="manage('rebuild')">重新建立全部档案</UiButton>
            <UiButton variant="plain-danger" size="sm" :disabled="busy" @click="manage('clear')">清除当前模型档案</UiButton>
          </template>
        </div>
        <p v-else-if="!coverage.total" class="font-profiles__hint">字库为空，请先导入字体。</p>
      </template>
      <div v-else-if="saved" class="font-profiles__line">
        <span>{{ saved.message }}</span>
        <UiButton size="sm" @click="emit('openModels', provider === 'valen' ? 'more' : 'online-models')">
          {{ provider === 'valen' ? '模型管理' : '在线模型' }}
        </UiButton>
      </div>
      <span v-else-if="!error" class="font-profiles__hint">{{ saving ? '正在保存模型设置…' : '正在检查字体库…' }}</span>
      <div v-if="error" class="font-profiles__line" role="alert">
        <span>{{ error }}</span>
        <UiButton size="sm" @click="refresh">刷新</UiButton>
      </div>
    </div>
  </ProductFormSection>
</template>

<style scoped>
.font-matching-section {
  --product-form-section-margin-bottom: 14px;
  --product-form-section-padding: 16px;
  --product-form-section-title-margin-bottom: 10px;
}
.font-profiles { display: grid; gap: 10px; font-size: 14px; }
.preferred-fonts { display: grid; gap: 8px; }
.preferred-fonts__list { display: flex; flex-wrap: wrap; gap: 6px; }

.preferred-fonts__chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  max-width: 100%;
  padding: 2px 4px 2px 10px;
  border: 1px solid var(--color-border-muted);
  border-radius: 999px;
  background: var(--color-surface-subtle);
  color: var(--color-text-default);
  font-size: 12px;
  line-height: 1.4;
}

.preferred-fonts__name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.font-profiles__line, .font-profiles__buttons { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.font-profiles__line { justify-content: space-between; overflow-wrap: anywhere; }
.font-profiles__hint { margin: 0; color: var(--color-text-supporting); font-size: 13px; line-height: 1.6; }
.font-profiles summary { width: fit-content; cursor: pointer; }
.font-profiles ul { max-height: 144px; overflow: auto; margin: 6px 0 0; padding-left: 18px; overflow-wrap: anywhere; }
.font-profiles [role="alert"] { color: var(--color-status-error); }
</style>
