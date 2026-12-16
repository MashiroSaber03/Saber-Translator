<script setup lang="ts">
import OnlineModelSelect from './OnlineModelSelect.vue'
import { onlineModelProvider, onlineSelection, type OnlineModelChoice } from '@/config/onlineModels'
import { computed, watch, ref } from 'vue'
import FontBuildProgress from '@/components/font-matching/FontBuildProgress.vue'
import { modelLabel, useFontProfiles } from '@/components/font-matching/useFontProfiles'
import UiButton from '@/components/ui/UiButton.vue'
import UiProgressBar from '@/components/ui/UiProgressBar.vue'
import ProductFormSection from '@/components/product/ProductFormSection.vue'
import { useSettingsStore } from '@/stores/settings'
import { VALEN_MODEL_KEYS } from '@/utils/localModelAvailability'

const props = defineProps<{ active: boolean; saving: boolean }>()
const emit = defineEmits<{ openModels: [tab: 'more' | 'online-models'] }>()
const settings = useSettingsStore()
const provider = computed(() => settings.fontMatchingProvider)
const config = computed(() => settings.providerConfigs.fontMatching[provider.value] ?? {})
const localOptions = Object.keys(VALEN_MODEL_KEYS).map(model => ({ value: model, label: model }))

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

watch(() => [props.active, props.saving, provider.value, config.value.modelName, config.value.onlineModelId],
  () => {
    more.value = false
    if (props.active && !props.saving) void refresh()
    else disconnect()
  }, { immediate: true })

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
.font-profiles__line, .font-profiles__buttons { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.font-profiles__line { justify-content: space-between; overflow-wrap: anywhere; }
.font-profiles__hint { margin: 0; color: var(--color-text-supporting); font-size: 13px; line-height: 1.6; }
.font-profiles summary { width: fit-content; cursor: pointer; }
.font-profiles ul { max-height: 144px; overflow: auto; margin: 6px 0 0; padding-left: 18px; overflow-wrap: anywhere; }
.font-profiles [role="alert"] { color: var(--color-status-error); }
</style>
