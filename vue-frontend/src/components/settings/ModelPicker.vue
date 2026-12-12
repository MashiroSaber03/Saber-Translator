<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { UiSelectValue } from '@/components/ui/selectTypes'
import type { OnlineModelChoice } from '@/config/onlineModels'
import { usePublicUserAccess } from '@/composables/usePublicUserAccess'
import { useLocalModelsStore } from '@/stores/localModelsStore'
import { useRuntimeStore } from '@/stores/runtimeStore'
import { requiredLocalModels, type ManagedModelKey, type ManagedModelKeys } from '@/utils/localModelAvailability'
import ModelPickerPanel from './ModelPickerPanel.vue'
import type { ModelPickerOption, ModelPickerProps } from './modelPickerTypes'

const props = defineProps<ModelPickerProps & {
  localModelKeys?: ManagedModelKeys
  requiredModels?: readonly ManagedModelKey[]
}>()
const emit = defineEmits<{
  open: []
  add: []
  retry: []
  select: [model: OnlineModelChoice]
  local: [value: UiSelectValue]
}>()

const access = usePublicUserAccess()
const runtime = useRuntimeStore()
const localModels = useLocalModelsStore()
const open = ref(false)
const watchesCatalog = computed(() => open.value && !!props.localModelKeys && !access.restricted())
const panelProps = computed(() => {
  const { localModelKeys: _keys, localOptions: _options, requiredModels: _required, ...rest } = props
  return rest
})
const options = computed(() => open.value ? props.localOptions?.map(localRow) : props.localOptions)

watch(watchesCatalog, (active, _previous, cleanup) => {
  if (active) cleanup(localModels.observe())
})

function onOpen() {
  open.value = true
  emit('open')
}

function localRow(option: ModelPickerOption): ModelPickerOption {
  const key = props.localModelKeys?.[String(option.value)]
  if (!key) return option
  const models = [key, ...(props.requiredModels ?? [])]
  if (models.some(model => !access.modelPermitted(model))) {
    return { ...option, disabled: true, state: '管理员已关闭' }
  }
  const restricted = access.restricted()
  const installed = runtime.capabilities?.installedModels ?? []
  const required: string[] = [...new Set(models.flatMap(requiredLocalModels))]
  const missing = required.filter(id => !installed.includes(id))
  const active = restricted ? undefined : localModels.activeTask
  const installing = !active?.verify && active?.modelIds.some(id => required.includes(id) && !active.results[id])
  if (!missing.length && !installing) return option

  const row: ModelPickerOption = { ...option, disabled: true }
  if (restricted) {
    return { ...row, state: '需管理员安装' }
  }

  if (localModels.submission?.some(id => missing.includes(id))) return { ...row, state: '正在启动…' }
  if (active && installing) {
    const downloadLabel = active.modelIds.includes(key) ? '下载中' : '下载配套模型'
    const state = active.status === 'cancelling' ? '正在取消…'
      : !active.currentModelId || !required.includes(active.currentModelId) ? '等待安装'
      : active.phase === 'extracting' ? '正在解压…'
      : active.phase === 'verifying' ? '正在校验…' : `${downloadLabel} ${localModels.progress}%`
    return { ...row, state }
  }
  if (!localModels.catalog) return { ...row, state: localModels.loading ? '正在读取安装状态…' : '安装状态未知' }

  const task = localModels.task
  const problem = missing.map(id => task?.results[id]?.error).find(Boolean)
  const missingModels = localModels.catalog.models.filter(model => missing.includes(model.id))
  const companionModels = missingModels.filter(model => model.id !== key).map(model => model.label)
  const partial = missingModels.some(model => model.partialBytes)
  const title = companionModels.length ? `还需下载 ${companionModels.join('、')}` : undefined
  return {
    ...row,
    problem: problem || undefined,
    state: title,
    action: {
      label: problem ? '重试' : partial ? '继续下载' : '下载',
      title,
      disabled: localModels.busy,
      run: () => { void localModels.install(missing) },
    },
  }
}

</script>

<template>
  <ModelPickerPanel
    v-bind="panelProps" :local-options="options" :show-local-group="!!localModelKeys"
    :local-error="watchesCatalog ? localModels.error : undefined"
    :retry-local="localModels.readError ? localModels.refresh : undefined"
    @open="onOpen" @retry="emit('retry')" @close="open = false" @add="emit('add')"
    @select="emit('select', $event)" @local="emit('local', $event)"
  />
</template>
