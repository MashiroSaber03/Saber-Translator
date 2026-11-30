<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { UiSelectValue } from '@/components/ui/selectTypes'
import type { OnlineModelChoice } from '@/config/onlineModels'
import { usePublicUserAccess } from '@/composables/usePublicUserAccess'
import { useLocalModelsStore } from '@/stores/localModelsStore'
import { useRuntimeStore } from '@/stores/runtimeStore'
import { requiredLocalModels, requiresValenRuntime, type ManagedModelKey, type ManagedModelKeys } from '@/utils/localModelAvailability'
import ModelPickerPanel from './ModelPickerPanel.vue'
import type { ModelPickerOption, ModelPickerProps } from './modelPickerTypes'

const props = defineProps<ModelPickerProps & {
  localModelKeys?: ManagedModelKeys
  requiredModels?: readonly ManagedModelKey[]
}>()
const emit = defineEmits<{
  open: []
  add: []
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
  const prepareRuntime = requiresValenRuntime(key) && (restricted ? !!option.disabled : !localModels.catalog?.valenRuntimeReady)
  const active = restricted ? undefined : localModels.activeTask
  const installing = !active?.verify && active?.modelIds.some(id => required.includes(id) && !active.results[id])
  if (!missing.length && !prepareRuntime && !installing) return option

  const row: ModelPickerOption = { ...option, disabled: true }
  if (restricted) {
    return { ...row, state: missing.length ? '需管理员安装' : '需管理员准备推理环境' }
  }

  if (localModels.submission?.some(id => missing.includes(id))) return { ...row, state: '正在启动…' }
  if (active?.phase === 'preparing_runtime' && prepareRuntime && !missing.length) {
    return { ...row, state: '正在准备推理环境…' }
  }
  if (active && installing) {
    const downloadLabel = active.modelIds.includes(key) ? '下载中' : '下载依赖'
    const state = active.status === 'cancelling' ? '正在取消…'
      : !active.currentModelId || !required.includes(active.currentModelId) ? '等待安装'
      : active.phase === 'extracting' ? '正在解压…'
      : active.phase === 'verifying' ? '正在校验…' : `${downloadLabel} ${localModels.progress}%`
    return { ...row, state }
  }
  if (!localModels.catalog) return { ...row, state: localModels.loading ? '正在读取安装状态…' : '安装状态未知' }

  const task = localModels.task
  const problem = missing.map(id => task?.results[id]?.error).find(Boolean)
    || (prepareRuntime && task?.phase === 'preparing_runtime' ? task.error : undefined)
  const missingModels = localModels.catalog.models.filter(model => missing.includes(model.id))
  const dependencies = missingModels.filter(model => model.id !== key).map(model => model.label)
  const partial = missingModels.some(model => model.partialBytes)
  const title = prepareRuntime ? 'Valen 推理环境需要 Python 3.12'
    : dependencies.length ? `所需依赖 ${dependencies.join('、')}` : undefined
  return {
    ...row,
    problem: problem || undefined,
    state: title,
    action: {
      label: problem ? '重试' : !missing.length ? '准备环境' : partial ? '继续下载' : '下载',
      title,
      disabled: localModels.busy,
      run: () => {
        if (missing.length) void localModels.install(missing, false, prepareRuntime)
        else void localModels.prepareValen()
      },
    },
  }
}

</script>

<template>
  <ModelPickerPanel
    v-bind="panelProps" :local-options="options" :show-local-group="!!localModelKeys"
    :local-error="watchesCatalog ? localModels.error : undefined"
    @open="onOpen" @close="open = false" @add="emit('add')"
    @select="emit('select', $event)" @local="emit('local', $event)"
  />
</template>
