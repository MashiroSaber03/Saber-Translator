import { defineStore } from 'pinia'
import { computed, ref, watch } from 'vue'
import {
  cancelLocalModelInstall, getLocalModels, installLocalModels, prepareValenRuntime,
  type LocalModelCatalog, type LocalModelInstallRequest, type LocalModelInstallTask,
} from '@/api/v2/models'
import { useRuntimeStore } from './runtimeStore'

export const useLocalModelsStore = defineStore('localModels', () => {
  const runtime = useRuntimeStore()
  const catalog = ref<LocalModelCatalog>()
  const source = ref<LocalModelInstallRequest['source']>('auto')
  const loading = ref(false)
  const submission = ref<string[] | null>(null)
  const readError = ref('')
  const actionError = ref('')
  const error = computed(() => actionError.value || readError.value)
  const task = computed(() => catalog.value?.task)
  const activeTask = computed(() => {
    const current = task.value
    return current?.status === 'running' || current?.status === 'cancelling' ? current : undefined
  })
  const submitting = computed(() => submission.value !== null)
  const busy = computed(() => submitting.value || !!activeTask.value)
  const progress = computed(() => Math.min(100, Math.round(
    (task.value?.downloadedBytes ?? 0) / Math.max(1, task.value?.totalBytes ?? 0) * 100,
  )))
  let observers = 0
  let request: Promise<void> | undefined
  let timer: ReturnType<typeof setTimeout> | undefined

  function refresh(): Promise<void> | undefined {
    if (request || submitting.value) return request
    clearTimeout(timer)
    loading.value = true
    request = getLocalModels().then(result => {
      catalog.value = result
      runtime.setInstalledModels(result.models.filter(model => model.installed).map(model => model.id))
      readError.value = ''
    }).catch((cause: unknown) => {
      readError.value = cause instanceof Error ? cause.message : '无法读取模型状态'
    }).finally(() => {
      request = undefined
      loading.value = false
      if (observers && !submitting.value && activeTask.value) timer = setTimeout(refresh, 1000)
    })
    return request
  }

  function observe(): () => void {
    observers += 1
    void refresh()
    return () => {
      observers -= 1
      if (!observers) clearTimeout(timer)
    }
  }

  watch(() => runtime.capabilities?.installedModels.join(','), installed => {
    const known = catalog.value?.models.filter(model => model.installed).map(model => model.id).join(',')
    if (observers && known !== installed) void refresh()
  })

  async function run(modelIds: string[], action: () => Promise<LocalModelInstallTask>): Promise<void> {
    if (submitting.value) return
    submission.value = modelIds
    actionError.value = ''
    clearTimeout(timer)
    try {
      await request
      const result = await action()
      if (catalog.value) catalog.value.task = result
    } catch (cause) {
      actionError.value = cause instanceof Error ? cause.message : '无法执行模型管理操作'
    } finally {
      submission.value = null
      if (observers) await refresh()
    }
  }

  function install(modelIds: string[], verify = false, prepareRuntime = false) {
    if (!busy.value) {
      return run(modelIds, () => installLocalModels({
        modelIds, source: source.value, verify, ...(prepareRuntime ? { prepareRuntime } : {}),
      }))
    }
  }

  function prepareValen() {
    if (!busy.value) return run([], prepareValenRuntime)
  }

  function cancel() {
    return run([], cancelLocalModelInstall)
  }

  return { catalog, source, loading, busy, progress, error, submission, submitting, task, activeTask, observe, refresh, install, prepareValen, cancel }
})
