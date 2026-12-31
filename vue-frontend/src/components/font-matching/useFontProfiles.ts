import { computed, onBeforeUnmount, ref, shallowRef } from 'vue'
import { ApiClientError } from '@/api/client'
import {
  buildFontProfiles, clearFontProfiles, getFontMatch, getFontMatchConfiguration,
  type FontMatchConfiguration, type FontMatchStatus, type FontProfileAction,
} from '@/api/v2/fontMatching'
import { jobsApi, TERMINAL_JOB_STATUSES } from '@/api/v2/jobs'
import { confirmProductAction } from '@/composables/useProductConfirm'

export function isTemporaryError(cause: unknown): boolean {
  return cause instanceof ApiClientError && (
    cause.status === 0 || cause.status === 408 || cause.status === 429 || cause.status >= 500
  )
}

export async function followFontJob(
  jobId: string, signal: AbortSignal, update: (status: FontMatchStatus) => void,
): Promise<FontMatchStatus | undefined> {
  let delay = 750
  while (!signal.aborted) {
    try {
      const state = await getFontMatch(jobId, signal)
      if (signal.aborted) return
      update(state)
      if (TERMINAL_JOB_STATUSES.has(state.status)) return state
      delay = state.status === 'interrupted' || state.status === 'paused' ? 2500 : 750
    } catch (error) {
      if (signal.aborted) return
      if (!isTemporaryError(error)) throw error
      delay = Math.min(delay * 2, 8000)
    }
    await new Promise(resolve => setTimeout(resolve, delay))
  }
}

export function modelLabel(config: FontMatchConfiguration) {
  if (!config.serviceHost) return config.model
  const label = { openai: 'OpenAI', jev: 'Jev', gemini_decisions: 'Google' }[config.provider ?? '']
  return [label, config.model, config.serviceHost].filter(Boolean).join(' · ')
}

const SHORT_VALEN_NAMES: Record<string, string> = {
  'Valen-0.8B': 'Valen 0.8B',
  'Valen-2B': 'Valen 2B',
}

const SHORT_OCR_NAMES: Record<string, string> = {
  paddleocr_vl: 'PaddleOCR-VL',
  manga_ocr: 'MangaOCR',
  '48px_ocr': '48px OCR',
  paddle_ocr: 'PP-OCRv6',
}

export function matchSummaryLabel(config: FontMatchConfiguration): string {
  const shortModel = (!config.serviceHost && config.model && SHORT_VALEN_NAMES[config.model])
    ? SHORT_VALEN_NAMES[config.model]
    : modelLabel(config)
  const ocrLabel = config.ocrEngine && config.ocrEngine !== 'none'
    ? (SHORT_OCR_NAMES[config.ocrEngine] ?? config.ocrEngine)
    : ''
  const base = ocrLabel ? `${shortModel} + ${ocrLabel}` : shortModel
  return `${base} · ${config.serviceHost ? '仅发送选区裁图和字体样张' : '本地'}`
}

export function useFontProfiles(onBuilt?: (config: FontMatchConfiguration) => void) {
  const config = shallowRef<FontMatchConfiguration>()
  const coverage = computed(() => config.value?.profiles)
  const task = shallowRef<FontMatchStatus>()
  const busy = ref(false)
  const error = ref('')
  let connection: AbortController | undefined

  function disconnect() {
    connection?.abort()
    connection = undefined
    config.value = task.value = undefined
    busy.value = false
    error.value = ''
  }
  onBeforeUnmount(disconnect)

  async function follow(jobId: string, signal: AbortSignal) {
    const expected = coverage.value?.catalogToken
    try {
      const finished = await followFontJob(jobId, signal, state => { task.value = state })
      if (!finished || !TERMINAL_JOB_STATUSES.has(finished.status)) return
      const saved = await getFontMatchConfiguration(signal)
      if (signal.aborted) return
      config.value = saved
      task.value = undefined
      if (expected !== saved.profiles?.catalogToken) error.value = '模型或字库已变化，请重新确认'
      else if (finished.status === 'completed') onBuilt?.(saved)
      else error.value = finished.error || '建档已停止，已完成的档案可以继续使用'
    } catch (cause) {
      if (!signal.aborted) error.value = cause instanceof Error ? cause.message : '读取建档进度失败'
    }
  }

  async function refresh() {
    disconnect()
    const { signal } = connection = new AbortController()
    try {
      const saved = await getFontMatchConfiguration(signal)
      if (signal.aborted) return
      config.value = saved
      const active = saved.profiles?.active
      if (active) {
        task.value = { status: active.status, progress: null }
        void follow(active.jobId, signal)
      }
      return saved
    } catch (cause) {
      if (!signal.aborted) error.value = cause instanceof Error ? cause.message : '读取字体档案失败'
    }
  }

  async function manage(action: FontProfileAction | 'clear') {
    const info = config.value
    const data = info?.profiles
    const signal = connection?.signal
    if (!info || !data || !signal || busy.value || task.value) return
    const rebuild = action === 'rebuild'
    const clear = action === 'clear'
    const count = rebuild ? data.total : action === 'retry' ? data.failed : data.pending + data.failed
    const requests = rebuild ? data.total * 4 : action === 'retry' ? data.retryRequests : data.estimatedRequests
    const label = modelLabel(info)
    busy.value = true
    error.value = ''
    try {
      if (clear || rebuild || info.serviceHost) {
        const explanation = clear ? '将清除当前模型的所有评分档案，保留字体文件、笔触测量及其他模型的档案。'
          : (rebuild ? '重新建立会替换当前模型的全部档案。' : '') +
            (info.serviceHost
              ? `将发送最多 ${count} 款字体的两份固定样张及各自的局部图，预计最多 ${requests} 次请求。不会上传字体文件。费用未知，以服务商账单为准。`
              : `共检查 ${count} 款字体，仅在此设备上处理。`)
        const accepted = await confirmProductAction({
          title: clear ? '清除当前模型档案？' : rebuild ? '重新建立全部档案？' : '确认在线建档',
          message: `${label}\n${explanation}`, tone: clear || rebuild ? 'danger' : 'primary',
          confirmText: clear ? '清除档案' : '开始建档',
        })
        if (!accepted || signal.aborted) return
      }
      if (clear) {
        await clearFontProfiles(data.revision)
        if (!signal.aborted) await refresh()
      } else {
        const { jobId } = await buildFontProfiles(action, data.revision)
        if (signal.aborted) return
        config.value = { ...info, profiles: { ...data, active: { jobId, status: 'queued' } } }
        task.value = { status: 'queued', progress: null }
        void follow(jobId, signal)
      }
    } catch (cause) {
      if (!signal.aborted) error.value = cause instanceof Error ? cause.message : '操作失败，请刷新后重试'
    } finally {
      if (!signal.aborted) busy.value = false
    }
  }

  async function control(action: 'pause' | 'resume' | 'cancel') {
    const active = coverage.value?.active
    const signal = connection?.signal
    if (!active || !signal || busy.value) return
    busy.value = true
    try {
      const command = action === 'resume' && task.value?.status === 'interrupted' ? 'continue' : action
      await jobsApi[command](active.jobId)
      if (!signal.aborted) await refresh()
    } catch (cause) {
      if (!signal.aborted) error.value = cause instanceof Error ? cause.message : '控制任务失败'
    } finally {
      if (!signal.aborted) busy.value = false
    }
  }

  return { config, coverage, task, busy, error, refresh, disconnect, manage, control }
}
