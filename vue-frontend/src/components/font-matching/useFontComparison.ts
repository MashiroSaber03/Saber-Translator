import { computed, onBeforeUnmount, ref, shallowRef } from 'vue'
import { newIdempotencyKey } from '@/api/v2/content'
import { getFontMatchConfiguration, previewMatchedFonts, startFontMatch, type FontMatchPreview, type FontMatchStatus } from '@/api/v2/fontMatching'
import { jobsApi } from '@/api/v2/jobs'
import { showToast } from '@/utils/toast'
import { followFontJob, isTemporaryError } from './useFontProfiles'

const phases = {
  samples: '准备字体样张', style: '比较风格', attributes: '评估风格属性',
  loading_model: '加载本地模型', reference: '分析参考图', profiles: '建立档案',
  shortlist: '已筛选', whole: '整体复核', matched: '等清晰度复核',
}

export function useFontComparison() {
  const busy = ref(false)
  const error = ref('')
  const progress = ref('')
  const candidates = shallowRef<FontMatchPreview[]>([])
  const recommended = computed(() => candidates.value.find(item => !item.problem))
  const compared = ref(0)
  const selected = ref('')
  let active: AbortController | undefined
  let jobId: string | undefined
  let submission: { key: string; image: Blob; revision: string } | undefined
  let completed: { id: string; revision: string } | undefined

  function cancel(id: string) {
    void jobsApi.cancel(id).catch(() => showToast('未能取消字体匹配，请在任务中心查看', 'warning'))
  }

  function stop() {
    // A cancelled attempt is final. Retain the idempotency key only when
    // admission was uncertain or the preview transport failed.
    if (busy.value && !completed) submission = undefined
    active?.abort()
    active = undefined
    if (jobId) cancel(jobId)
    jobId = undefined
    busy.value = false
    progress.value = ''
    error.value = ''
  }
  onBeforeUnmount(stop)

  function report({ status, progress: p }: FontMatchStatus) {
    if (status === 'paused' || status === 'interrupted') progress.value = '字体匹配已暂停，可在任务中心继续'
    else if (!p) progress.value = '正在等待匹配'
    else if (p.phase === 'shortlist') progress.value = `已筛选出 ${p.done} 款`
    else if (p.phase === 'loading_model') progress.value = phases[p.phase]
    else progress.value = `${phases[p.phase]} · ${p.done} / ${p.total}`
  }

  async function match(image: Blob, text: string, revision: string, partial: boolean) {
    stop()
    const { signal } = active = new AbortController()
    busy.value = true
    candidates.value = []
    selected.value = ''
    progress.value = '正在提交匹配'
    if (submission?.image !== image || submission.revision !== revision) {
      submission = { image, key: newIdempotencyKey(), revision }
      completed = undefined
    }
    try {
      if (!completed) {
        // Always await admission even on close: the reply supplies the ID to cancel.
        const [id] = (await startFontMatch(image, submission.key, revision, partial)).jobIds
        if (!id) throw new Error('后台未接受匹配任务')
        if (signal.aborted) { cancel(id); return }
        jobId = id
        const state = await followFontJob(id, signal, report)
        if (!state || signal.aborted) return
        jobId = undefined
        if (state.status !== 'completed' || !state.result?.candidateIds || state.result.revision !== revision) {
          submission = undefined
          throw new Error(state.error || (state.status === 'cancelled' ? '匹配已取消' : '未能完成两轮复核，请重新匹配'))
        }
        completed = { id, revision }
        compared.value = state.result.validCandidateCount
      }
      progress.value = '正在生成字体预览'
      const { items } = await previewMatchedFonts(completed.id, text, signal)
      if (signal.aborted) return
      candidates.value = items
      selected.value = recommended.value?.fontId ?? ''
    } catch (cause) {
      if (signal.aborted) return
      if (!completed && !isTemporaryError(cause)) submission = undefined
      error.value = cause instanceof Error ? cause.message : '匹配未完成，请重试'
    } finally {
      if (!signal.aborted) busy.value = false
    }
  }

  async function verify(apply: (id: string) => void) {
    const signal = active?.signal
    const id = selected.value
    if (!completed || !signal || !id || busy.value) return
    busy.value = true
    try {
      const saved = await getFontMatchConfiguration(signal)
      if (signal.aborted || selected.value !== id) return
      if (!saved.profiles || saved.profiles.revision !== completed.revision) {
        candidates.value = []
        error.value = '模型、字库或档案已变化，请重新匹配'
        return
      }
      apply(id)
    } catch (cause) {
      if (!signal.aborted) error.value = cause instanceof Error ? cause.message : '核对字体失败，请重试'
    } finally {
      if (!signal.aborted) busy.value = false
    }
  }

  return { busy, progress, error, match, stop, candidates, compared, recommended, selected, verify }
}
