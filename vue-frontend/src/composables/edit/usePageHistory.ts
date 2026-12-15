import { computed, onBeforeUnmount, ref, watch, type Ref } from 'vue'
import { getPageDocument, type V2PageDocument } from '@/api/v2/content'
import { flushPageDocument, registerPageEditor, saveEditorDocument } from '@/services/pageDocumentPersistence'
import { showToast } from '@/utils/toast'

interface Snapshot { file: Blob; document: V2PageDocument; cost: number }
const MAX_BYTES = 64 * 1024 * 1024
const MAX_ENTRIES = 10

/** Current-page undo only. Reuses the native document and its atomic save entry. */
export function usePageHistory(options: {
  pageId: Readonly<Ref<string | undefined>>
  revision: Readonly<Ref<number | undefined>>
  enabled: Readonly<Ref<boolean>>
  ready: Readonly<Ref<boolean>>
  dirty?: Readonly<Ref<boolean>>
  onRestore: (document: V2PageDocument) => void
}) {
  const busy = ref(false)
  const initializing = ref(false)
  const error = ref('')
  const conflictCount = ref(0)
  const position = ref(-1)
  const length = ref(0)
  let entries: Snapshot[] = []
  let lastRevision: number | undefined
  let generation = 0
  let controller = new AbortController()
  let timer: ReturnType<typeof setTimeout> | undefined
  let capturing: Promise<void> | undefined
  const available = () => options.enabled.value && options.ready.value && !!options.pageId.value

  function resetCapture(clearHistory: boolean): void {
    controller.abort()
    controller = new AbortController()
    clearTimeout(timer)
    capturing = undefined
    if (clearHistory) {
      entries = []; position.value = -1; length.value = 0; lastRevision = undefined
      error.value = ''
    }
  }

  async function record(page: string, signal: AbortSignal, base?: V2PageDocument): Promise<void> {
    if (!base) await flushPageDocument(page)
    if (signal.aborted) return
    const response = await fetch(`/api/v2/pages/${encodeURIComponent(page)}/editor-document`, {
      credentials: 'same-origin', cache: 'no-store', signal: AbortSignal.any([signal, AbortSignal.timeout(15_000)]),
    })
    if (!response.ok) throw new Error('撤销记录加载失败')
    const revision = Number(response.headers.get('X-Document-Revision'))
    const file = await response.blob()
    const document = base ?? await getPageDocument(page, signal)
    if (signal.aborted) return
    if (document.pageId !== page || document.documentRevision !== revision || (!base && revision !== options.revision.value))
      throw new Error('页面版本已变化，无法使用旧撤销记录')
    appendSnapshot(document, file)
  }

  function appendSnapshot(document: V2PageDocument, file: Blob): void {
    const revision = document.documentRevision
    // A no-op flush can leave the UI dirty; only record new committed versions.
    if (revision === lastRevision) return
    const cost = file.size + JSON.stringify(document).length * 2
    if (cost > MAX_BYTES) throw new Error('本页文档较大，已超过 64 MiB 撤销缓存上限')
    entries.splice(position.value + 1)
    entries.push({ file, document, cost })
    let bytes = entries.reduce((sum, entry) => sum + entry.cost, 0)
    while (entries.length > MAX_ENTRIES || bytes > MAX_BYTES) bytes -= entries.shift()!.cost
    position.value = entries.length - 1
    length.value = entries.length
    lastRevision = revision
    error.value = ''
  }

  function report(token: number, reason: unknown): void {
    if (token === generation) error.value = reason instanceof Error ? reason.message : '撤销记录加载失败'
  }

  // A conflict and a remote document opened in fine editing both start a new
  // history. The latter already has the matching native file, even while paused.
  async function resetToBase(document: V2PageDocument, file?: Blob): Promise<void> {
    if (document.pageId !== options.pageId.value) return
    const token = generation
    resetCapture(true)
    try {
      if (file) appendSnapshot(document, file)
      else await record(document.pageId, controller.signal, document)
    } catch (reason) { report(token, reason) }
  }

  function capture(): Promise<void> {
    if (capturing) return capturing
    const page = options.pageId.value, signal = controller.signal
    if (!page || !available() || (!options.dirty?.value && options.revision.value === lastRevision)) return Promise.resolve()
    const promise = record(page, signal).finally(() => { if (capturing === promise) capturing = undefined })
    capturing = promise
    return promise
  }

  function schedule(): void {
    clearTimeout(timer)
    // A background snapshot must not flush the next edit while the user is typing.
    if (!available() || busy.value || options.dirty?.value) return
    const token = generation
    timer = setTimeout(() => { void capture().catch(reason => report(token, reason)) }, 800)
  }

  watch([options.pageId, options.enabled, options.ready], async ([page], previous, onCleanup) => {
    generation++
    resetCapture(page !== previous?.[0])
    // A mode switch pauses observation, not the page's history. Returning from
    // fine editing captures its committed document through the same snapshot path.
    initializing.value = available() && entries.length === 0
    const token = generation
    if (!page || !available()) return
    // This hook runs inside the save loop, so it cannot flush that same save.
    onCleanup(registerPageEditor(page, {
      async captureBase(document) {
        if (token !== generation) return
        conflictCount.value++
        await resetToBase(document)
      },
    }))
    await capture().catch(reason => report(token, reason))
    if (token === generation) initializing.value = false
  }, { immediate: true, flush: 'sync' })
  watch([options.revision, () => options.dirty?.value], schedule)

  async function step(direction: -1 | 1): Promise<void> {
    if (!available() || busy.value || initializing.value) return
    busy.value = true
    clearTimeout(timer)
    const token = generation
    try {
      await capture()
      // A save may have completed while an earlier capture was in flight.
      if (options.revision.value !== lastRevision) await capture()
      if (token !== generation) return
      const next = position.value + direction, snapshot = entries[next]
      if (!snapshot) return
      const response = await saveEditorDocument(options.pageId.value!, lastRevision!, snapshot.file, snapshot.document)
      if (token !== generation) return
      lastRevision = response.document.documentRevision
      position.value = next
      options.onRestore(response.document)
      error.value = ''
    } catch (reason) { showToast(reason instanceof Error ? reason.message : '撤销失败，请重试', 'error') }
    finally { busy.value = false }
  }

  onBeforeUnmount(() => { generation++; controller.abort(); clearTimeout(timer); entries = [] })
  return { busy, initializing, error, resetToBase, conflictCount,
    canUndo: computed(() => position.value > 0 || (length.value > 0 && (options.dirty?.value || options.revision.value !== lastRevision))),
    canRedo: computed(() => !options.dirty?.value && options.revision.value === lastRevision && position.value >= 0 && position.value < length.value - 1),
    undo: () => step(-1), redo: () => step(1) }
}
