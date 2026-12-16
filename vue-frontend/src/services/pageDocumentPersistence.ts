import { createUuid } from '@/utils/uuid'
import { apiClient } from '@/api/client'
import { confirmProductAction } from '@/composables/useProductConfirm'
import {
  getPageDocument,
  mutatePageDocument,
  type V2PageDocument,
  type V2PageDocumentBatchMutation,
  type V2PageDocumentMutationResponse,
  type V2CompleteBubbleMutationFields,
} from '@/api/v2/content'
import { pageDocumentToBubbles } from '@/adapters/v2ContentAdapter'
import { useBubbleStore } from '@/stores/bubbleStore'
import { useImageStore } from '@/stores/imageStore'
import type { BubbleState } from '@/types/bubble'
import { deepClone } from '@/utils/deepClone'

interface PersistedPageState {
  nativeVersion: number
  savedNativeVersion: number
  debounceResolve: (() => void) | null
  debounceTimer: ReturnType<typeof setTimeout> | null
  defaultFontChanged: boolean
  desiredDefaultFontId: string | null
  desiredPropagateStyleFields: Set<string>
  desiredStylePatch: Record<string, unknown>
  desiredBubbleFields: Record<string, Set<string>>
  desired: BubbleState[]
  desiredVersion: number
  documentRevision: number
  lastError: Error | null
  lastQueuedAt: number
  persisted: BubbleState[]
  promise: Promise<void> | null
  flushRequested: boolean
}

const PAGE_DOCUMENT_TRAILING_MS = 150
const CONTINUOUS_EDIT_TRAILING_MS = 350
const PAGE_DOCUMENT_CACHE_SIZE = 3
const states = new Map<string, PersistedPageState>()

export type PageEditorPort =
  | { save(baseRevision: number): Promise<V2PageDocumentMutationResponse> }
  | { captureBase(document: V2PageDocument): Promise<void> }
const editorPorts = new Map<string, PageEditorPort>()

export function registerPageEditor(pageId: string, port: PageEditorPort): () => void {
  editorPorts.set(pageId, port)
  return () => { if (editorPorts.get(pageId) === port) editorPorts.delete(pageId) }
}

export function queueEditorDocumentSave(pageId: string, revision: number): Promise<void> {
  const state = states.get(pageId)
  if (!state) throw new Error('页面文档尚未加载')
  state.nativeVersion = Math.max(state.nativeVersion, revision)
  return queuePageDocumentMutation(pageId, state.documentRevision, state.desired)
}

function cloneBubbles(bubbles: BubbleState[]): BubbleState[] {
  // Pinia/Vue exposes the current editor state as reactive proxies, which
  // structuredClone rejects. Page documents are JSON values by contract.
  return deepClone(bubbles)
}

function canonical(value: unknown): string {
  return JSON.stringify(value)
}

function bubbleFields(bubble: BubbleState): V2CompleteBubbleMutationFields {
  return {
    originalText: bubble.originalText,
    translatedText: bubble.translatedText,
    textboxText: bubble.textboxText,
    coords: [...bubble.coords],
    ...(bubble.sourceRegion && { sourceRegion: { ...bubble.sourceRegion, coords: [...bubble.sourceRegion.coords] } }),
    polygon: bubble.polygon.map(point => [...point]),
    fontSize: bubble.fontSize,
    textDirection: bubble.textDirection,
    textColor: bubble.textColor,
    fillColor: bubble.fillColor,
    rotationAngle: bubble.rotationAngle,
    position: { ...bubble.position },
    strokeEnabled: bubble.strokeEnabled,
    strokeColor: bubble.strokeColor,
    strokeWidth: bubble.strokeWidth,
    lineSpacing: bubble.lineSpacing,
    inlineAlign: bubble.inlineAlign,
    blockAlign: bubble.blockAlign,
    inpaintMethod: bubble.inpaintMethod,
    autoFgColor: bubble.autoFgColor ? [...bubble.autoFgColor] : null,
    autoBgColor: bubble.autoBgColor ? [...bubble.autoBgColor] : null,
    colorConfidence: bubble.colorConfidence,
    textlines: bubble.textlines.map(line => ({
      polygon: line.polygon.map(point => [...point]),
      direction: line.direction,
      confidence: line.confidence,
    })),
    ocrResult: bubble.ocrResult ? { ...bubble.ocrResult } : null,
    richText: bubble.richText ?? null,
    fontId: bubble.fontFamily,
  }
}

function ensureClientMutationIds(bubbles: BubbleState[]): void {
  for (const bubble of bubbles) {
    if (!bubble.backendBubbleId && !bubble.clientMutationId) {
      bubble.clientMutationId = createUuid()
    }
  }
}

function touchState(pageId: string, state: PersistedPageState): void {
  states.delete(pageId)
  states.set(pageId, state)
}

function evictSettledStates(protectedPageId: string): void {
  if (states.size <= PAGE_DOCUMENT_CACHE_SIZE) return
  for (const [pageId, state] of states) {
    if (states.size <= PAGE_DOCUMENT_CACHE_SIZE) return
    if (pageId === protectedPageId || state.promise || state.lastError) continue
    states.delete(pageId)
  }
}

function changedFields(before: V2CompleteBubbleMutationFields, fields: V2CompleteBubbleMutationFields, requested?: Set<string>) {
  return (Object.keys(fields) as (keyof typeof fields)[]).filter(key =>
    requested?.has(key) || canonical(before[key]) !== canonical(fields[key]))
}

function mutationsFor(
  persisted: BubbleState[],
  desired: BubbleState[],
  requestedFields: Record<string, Set<string>>,
): V2PageDocumentBatchMutation['mutations'] {
  const previous = new Map(
    persisted
      .filter(bubble => bubble.backendBubbleId)
      .map(bubble => [bubble.backendBubbleId!, bubble])
  )
  const currentIds = new Set(
    desired.map(bubble => bubble.backendBubbleId).filter((id): id is string => Boolean(id))
  )
  const mutations: V2PageDocumentBatchMutation['mutations'] = []

  for (const bubble of persisted) {
    const id = bubble.backendBubbleId
    if (id && !currentIds.has(id)) {
      mutations.push({
        bubbleId: id,
        clientMutationId: createUuid(),
        op: 'delete',
      })
    }
  }
  for (const bubble of desired) {
    const id = bubble.backendBubbleId
    const fields = bubbleFields(bubble)
    if (!id) {
      mutations.push({
        clientMutationId: bubble.clientMutationId!,
        ...(bubble.duplicateSourceId ? { sourceBubbleId: bubble.duplicateSourceId } : {}),
        fields,
        op: 'create',
      })
      continue
    }
    const old = previous.get(id)
    if (!old) continue
    const keys = changedFields(bubbleFields(old), fields, requestedFields[id])
    if (keys.length) {
      mutations.push({
        bubbleId: id,
        clientMutationId: createUuid(),
        fields: Object.fromEntries(keys.map(key => [key, fields[key]])),
        op: 'patch',
      })
    }
  }
  return mutations
}

function applyCreatedBubbleIds(
  bubbles: BubbleState[],
  results: V2PageDocumentMutationResponse['mutationResults']
): void {
  const createdIds = new Map(
    results
      .filter(result => result.op === 'create')
      .map(result => [result.clientMutationId, result.bubbleId])
  )
  for (const bubble of bubbles) {
    if (!bubble.clientMutationId) continue
    const backendBubbleId = createdIds.get(bubble.clientMutationId)
    if (!backendBubbleId) continue
    bubble.backendBubbleId = backendBubbleId
    delete bubble.clientMutationId
  }
}

function mergeSavedFields(desired: BubbleState[], sent: BubbleState[], saved: BubbleState[]): void {
  const sentById = new Map(sent.map(bubble => [bubble.backendBubbleId, bubble]))
  const savedById = new Map(saved.map(bubble => [bubble.backendBubbleId, bubble]))
  for (const bubble of desired) {
    if (!bubble.backendBubbleId) continue
    const before = sentById.get(bubble.backendBubbleId)
    const after = savedById.get(bubble.backendBubbleId)
    if (!before || !after) continue
    const dx = bubble.coords[0] - before.coords[0], dy = bubble.coords[1] - before.coords[1]
    if (bubble.coords[2] - before.coords[2] === dx && bubble.coords[3] - before.coords[3] === dy) {
      // A style save can resize point-text bounds. Preserve a later translation
      // relative to those new bounds, without turning it into an unintended resize.
      bubble.coords = after.coords.map((value, i) => value + (i % 2 ? dy : dx)) as BubbleState['coords']
    }
    // Carry native projections (character runs, normalized geometry, etc.) forward
    // only where the user has not made another change while the save was in flight.
    for (const key of Object.keys(after) as (keyof BubbleState)[]) {
      if (canonical(bubble[key]) === canonical(before[key])) {
        Object.assign(bubble, { [key]: deepClone(after[key]) })
      }
    }
  }
}

function isAmbiguousTransportError(error: unknown): boolean {
  return (
    error instanceof Error &&
    'code' in error &&
    error.code === 'network_error' &&
    'status' in error &&
    error.status === 0
  )
}

function hasStyleCommand(state: PersistedPageState): boolean {
  return state.defaultFontChanged || state.desiredPropagateStyleFields.size > 0
    || Object.keys(state.desiredStylePatch).length > 0
}

// Apply only local edits to the latest document, preserving remote additions,
// deletions, layer order and untouched fields. Text and its UTF-8 runs travel together.
async function rebaseDraft(state: PersistedPageState, document: V2PageDocument): Promise<void> {
  const saved = pageDocumentToBubbles(document)
  const merged = new Map(cloneBubbles(saved).map(b => [b.backendBubbleId, b]))
  const local = new Map(state.desired.map(b => [b.backendBubbleId, b]))
  const additions = state.desired.filter(b => !b.backendBubbleId)
  const conflicts: string[] = []
  const version = state.desiredVersion
  for (const [index, base] of state.persisted.entries()) {
    const id = base.backendBubbleId!
    const draft = local.get(id)
    const current = merged.get(id)
    const label = `文本框 ${index + 1}`
    const before = bubbleFields(base)
    if (!draft) {
      if (current && canonical(before) !== canonical(bubbleFields(current))) conflicts.push(`${label} 已被修改，本地将删除它`)
      merged.delete(id)
      continue
    }
    const fields = bubbleFields(draft)
    const changed = new Set(changedFields(before, fields, state.desiredBubbleFields[id]))
    if (!changed.size) continue
    if (!current) {
      conflicts.push(`${label} 已被删除，本地将重新创建它`)
      additions.push({ ...draft, backendBubbleId: undefined })
      continue
    }
    if (changed.has('translatedText') || changed.has('richText')) {
      changed.add('translatedText')
      changed.add('richText')
    }
    const remote = bubbleFields(current)
    if ([...changed].some(key => canonical(remote[key]) !== canonical(before[key])
      && canonical(remote[key]) !== canonical(fields[key]))) {
      conflicts.push(changed.has('translatedText') && current.translatedText !== draft.translatedText
        ? `${label} 已保存「${current.translatedText.slice(0, 60)}」，本地为「${draft.translatedText.slice(0, 60)}」`
        : `${label} 的相同属性已被修改`)
    }
    for (const key of changed) {
      const field = key === 'fontId' ? 'fontFamily' : key
      Object.assign(current, { [field]: draft[field] })
    }
  }
  if (hasStyleCommand(state)) conflicts.push('本地将应用页面样式设置')
  if (conflicts.length) {
    const confirmed = await confirmProductAction({
      title: '页面有其他修改',
      message: `${conflicts.join('。')}。是否使用本地修改覆盖冲突部分？其他已保存内容会保留。`,
      confirmText: '保存本地修改', cancelText: '暂不保存', tone: 'danger',
    })
    if (!confirmed || version !== state.desiredVersion) {
      throw new Error('本地修改已保留，尚未写入。可继续编辑或按 Ctrl+S 处理冲突。')
    }
  }
  ensureClientMutationIds(additions)
  state.desired = [...merged.values(), ...additions]
  state.persisted = saved
  state.documentRevision = document.documentRevision
  publishDocument(document, state.desired, true)
}

async function mutateWithTransportReplay(
  pageId: string,
  command: V2PageDocumentBatchMutation
): Promise<V2PageDocumentMutationResponse> {
  return withDocumentTransportReplay(key => mutatePageDocument(pageId, command, key))
}

export async function withDocumentTransportReplay<T>(submit: (key: string) => Promise<T>): Promise<T> {
  const idempotencyKey = createUuid()
  try {
    return await submit(idempotencyKey)
  } catch (error) {
    if (!isAmbiguousTransportError(error)) throw error
    return submit(idempotencyKey)
  }
}

export function saveEditorDocument(pageId: string, baseRevision: number, file: Blob, snapshot?: V2PageDocument): Promise<V2PageDocumentMutationResponse> {
  const body = new FormData()
  body.append('baseRevision', String(baseRevision))
  body.append('file', file, 'page.pcraft')
  if (snapshot) body.append('snapshot', JSON.stringify(snapshot))
  return withDocumentTransportReplay(key => apiClient.put<V2PageDocumentMutationResponse>(`/api/v2/pages/${encodeURIComponent(pageId)}/editor-document`, body, { headers: { 'Idempotency-Key': key } }))
}

export async function savePageReadingOrder(pageId: string, baseRevision: number, readingOrder: string[]): Promise<void> {
  const { document } = await mutateWithTransportReplay(pageId, { baseRevision, mutations: [], readingOrder })
  registerPageDocument(document)
}

export function registerPageDocument(document: V2PageDocument): BubbleState[] {
  const bubbles = pageDocumentToBubbles(document)
  const existing = states.get(document.pageId)
  const image = useImageStore().images.find(image => image.id === document.pageId)
  // Reads can finish out of order, including reads started before a successful
  // save. Never publish that old projection or replace an unsaved draft with it.
  if (document.documentRevision < Math.max(existing?.documentRevision ?? 0, image?.documentRevision ?? 0)) {
    return cloneBubbles(existing?.desired ?? image?.bubbleStates ?? [])
  }
  if (
    !existing ||
    (!existing.promise && !existing.lastError && canonical(existing.desired) === canonical(existing.persisted))
  ) {
    const state: PersistedPageState = {
      nativeVersion: 0,
      savedNativeVersion: 0,
      debounceResolve: null,
      debounceTimer: null,
      defaultFontChanged: false,
      desiredDefaultFontId: document.defaultFontId ?? null,
      desiredPropagateStyleFields: new Set(),
      desiredStylePatch: {},
      desiredBubbleFields: {},
      desired: cloneBubbles(bubbles),
      desiredVersion: 0,
      documentRevision: document.documentRevision,
      lastError: null,
      lastQueuedAt: 0,
      persisted: cloneBubbles(bubbles),
      promise: null,
      flushRequested: false,
    }
    touchState(document.pageId, state)
    evictSettledStates(document.pageId)
    publishDocument(document, bubbles, false)
    return bubbles
  }
  touchState(document.pageId, existing)
  evictSettledStates(document.pageId)
  return cloneBubbles(existing.desired)
}

function publishDocument(document: V2PageDocument, bubbles: BubbleState[], dirty: boolean): void {
  const images = useImageStore()
  const index = images.images.findIndex(image => image.id === document.pageId)
  if (index < 0) return
  images.updateImageByIndex(index, {
    ...document.pageStyleDefaults,
    ...(document.defaultFontId ? { fontFamily: document.defaultFontId } : {}),
    documentRevision: document.documentRevision,
    hasUnsavedChanges: dirty,
    isManuallyAnnotated: document.isManuallyAnnotated ?? false,
    readingOrder: document.readingOrder ?? null,
  })
  if (images.currentImage?.id === document.pageId) useBubbleStore().setBubbles(bubbles, true)
  else images.updateImageByIndex(index, { bubbleStates: cloneBubbles(bubbles) })
}

export function queuePageDocumentSave(
  pageId: string,
  documentRevision: number,
  bubbles: BubbleState[]
): Promise<void> {
  return queuePageDocumentMutation(pageId, documentRevision, bubbles)
}

export interface PageDocumentStyleMutation {
  bubbleFields?: Record<string, string[]>
  defaultFontId?: string | null
  pageStyleDefaultsPatch?: Record<string, unknown>
  propagateStyleFields?: string[]
}

export function queuePageDocumentMutation(
  pageId: string,
  documentRevision: number,
  bubbles: BubbleState[],
  style: PageDocumentStyleMutation = {}
): Promise<void> {
  const state = states.get(pageId)
  if (!state) {
    throw new Error(`页面文档 ${pageId} 尚未从后端注册`)
  }
  if (
    !Number.isSafeInteger(documentRevision) ||
    documentRevision < 1 ||
    documentRevision !== state.documentRevision
  ) {
    throw new Error(
      `页面文档 ${pageId} 版本已变化：当前为 ${state.documentRevision}，提交版本为 ${documentRevision}`
    )
  }
  ensureClientMutationIds(bubbles)
  touchState(pageId, state)
  state.desired = cloneBubbles(bubbles)
  if (Object.hasOwn(style, 'defaultFontId')) {
    state.defaultFontChanged = true
    state.desiredDefaultFontId = style.defaultFontId ?? null
  }
  Object.assign(state.desiredStylePatch, style.pageStyleDefaultsPatch ?? {})
  for (const [id, fields] of Object.entries(style.bubbleFields ?? {})) {
    const requested = state.desiredBubbleFields[id] ??= new Set()
    for (const field of fields) requested.add(field === 'fontFamily' ? 'fontId' : field)
  }
  for (const field of style.propagateStyleFields ?? []) {
    state.desiredPropagateStyleFields.add(field)
  }
  state.desiredVersion += 1
  state.lastQueuedAt = Date.now()
  state.lastError = null
  if (!state.promise) {
    state.promise = persistLoop(pageId, state).finally(() => {
      state!.promise = null
      evictSettledStates(pageId)
    })
  }
  return state.promise
}

async function persistLoop(pageId: string, state: PersistedPageState): Promise<void> {
  let trailingMs = PAGE_DOCUMENT_TRAILING_MS
  let rebased = false
  try {
    while (true) {
      await waitForTrailingWindow(state, trailingMs)
      const sentVersion = state.desiredVersion
      const nativeVersion = state.nativeVersion
      const nativeDirty = nativeVersion !== state.savedNativeVersion
      const sent = cloneBubbles(state.desired)
      const mutations = nativeDirty ? [] : mutationsFor(state.persisted, sent, state.desiredBubbleFields)
      const sentStylePatch = deepClone(state.desiredStylePatch)
      const sentPropagation = [...state.desiredPropagateStyleFields]
      const sentDefaultFont = state.desiredDefaultFontId
      const sentDefaultFontChanged = state.defaultFontChanged
      if (mutations.length === 0 && !hasStyleCommand(state) && !nativeDirty) {
        // A no-op preview may follow a save while native IDs/geometry are being
        // projected back. Settle on that projection just like a successful write.
        state.desired = cloneBubbles(state.persisted)
        const images = useImageStore()
        const index = images.images.findIndex(image => image.id === pageId)
        if (index >= 0 && images.images[index]?.documentRevision === state.documentRevision)
          images.updateImageByIndex(index, { hasUnsavedChanges: false })
        return
      }
      // A sidebar propagation and editor bubble delta are separate domain
      // commands. Flush the bubble delta first so the backend never has to
      // guess an overwrite order for the same bubble field.
      const sendStyleCommand = mutations.length === 0 && !nativeDirty
      const command: V2PageDocumentBatchMutation = {
        baseRevision: state.documentRevision,
        mutations,
        ...(sendStyleCommand && sentDefaultFontChanged ? { defaultFontId: sentDefaultFont } : {}),
        ...(sendStyleCommand && Object.keys(sentStylePatch).length > 0
          ? {
              pageStyleDefaultsPatch: sentStylePatch,
            }
          : {}),
        ...(sendStyleCommand && sentPropagation.length > 0
          ? {
              propagateStyleFields:
                sentPropagation as V2PageDocumentBatchMutation['propagateStyleFields'],
            }
          : {}),
      }
      const port = editorPorts.get(pageId)
      const inFlightFields = mutations.length ? state.desiredBubbleFields : {}
      if (mutations.length) state.desiredBubbleFields = {}
      let response: V2PageDocumentMutationResponse
      try {
        if (nativeDirty) {
          if (!port || !('save' in port)) throw new Error('精细编辑画布已关闭，请先保存当前修改')
          response = await port.save(state.documentRevision)
        } else {
          response = await mutateWithTransportReplay(pageId, command)
        }
      } catch (error) {
        for (const [id, fields] of Object.entries(inFlightFields)) {
          const pending = state.desiredBubbleFields[id] ??= new Set()
          fields.forEach(field => pending.add(field))
        }
        // A native canvas owns the entire project, even for a sidebar-only
        // change. Rebasing just its bubbles would leave the next upload stale.
        if (rebased || (port && 'save' in port)
          || !(error instanceof Error && 'code' in error && error.code === 'revision_conflict')) throw error
        const latest = await getPageDocument(pageId)
        if (latest.pageId !== pageId || latest.documentRevision <= state.documentRevision) throw error
        await port?.captureBase(latest)
        await rebaseDraft(state, latest)
        rebased = true
        continue
      }
      const document = response.document
      if (nativeDirty) state.savedNativeVersion = nativeVersion
      rebased = false
      applyCreatedBubbleIds(sent, response.mutationResults)
      applyCreatedBubbleIds(state.desired, response.mutationResults)
      const bubbleStore = useBubbleStore()
      const imageStore = useImageStore()
      if (imageStore.currentImage?.id === pageId) {
        applyCreatedBubbleIds(bubbleStore.bubbles, response.mutationResults)
      }
      if (sendStyleCommand) {
        for (const [field, value] of Object.entries(sentStylePatch)) {
          if (canonical(state.desiredStylePatch[field]) === canonical(value)) {
            delete state.desiredStylePatch[field]
          }
        }
        if (sentVersion === state.desiredVersion) {
          for (const field of sentPropagation) {
            state.desiredPropagateStyleFields.delete(field)
          }
        }
        if (
          sentDefaultFontChanged &&
          state.defaultFontChanged &&
          state.desiredDefaultFontId === sentDefaultFont
        ) {
          state.defaultFontChanged = false
        }
      }
      state.documentRevision = document.documentRevision
      state.persisted = pageDocumentToBubbles(document)
      const editedDuringSave = sentVersion !== state.desiredVersion
      if (editedDuringSave) mergeSavedFields(state.desired, sent, state.persisted)
      else state.desired = cloneBubbles(state.persisted)
      publishDocument(document, state.desired, editedDuringSave)
      // Group overlapping edits without delaying an isolated preview or an explicit flush.
      if (sentVersion !== state.desiredVersion) trailingMs = CONTINUOUS_EDIT_TRAILING_MS
      else if (!hasStyleCommand(state) && state.savedNativeVersion === state.nativeVersion) return
    }
  } catch (error) {
    const images = useImageStore()
    const index = images.images.findIndex(image => image.id === pageId)
    if (index >= 0) images.updateImageByIndex(index, { hasUnsavedChanges: true })
    state.lastError = error instanceof Error ? error : new Error('页面文档写入失败')
    throw state.lastError
  } finally {
    if (state.debounceTimer) clearTimeout(state.debounceTimer)
    state.debounceTimer = null
    state.debounceResolve = null
    state.flushRequested = false
  }
}

async function waitForTrailingWindow(state: PersistedPageState, trailingMs: number): Promise<void> {
  while (!state.flushRequested) {
    const remaining = trailingMs - (Date.now() - state.lastQueuedAt)
    if (remaining <= 0) return
    await new Promise<void>(resolve => {
      let settled = false
      const finish = () => {
        if (settled) return
        settled = true
        state.debounceTimer = null
        state.debounceResolve = null
        resolve()
      }
      state.debounceResolve = finish
      state.debounceTimer = setTimeout(finish, remaining)
    })
  }
  state.flushRequested = false
}

export function hasPendingPageDocument(pageId: string): boolean {
  const state = states.get(pageId)
  return Boolean(state?.promise || state?.lastError)
}

export function isPageDocumentRegistered(pageId: string): boolean {
  return states.has(pageId)
}

export function discardPageDocument(pageId: string): boolean {
  const state = states.get(pageId)
  if (!state) return true
  if (state.promise) return false
  states.delete(pageId)
  return true
}

export async function flushPageDocument(pageId: string): Promise<void> {
  const state = states.get(pageId)
  if (!state) return
  if (state.promise) {
    state.flushRequested = true
    if (state.debounceTimer) clearTimeout(state.debounceTimer)
    state.debounceResolve?.()
  }
  if (state.promise) await state.promise
  if (state.lastError) throw state.lastError
}
