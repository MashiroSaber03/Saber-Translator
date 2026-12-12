import { computed, onBeforeUnmount, onMounted, ref, shallowReactive, shallowRef, watch } from 'vue'
import * as api from '@/api/continuation'
import type { V2ContinuationProject } from '@/api/v2/continuation'
import { confirmProductAction } from '@/composables/useProductConfirm'
import { deepClone } from '@/utils/deepClone'
import type { ContinuationState } from './useContinuationState'
import { readWorkspaceMemory, writeWorkspaceMemory } from './workspaceMemory'

export function useContinuationDraft(state: ContinuationState, storageKey: () => string | undefined) {
  const config = computed(() => ({
    page_count: state.pageCount.value,
    style_reference_pages: state.styleRefPages.value,
    continuation_direction: state.continuationDirection.value,
    source_page: state.sourcePage.value,
    editable_dialogue: state.editableDialogue.value,
  }))
  const references = computed(() => ({
    style: state.initialReferenceTokens.value,
    scenes: state.sceneReferences.value,
  }))
  const savedConfig = shallowRef(config.value)
  const savedPageCount = computed(() => savedConfig.value.page_count)
  const savedReferences = ref('')
  const savedScript = ref('')
  const pages = shallowReactive(new Map<number, api.PageContent>())
  const configDirty = computed(() => JSON.stringify(savedConfig.value) !== JSON.stringify(config.value))
  const referencesDirty = computed(() => savedReferences.value !== JSON.stringify(references.value))
  const scriptDirty = computed(() => (state.chapterScript.value?.script_text ?? '') !== savedScript.value)
  const dirty = computed(() => Boolean(pages.size || configDirty.value || referencesDirty.value || scriptDirty.value))
  const removesPages = computed(() => state.pages.value.some(page => page.page_number > state.pageCount.value))
  const isSavingDraft = ref(false)
  const failed = ref(false)
  const inFlight = shallowRef<Promise<boolean> | null>(null)
  let timer: ReturnType<typeof setTimeout> | undefined

  // A new server snapshot changes the revision baseline for the whole draft.
  watch(state.project, () => {
    clearTimeout(timer)
    pages.clear()
    failed.value = false
    savedConfig.value = config.value
    savedReferences.value = JSON.stringify(references.value)
    savedScript.value = state.chapterScript.value?.script_text ?? ''
  }, { immediate: true, flush: 'sync' })

  function saveLocalIdea() {
    const project = state.project.value
    return writeWorkspaceMemory(storageKey(), {
      ...config.value,
      projectId: project?.projectId,
      revision: project?.revision,
    })
  }

  function restoreLocalIdea() {
    const idea = readWorkspaceMemory<typeof config.value & { projectId?: string; revision?: number }>(storageKey())
    if (!idea) return
    const project = state.project.value
    // An idea written before analysis can seed a new draft, never a later episode or an edited draft.
    if (idea.projectId) {
      if (idea.projectId !== project?.projectId || idea.revision !== project.revision) return
    } else if (project && (project.revision > 1 || state.episode.value > 1 || state.chapterScript.value)) {
      return
    }
    state.pageCount.value = idea.page_count
    state.styleRefPages.value = idea.style_reference_pages
    state.continuationDirection.value = idea.continuation_direction
    state.sourcePage.value = idea.source_page
    if (typeof idea.editable_dialogue === 'boolean') state.editableDialogue.value = idea.editable_dialogue
  }

  function schedule() {
    clearTimeout(timer)
    if (state.isLoading.value || state.isSyncingAnalysis.value) return
    if (!state.isDataReady.value) {
      if (configDirty.value) saveLocalIdea()
      else writeWorkspaceMemory(storageKey())
      return
    }
    if (dirty.value) timer = setTimeout(() => void flush(true), 600)
  }
  watch([config, references], schedule, { deep: true })

  function queuePage(page: api.PageContent) {
    pages.set(page.page_number, deepClone(page))
    schedule()
  }

  async function write(project: V2ContinuationProject, automatic: boolean): Promise<boolean> {
    const current = () => state.project.value === project
    for (const [ordinal, snapshot] of [...pages]) {
      const saved = await api.savePage(project, snapshot)
      if (!current()) return false
      // A new keystroke during the request belongs to the next save.
      if (pages.get(ordinal) !== snapshot) continue
      pages.delete(ordinal)
      const page = state.pages.value.find(item => item.page_number === ordinal)
      if (page) {
        page.cast_references = saved.cast_references
        page.lettering_pending = saved.lettering_pending
        if (page.panels) {
          page.dialogue_text = saved.dialogue_text
          page.lettering = saved.lettering
        }
      }
    }
    if (configDirty.value && (!automatic || !removesPages.value)) {
      const value = config.value
      if (removesPages.value && !await confirmProductAction({
        title: '缩短续写草稿',
        message: `保存后会删除第 ${value.page_count + 1} 页及之后的续写分镜和图片。确定缩短吗？`,
        confirmText: '缩短草稿',
        cancelText: '取消',
        tone: 'danger',
      })) return false
      await api.saveConfig(project, value)
      if (!current()) return false
      savedConfig.value = value
      writeWorkspaceMemory(storageKey())
      if (removesPages.value) state.pages.value = state.pages.value.filter(page => page.page_number <= value.page_count)
    }
    if (referencesDirty.value) {
      const value = deepClone(references.value)
      await api.setContinuationReferenceTokens(project, value.style, value.scenes)
      if (!current()) return false
      savedReferences.value = JSON.stringify(value)
    }
    // Changing a script invalidates all page revisions. Keep it an explicit save.
    if (!automatic && scriptDirty.value && state.chapterScript.value) {
      const saved = await api.saveScript(project, { ...state.chapterScript.value })
      if (!current()) return false
      savedScript.value = saved.script_text
      state.chapterScript.value = saved
      if (state.pages.value.length) await state.initializeData()
    }
    return true
  }

  function flush(automatic: boolean): Promise<boolean> {
    clearTimeout(timer)
    const project = state.project.value
    if (!project || !state.isDataReady.value) return Promise.resolve(true)
    if (inFlight.value) {
      return inFlight.value.then(ok => ok && state.project.value === project && flush(automatic))
    }
    if (!dirty.value) return Promise.resolve(true)
    failed.value = false
    inFlight.value = write(project, automatic).catch(error => {
      if (state.project.value === project) {
        failed.value = true
        state.showMessage(`续写草稿保存失败：${error instanceof Error ? error.message : '网络错误'}`, 'error')
      }
      return false
    }).finally(() => { inFlight.value = null })
    return inFlight.value
  }

  async function persistDraft(): Promise<boolean> {
    isSavingDraft.value = true
    try {
      return await flush(false)
    } finally {
      isSavingDraft.value = false
    }
  }

  async function stopAutosave() {
    clearTimeout(timer)
    await inFlight.value
  }

  function warnBeforeUnload(event: BeforeUnloadEvent) {
    if (!state.isDataReady.value || !(dirty.value || inFlight.value)) return
    event.preventDefault()
    event.returnValue = ''
  }
  onMounted(() => window.addEventListener('beforeunload', warnBeforeUnload))
  onBeforeUnmount(() => {
    window.removeEventListener('beforeunload', warnBeforeUnload)
    clearTimeout(timer)
    if (pages.size && !failed.value) void flush(true)
  })

  const saveStatus = computed(() => {
    if (inFlight.value) return 'saving'
    if (!dirty.value) return 'saved'
    if (failed.value) return 'failed'
    if (removesPages.value) return 'confirm'
    return 'pending'
  })

  return {
    queuePage, persistDraft, stopAutosave, restoreLocalIdea, saveLocalIdea,
    savedPageCount, savedScript, scriptDirty, isSavingDraft, saveStatus,
  }
}
