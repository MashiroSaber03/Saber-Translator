import { defineStore } from 'pinia'
import { ref, computed } from 'vue'

import { useInsightNotes, type NewInsightNoteInput } from './insight/useInsightNotes'
import { useInsightQA } from './insight/useInsightQA'
import { getProviderDefaultModel } from '@/config/aiProviders'
import { modelSelectionValue, onlineModelProvider, type OnlineModelChoice } from '@/config/onlineModels'
import {
  normalizeInsightImageGenConfig,
  normalizeInsightRerankerConfig,
} from './insight/insightConfigDefaults'
import { deepClone } from '@/utils/deepClone'
import { NONTERMINAL_JOB_STATUSES } from '@/api/v2/jobs'

import type {
  AnalysisStatus,
  NoteType,
  StoreAnalysisProgress,
  ChapterInfo,
  QAMessage,
  NoteData,
  NoteUpdateInput,
  StoreVlmConfig,
  StoreLlmConfig,
  StoreEmbeddingConfig,
  StoreRerankerConfig,
  StoreImageGenConfig,
  BatchConfig,
  StoreInsightConfig,
  InsightProviderDrafts,
  InsightSettingsSnapshot,
} from '@/types/insight'

type AnalysisProgress = StoreAnalysisProgress
type VlmConfig = StoreVlmConfig
type LlmConfig = StoreLlmConfig
type EmbeddingConfig = StoreEmbeddingConfig
type RerankerConfig = StoreRerankerConfig
type ImageGenConfig = StoreImageGenConfig
type InsightConfig = StoreInsightConfig

export const useInsightStore = defineStore('insight', () => {
  const currentBookId = ref<string | null>(null)
  const currentTaskId = ref<string | null>(null)
  const analysisStatus = ref<AnalysisStatus>('idle')
  const progress = ref<AnalysisProgress>({ current: 0, total: 0, status: 'idle' })
  const bookTotalPages = ref(0)
  const analyzedPagesCount = ref(0)
  const chapters = ref<ChapterInfo[]>([])
  const selectedPageNum = ref<number | null>(null)
  const isLoading = ref(false)
  const error = ref<string | null>(null)
  const dataRefreshKey = ref(0)

  const notesComposable = useInsightNotes({ currentBookId })
  const qaComposable = useInsightQA()

  const config = ref<InsightConfig>({
    vlm: {
      provider: 'gemini',
      apiKey: '',
      model: 'gemini-2.0-flash',
      baseUrl: '',
      openaiOptions: {
        request: { forceJsonOutput: false, temperature: 0.3 },
        execution: { useStream: true, rpmLimit: 0, transportRetries: 3, businessRetries: 3 },
      },
      imageMaxSize: 0,
    },
    llm: {
      provider: 'gemini',
      apiKey: '',
      model: 'gemini-2.0-flash',
      baseUrl: '',
      openaiOptions: {
        request: { forceJsonOutput: false },
        execution: { useStream: true, rpmLimit: 0, transportRetries: 3, businessRetries: 3 },
      },
    },
    embedding: {
      provider: 'openai',
      apiKey: '',
      model: 'text-embedding-3-small',
      baseUrl: '',
      rpmLimit: 0,
      transportRetries: 3,
      businessRetries: 3,
      timeoutSeconds: 0,
    },
    reranker: normalizeInsightRerankerConfig(),
    imageGen: normalizeInsightImageGenConfig(),
    imageEdit: normalizeInsightImageGenConfig(),
    batch: {
      pagesPerBatch: 5,
      contextBatchCount: 3,
      architecturePreset: 'standard',
      customLayers: [],
    },
    prompts: {},
  })

  const providerConfigs = ref<InsightProviderDrafts>({
    vlm: {},
    llm: {},
    embedding: {},
    reranker: {},
    imageGen: {},
    imageEdit: {},
  })

  const progressPercent = computed(() =>
    progress.value.total === 0 ? 0 : (progress.value.current / progress.value.total) * 100
  )
  const isAnalyzing = computed(() => (
    analysisStatus.value !== 'idle'
    && NONTERMINAL_JOB_STATUSES.has(analysisStatus.value)
  ))
  const analyzedPageCount = computed(() => analyzedPagesCount.value)
  const totalPageCount = computed(() => bookTotalPages.value)

  function clearBookProjection(): void {
    currentTaskId.value = null
    analysisStatus.value = 'idle'
    progress.value = { current: 0, total: 0, status: 'idle' }
    bookTotalPages.value = 0
    analyzedPagesCount.value = 0
    chapters.value = []
    selectedPageNum.value = null
    qaComposable.clearHistory()
    qaComposable.setStreaming(false)
    notesComposable.clearNotes()
    error.value = null
  }

  function setCurrentBook(bookId: string | null): void {
    currentBookId.value = bookId
    clearBookProjection()
  }
  function setAnalysisStatus(status: AnalysisStatus): void {
    analysisStatus.value = status
    progress.value.status = status
  }
  function setCurrentTaskId(taskId: string | null): void {
    currentTaskId.value = taskId
  }
  function updateProgress(current: number, total: number, message?: string): void {
    progress.value = { current, total, status: analysisStatus.value, message }
  }
  function setBookTotalPages(totalPages: number): void {
    bookTotalPages.value = totalPages
  }
  function setAnalyzedPagesCount(count: number): void {
    analyzedPagesCount.value = count
  }
  function setChapters(chapterList: ChapterInfo[]): void {
    chapters.value = chapterList
  }
  function selectPage(pageNum: number | null): void {
    selectedPageNum.value = pageNum
  }
  function triggerDataRefresh(): void {
    dataRefreshKey.value += 1
  }

  function addQAMessage(message: QAMessage): void {
    qaComposable.qaHistory.value.push(message)
  }
  function updateQAMessage(messageId: string, updates: Partial<QAMessage>): void {
    const message = qaComposable.qaHistory.value.find(item => item.id === messageId)
    if (message) Object.assign(message, updates)
  }
  function clearQAHistory(): void {
    qaComposable.clearHistory()
  }
  function removeLoadingMessages(): void {
    qaComposable.qaHistory.value = qaComposable.qaHistory.value.filter(m => !m.isLoading)
  }
  function setStreaming(streaming: boolean): void {
    qaComposable.setStreaming(streaming)
  }
  async function addNote(note: NewInsightNoteInput): Promise<void> {
    await notesComposable.addNote(note)
  }
  async function updateNote(noteId: string, updates: NoteUpdateInput): Promise<void> {
    await notesComposable.updateNote(noteId, updates)
  }
  async function deleteNote(noteId: string): Promise<void> {
    await notesComposable.deleteNote(noteId)
  }
  function setNoteTypeFilter(type: NoteType | 'all'): Promise<void> {
    return notesComposable.setNoteTypeFilter(type)
  }
  async function loadNotesFromAPI(): Promise<void> {
    await notesComposable.loadNotes()
  }
  async function loadMoreNotes(): Promise<void> {
    await notesComposable.loadMoreNotes()
  }
  function loadNoteDetail(noteId: string): Promise<NoteData | null> {
    return notesComposable.loadNoteDetail(noteId)
  }

  function setLoading(loading: boolean): void {
    isLoading.value = loading
  }
  function setError(message: string | null): void {
    error.value = message
  }

  function updateVlmConfig(c: Partial<VlmConfig>): void {
    config.value.vlm = {
      provider: c.provider ?? config.value.vlm.provider,
      onlineModelId: 'onlineModelId' in c ? c.onlineModelId : config.value.vlm.onlineModelId,
      apiKey: c.apiKey ?? config.value.vlm.apiKey,
      model: c.model ?? config.value.vlm.model,
      baseUrl: c.baseUrl ?? config.value.vlm.baseUrl,
      openaiOptions: c.openaiOptions ?? config.value.vlm.openaiOptions,
      imageMaxSize: c.imageMaxSize ?? config.value.vlm.imageMaxSize,
    }
    rememberDraft(providerConfigs.value.vlm, config.value.vlm)
  }
  function updateLlmConfig(c: Partial<LlmConfig>): void {
    config.value.llm = {
      provider: c.provider ?? config.value.llm.provider,
      onlineModelId: 'onlineModelId' in c ? c.onlineModelId : config.value.llm.onlineModelId,
      apiKey: c.apiKey ?? config.value.llm.apiKey,
      model: c.model ?? config.value.llm.model,
      baseUrl: c.baseUrl ?? config.value.llm.baseUrl,
      openaiOptions: c.openaiOptions ?? config.value.llm.openaiOptions,
    }
    rememberDraft(providerConfigs.value.llm, config.value.llm)
  }
  function updateEmbeddingConfig(c: Partial<EmbeddingConfig>): void {
    config.value.embedding = { ...config.value.embedding, ...c }
    rememberDraft(providerConfigs.value.embedding, config.value.embedding)
  }
  function updateRerankerConfig(c: Partial<RerankerConfig>): void {
    config.value.reranker = normalizeInsightRerankerConfig(c, config.value.reranker)
    rememberDraft(providerConfigs.value.reranker, config.value.reranker)
  }
  function updateImageGenConfig(c: Partial<ImageGenConfig>, section: 'imageGen' | 'imageEdit' = 'imageGen'): void {
    config.value[section] = normalizeInsightImageGenConfig(c, config.value[section])
    rememberDraft(providerConfigs.value[section], config.value[section])
  }
  function updateBatchConfig(c: Partial<BatchConfig>): void {
    config.value.batch = { ...config.value.batch, ...c }
  }
  function updatePrompts(prompts: Record<string, string>): void {
    config.value.prompts = { ...prompts }
  }

  function rememberDraft<T extends { provider: string; onlineModelId?: string }>(
    drafts: Record<string, Omit<T, 'provider'>>, current: T,
  ): void {
    const key = modelSelectionValue(current)
    if (key === 'online') return
    const { provider: _provider, ...options } = current
    drafts[key] = deepClone(options)
  }

  function onlineModelDraft<K extends keyof InsightProviderDrafts>(
    section: K, model: OnlineModelChoice, current: InsightConfig[K],
  ): InsightConfig[K] {
    return {
      ...current,
      ...deepClone(providerConfigs.value[section][model.id] ?? {}),
      provider: onlineModelProvider(model.connection.provider),
      onlineModelId: model.id,
      model: model.modelName,
      baseUrl: model.connection.baseUrl,
      apiKey: '',
    }
  }

  function localModelDraft<K extends 'vlm' | 'llm' | 'embedding'>(
    section: K, provider: string, current: InsightConfig[K],
  ): InsightConfig[K] {
    const cached = providerConfigs.value[section][provider]
    return {
      ...current,
      ...(cached ? deepClone(cached) : {
        apiKey: '', model: getProviderDefaultModel(provider, section === 'llm' ? 'chat' : section), baseUrl: '',
      }),
      provider,
      onlineModelId: undefined,
    }
  }

  function getConfigForApi(): InsightSettingsSnapshot {
    return {
      config: deepClone(config.value),
      providerDrafts: deepClone(providerConfigs.value),
    }
  }

  function setConfigFromApi(snapshot: InsightSettingsSnapshot): void {
    config.value = deepClone(snapshot.config)
    providerConfigs.value = deepClone(snapshot.providerDrafts)
  }

  function reset(): void {
    currentBookId.value = null
    clearBookProjection()
    void notesComposable.setNoteTypeFilter('all')
    isLoading.value = false
  }

  return {
    currentBookId,
    currentTaskId,
    analysisStatus,
    progress,
    chapters,
    qaHistory: qaComposable.qaHistory,
    notes: notesComposable.notes,
    selectedPageNum,
    noteTypeFilter: notesComposable.noteTypeFilter,
    isLoading,
    isStreaming: qaComposable.isStreaming,
    error,
    config,
    progressPercent,
    isAnalyzing,
    analyzedPageCount,
    totalPageCount,
    notesNextCursor: notesComposable.nextCursor,
    notesLoading: notesComposable.isLoading,
    notesLoadingMore: notesComposable.isLoadingMore,
    notesError: notesComposable.error,
    setCurrentBook,
    setCurrentTaskId,
    setAnalysisStatus,
    updateProgress,
    setBookTotalPages,
    setAnalyzedPagesCount,
    setChapters,
    selectPage,
    dataRefreshKey,
    triggerDataRefresh,
    addQAMessage,
    updateQAMessage,
    clearQAHistory,
    removeLoadingMessages,
    setStreaming,
    addNote,
    updateNote,
    deleteNote,
    setNoteTypeFilter,
    loadNotesFromAPI,
    loadMoreNotes,
    loadNoteDetail,
    setLoading,
    setError,
    updateVlmConfig,
    updateLlmConfig,
    updateEmbeddingConfig,
    updateRerankerConfig,
    updateImageGenConfig,
    updateBatchConfig,
    updatePrompts,
    getConfigForApi,
    setConfigFromApi,
    onlineModelDraft,
    localModelDraft,
    reset,
  }
})
