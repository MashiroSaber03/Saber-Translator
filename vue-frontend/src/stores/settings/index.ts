import { defineStore } from 'pinia'
import { ref, watch } from 'vue'
import type { TextStyleSettings, TranslationSettings } from '@/types/settings'
import { modelSelectionValue, onlineModelProvider } from '@/config/onlineModels'
import { STORAGE_KEY_THEME } from '@/constants'
import {
  getV2Settings,
  saveV2SettingsTransaction,
  type V2CredentialEdit,
  type V2CredentialSummary,
  type V2ExportPreferences,
  type V2Font,
  type V2Prompt,
  type V2ProviderSettingMutation,
  type V2ProviderSettingEntry,
  type V2SettingsDocument,
  type V2SettingsTransaction,
  type V2SettingsTransactionResult,
  type V2WorkflowPreferences,
  updateV2WorkflowPreferences,
} from '@/api/v2/settings'
import { deepClone } from '@/utils/deepClone'
import {
  appendProviderSettingChange,
  boundProviderCredential,
  mergeCredentialSummaries,
  providerKeyField,
  providerSettingIdentity,
  sameSettingValue,
} from '@/utils/providerSettings'
import { prepareBrowserCredentialTransaction } from '@/services/browserCredentials'
import {
  normalizeTextStyleSettings,
  parseCompleteTextStyleSettings,
} from '@/defaults/textStyleDefaults'

import type { ProviderConfigsCache } from './types'
import {
  createDefaultSettings,
} from './defaults'
import {
  parseCurrentExportPreferences,
  parseCurrentSettings,
  parseCurrentWorkflowPreferences,
} from './schema'
import { useThemePreference } from './useThemePreference'
import { proofreadingProviderDomain } from './proofreadingIdentity'
import { modelSections, persistModelSelections, sanitizedSettingsPayload } from './modelBindings'
import { useOnlineModelsStore } from '../onlineModelsStore'
import {
  useOcrSettings,
  useTranslationSettings,
  useDetectionSettings,
  useHqTranslationSettings,
  usePluginAgentSettings,
  useProofreadingSettings,
  usePromptsSettings,
  useMiscSettings,
} from './modules'

type ProviderCacheDomain = keyof ProviderConfigsCache

const PROVIDER_DOMAIN_BY_CACHE: Record<ProviderCacheDomain, string> = {
  translation: 'translation',
  hqTranslation: 'hq',
  pluginAgent: 'plugin_agent',
  aiVisionOcr: 'ai_vision_ocr',
  fontMatching: 'font_matching',
}

const CACHE_BY_PROVIDER_DOMAIN = Object.fromEntries(
  Object.entries(PROVIDER_DOMAIN_BY_CACHE).map(([cache, domain]) => [domain, cache]),
) as Record<string, ProviderCacheDomain>

const CHAPTER_WORK_STATE_KEYS = [
  'ocrEngine',
  'textDetector',
  'minTextBlockAreaPercent',
  'enableAuxYoloDetection',
  'auxYoloConfThreshold',
  'auxYoloOverlapThreshold',
  'enableSaberYoloRefine',
  'saberYoloRefineOverlapThreshold',
  'baiduOcr',
  'paddleOcrVl',
  'aiVisionOcr',
  'hybridOcr',
  'translation',
  'targetLanguage',
  'translatePrompt',
  'useTextboxPrompt',
  'textboxPrompt',
  'hqTranslation',
  'proofreading',
  'boxExpand',
  'preciseMask',
  'showDetectionDebug',
  'parallel',
  'removeTextWithOcr',
  'lamaDisableResize',
  'lamaRegionalInpainting',
] as const satisfies readonly (keyof TranslationSettings)[]
const CHAPTER_WORK_STATE_KEY_SET = new Set<string>(CHAPTER_WORK_STATE_KEYS)

const CHAPTER_SECRET_KEYS = new Set([
  'apikey',
  'secretkey',
  'secret',
  'token',
  'password',
  'credentialversionid',
  'onlinemodelid',
])

function scrubChapterWorkState(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(scrubChapterWorkState)
  if (!value || typeof value !== 'object') return value
  return Object.fromEntries(
    Object.entries(value as Record<string, unknown>)
      .filter(([key]) => !CHAPTER_SECRET_KEYS.has(
        key.toLowerCase().replaceAll(/[^a-z0-9]/g, ''),
      ))
      .map(([key, child]) => [key, scrubChapterWorkState(child)]),
  )
}

function mergeObjects(
  base: Record<string, unknown>,
  override: Record<string, unknown>,
): Record<string, unknown> {
  const result = deepClone(base)
  for (const [key, value] of Object.entries(override)) {
    const current = result[key]
    result[key] = (
      current
      && value
      && typeof current === 'object'
      && typeof value === 'object'
      && !Array.isArray(current)
      && !Array.isArray(value)
    )
      ? mergeObjects(
          current as Record<string, unknown>,
          value as Record<string, unknown>,
        )
      : deepClone(value)
  }
  return result
}

function emptyProviderConfigs(): ProviderConfigsCache {
  return {
    translation: {},
    hqTranslation: {},
    pluginAgent: {},
    aiVisionOcr: {},
    fontMatching: {},
  }
}

function withoutApiKey<T extends Record<string, unknown>>(value: T): Omit<T, 'apiKey'> {
  const { apiKey: _apiKey, ...payload } = value
  return payload
}

function proofreadingProviderPayload(
  round: TranslationSettings['proofreading']['rounds'][number],
): Record<string, unknown> {
  const {
    apiKey: _apiKey,
    id: _id,
    name: _name,
    provider: _provider,
    ...payload
  } = deepClone(round)
  return payload as unknown as Record<string, unknown>
}

function parseBackendTranslationPayload(
  value: Record<string, unknown>,
  textStyle: TextStyleSettings,
): TranslationSettings | null {
  const payload = {
    ...deepClone(value),
    textStyle: deepClone(textStyle),
  } as Record<string, unknown>
  for (const key of [
    'translation',
    'hqTranslation',
    'pluginAgent',
    'aiVisionOcr',
  ]) {
    const section = payload[key]
    if (section && typeof section === 'object' && !Array.isArray(section)) {
      (section as Record<string, unknown>).apiKey = ''
    }
  }
  const baidu = payload.baiduOcr
  if (baidu && typeof baidu === 'object' && !Array.isArray(baidu)) {
    const section = baidu as Record<string, unknown>
    section.apiKey = ''
    section.secretKey = ''
  }
  const proofreading = payload.proofreading
  if (
    proofreading
    && typeof proofreading === 'object'
    && !Array.isArray(proofreading)
  ) {
    const rounds = (proofreading as Record<string, unknown>).rounds
    if (Array.isArray(rounds)) {
      (proofreading as Record<string, unknown>).rounds = rounds.map(round => (
        round && typeof round === 'object' && !Array.isArray(round)
          ? { ...round, apiKey: '' }
          : round
      ))
    }
  }
  return parseCurrentSettings(payload)
}

function credentialIdentity(domain: string, provider: string): string {
  return `${domain}\u0000${provider}`
}

function credentialText(
  credentials: V2CredentialSummary[],
  stored: V2ProviderSettingEntry | undefined,
  domain: string,
  provider: string,
  field: string,
): string {
  const value = boundProviderCredential(credentials, stored, domain, provider)?.secret[field]
  return typeof value === 'string' ? value : ''
}

export const useSettingsStore = defineStore('settings', () => {
  const settings = ref<TranslationSettings>(createDefaultSettings())
  // Global defaults and the active page style have different persistence
  // owners. Keeping them separate prevents a settings reload from resetting
  // the translation sidebar or writing global defaults into the current page.
  const textStyleDefaults = ref<TextStyleSettings>(
    normalizeTextStyleSettings(settings.value.textStyle),
  )
  const themePreference = useThemePreference(STORAGE_KEY_THEME)
  const { theme, effectiveTheme, setTheme, toggleTheme, loadThemeFromStorage } = themePreference
  const providerConfigs = ref<ProviderConfigsCache>(emptyProviderConfigs())
  const fontMatchingProvider = ref('')
  const fontMatchingOcrEngine = ref('none')
  const fontMatchingPreferredFontIds = ref<string[]>([])
  const credentialSummaries = ref<V2CredentialSummary[]>([])
  const fontCatalog = ref<V2Font[]>([])
  const promptCatalog = ref<V2Prompt[]>([])
  const workflowPreferences = ref<V2WorkflowPreferences>({
    rememberWorkflowModeEnabled: false,
    lastWorkflowMode: 'translate-current',
  })
  const exportPreferences = ref<V2ExportPreferences>({
    preserveOriginalFilenames: false,
    imageFormat: 'jpeg',
  })
  const isBackendReady = ref(false)
  const backendError = ref<string | null>(null)

  let settingsRevision = 0
  let textStyleDefaultsRevision = 0
  let workflowPreferencesRevision = 0
  let exportPreferencesRevision = 0
  let fontMatchingRevision = 0
  let providerEntries = new Map<string, V2ProviderSettingEntry>()
  const savedPayloads = new Map<string, Record<string, unknown>>()
  let loadPromise: Promise<boolean> | null = null
  let activeChapterWorkState: {
    chapterId: string
    payload: Record<string, unknown>
  } | null = null

  const ocrModule = useOcrSettings(
    settings,
    providerConfigs,
  )

  const translationModule = useTranslationSettings(
    settings,
    providerConfigs,
  )

  const detectionModule = useDetectionSettings(settings)

  const hqTranslationModule = useHqTranslationSettings(
    settings,
    providerConfigs,
  )

  const pluginAgentModule = usePluginAgentSettings(
    settings,
    providerConfigs,
  )

  const proofreadingModule = useProofreadingSettings(settings)
  const promptsModule = usePromptsSettings(settings)
  const miscModule = useMiscSettings(settings)

  const onlineModels = useOnlineModelsStore()
  watch(() => onlineModels.lastRemoval, removed => {
    if (!removed) return
    // Only advance revisions we actually held. A newer edit from a different
    // settings window must still conflict rather than being overwritten.
    for (const { domain, revision, bookId, chapterId } of removed.unbound) {
      if (bookId || chapterId) continue
      if (domain === 'translation' && settingsRevision + 1 === revision) settingsRevision = revision
      if (domain === 'font_matching' && fontMatchingRevision + 1 === revision) fontMatchingRevision = revision
    }
    for (const [identity, entry] of providerEntries) {
      if (removed.ids.has(providerSettingIdentity(entry))) providerEntries.delete(identity)
    }
    for (const cache of Object.values(providerConfigs.value)) {
      for (const [key, entry] of Object.entries(cache)) {
        if (entry.onlineModelId && removed.ids.has(entry.onlineModelId)) delete cache[key]
      }
    }
    for (const [, section] of modelSections(settings.value)) {
      if (!section.onlineModelId || !removed.ids.has(section.onlineModelId)) continue
      delete section.onlineModelId
      if ('modelName' in section) {
        section.modelName = ''
        section.customBaseUrl = ''
      }
    }
  }, { flush: 'sync' })

  function initSettings(): void {
    loadThemeFromStorage()
  }

  function applyBackendDocument(document: V2SettingsDocument): void {
    // Reloading the global document must not roll an active chapter back to the
    // snapshot captured when the translation page first opened. Settings edited
    // in the modal are already the current chapter work state, while the
    // debounced chapter-memory write may still be in flight.
    const currentChapterWorkState = activeChapterWorkState
      ? chapterWorkStatePayload()
      : null
    const currentPageTextStyle = activeChapterWorkState
      ? deepClone(settings.value.textStyle)
      : null
    const translationEntry = document.settings.find(row => row.domain === 'translation')
    const textStyleDefaultsEntry = document.settings.find(
      row => row.domain === 'text_style_defaults',
    )
    const workflowPreferencesEntry = document.settings.find(
      row => row.domain === 'workflow_preferences',
    )
    const exportPreferencesEntry = document.settings.find(
      row => row.domain === 'export_preferences',
    )
    const fontMatchingEntry = document.settings.find(row => row.domain === 'font_matching')
    fontMatchingProvider.value = String(fontMatchingEntry?.payload.provider ?? '')
    const rawFontOcr = fontMatchingEntry?.payload.ocrEngine
    fontMatchingOcrEngine.value = typeof rawFontOcr === 'string' ? rawFontOcr : 'none'
    const rawPreferredFonts = fontMatchingEntry?.payload.preferredFontIds
    const parsedPreferredFonts: string[] = []
    if (Array.isArray(rawPreferredFonts)) {
      const seenPreferred = new Set<string>()
      for (const item of rawPreferredFonts) {
        if (typeof item === 'string') {
          const fid = item.trim()
          if (fid && !seenPreferred.has(fid)) {
            seenPreferred.add(fid)
            parsedPreferredFonts.push(fid)
          }
        }
      }
    }
    fontMatchingPreferredFontIds.value = parsedPreferredFonts
    fontMatchingRevision = fontMatchingEntry?.revision ?? 0
    const fontModelId = fontMatchingEntry?.payload.onlineModelId
    const savedFontPayload: Record<string, unknown> = { provider: modelSelectionValue({
      provider: fontMatchingProvider.value, onlineModelId: typeof fontModelId === 'string' ? fontModelId : undefined,
    }) }
    if (typeof rawFontOcr === 'string') savedFontPayload.ocrEngine = rawFontOcr
    if (Array.isArray(rawPreferredFonts)) savedFontPayload.preferredFontIds = parsedPreferredFonts
    savedPayloads.set('font_matching', savedFontPayload)
    if (!translationEntry) {
      throw new Error('后端翻译设置缺失')
    }
    if (!textStyleDefaultsEntry) {
      throw new Error('后端文字样式默认设置缺失')
    }
    if (!workflowPreferencesEntry) {
      throw new Error('后端工作流偏好设置缺失')
    }
    if (!exportPreferencesEntry) {
      throw new Error('后端导出偏好设置缺失')
    }
    let parsedTextStyleDefaults: TextStyleSettings
    try {
      parsedTextStyleDefaults = parseCompleteTextStyleSettings(
        textStyleDefaultsEntry.payload,
      )
    } catch (error) {
      throw new Error(
        `后端文字样式默认设置格式无效：${
          error instanceof Error ? error.message : '未知格式错误'
        }`,
      )
    }
    const parsed = parseBackendTranslationPayload(
      translationEntry.payload,
      parsedTextStyleDefaults,
    )
    if (!parsed) {
      throw new Error('后端翻译设置格式无效')
    }
    settingsRevision = translationEntry.revision
    textStyleDefaultsRevision = textStyleDefaultsEntry.revision
    const parsedWorkflowPreferences = parseCurrentWorkflowPreferences(
      workflowPreferencesEntry.payload,
    )
    if (!parsedWorkflowPreferences) {
      throw new Error('后端工作流偏好设置格式无效')
    }
    workflowPreferencesRevision = workflowPreferencesEntry.revision
    const parsedExportPreferences = parseCurrentExportPreferences(
      exportPreferencesEntry.payload,
    )
    if (!parsedExportPreferences) {
      throw new Error('后端导出偏好设置格式无效')
    }
    exportPreferencesRevision = exportPreferencesEntry.revision
    textStyleDefaults.value = parsedTextStyleDefaults
    settings.value = parsed
    settings.value.textStyle = currentPageTextStyle
      ?? deepClone(textStyleDefaults.value)
    workflowPreferences.value = parsedWorkflowPreferences
    exportPreferences.value = parsedExportPreferences
    providerConfigs.value = emptyProviderConfigs()
    providerEntries = new Map(document.providerSettings.map(row => [credentialIdentity(row.domain, providerSettingIdentity(row)), deepClone(row)]))
    for (const row of document.providerSettings) {
      const cacheDomain = CACHE_BY_PROVIDER_DOMAIN[row.domain]
      const key = providerSettingIdentity(row)
      if (cacheDomain && (cacheDomain !== 'fontMatching' || !row.payload.onlineModelId || key === fontModelId)) {
        providerConfigs.value[cacheDomain][cacheDomain === 'fontMatching' ? row.provider : key] = {
          ...deepClone(row.payload),
          apiKey: credentialText(
            document.credentials,
            row,
            row.domain,
            row.provider,
            providerKeyField(row.domain),
          ),
        }
      }
    }
    credentialSummaries.value = document.credentials

    if (activeChapterWorkState && currentChapterWorkState) {
      activeChapterWorkState.payload = deepClone(currentChapterWorkState)
      applyChapterWorkState(currentChapterWorkState)
    }
    hydrateCredentialInputs()
    snapshotProviderConfigs()
    // Only active form values have been normalized. Other cards already have their own server rows.
    for (const [cacheDomain, domain] of Object.entries(PROVIDER_DOMAIN_BY_CACHE) as Array<[ProviderCacheDomain, string]>) {
      if (cacheDomain === 'fontMatching') continue
      const selection = settings.value[cacheDomain]
      const config = providerConfigs.value[cacheDomain][selection.onlineModelId ?? selection.provider]
      if (config) seedProviderEntry(domain, selection.provider, withoutApiKey(deepClone(config) as Record<string, unknown>))
    }
    seedProviderEntry('ocr', 'baidu', {
      version: settings.value.baiduOcr.version, sourceLanguage: settings.value.baiduOcr.sourceLanguage,
      ...(settings.value.baiduOcr.onlineModelId ? { onlineModelId: settings.value.baiduOcr.onlineModelId } : {}),
    })
    settings.value.proofreading.rounds.forEach(round =>
      seedProviderEntry(proofreadingProviderDomain(round.id), round.provider, proofreadingProviderPayload(round)),
    )
    savedPayloads.set('translation', sanitizedSettingsPayload(settings.value))
    savedPayloads.set('text_style_defaults', deepClone(textStyleDefaults.value) as unknown as Record<string, unknown>)
    savedPayloads.set('export_preferences', deepClone(exportPreferences.value))
  }

  function seedProviderEntry(domain: string, provider: string, payload: Record<string, unknown>): void {
    const identity = credentialIdentity(domain, providerSettingIdentity({ provider, payload }))
    const stored = providerEntries.get(identity)
    providerEntries.set(identity, {
      domain, provider: stored?.provider ?? provider, payload, revision: stored?.revision ?? 0,
      credentialVersionId: stored?.credentialVersionId ?? null,
    })
  }

  function chapterWorkStatePayload(): Record<string, unknown> {
    const serialized = deepClone(settings.value)
    persistModelSelections(serialized)
    const source = serialized as unknown as Record<string, unknown>
    return Object.fromEntries(
      CHAPTER_WORK_STATE_KEYS.map(key => [
        key,
        scrubChapterWorkState(source[key]),
      ]),
    )
  }

  function getModelOptions(domain: string, id: string): Record<string, unknown> {
    return deepClone(providerEntries.get(credentialIdentity(domain, id))?.payload ?? {})
  }

  function applyChapterWorkState(payload: Record<string, unknown>): boolean {
    const unknown = Object.keys(payload).filter(
      key => !CHAPTER_WORK_STATE_KEY_SET.has(key),
    )
    if (unknown.length > 0) return false
    const current = settings.value as unknown as Record<string, unknown>
    const canonical = deepClone(current) as unknown as TranslationSettings
    persistModelSelections(canonical)
    const candidate = mergeObjects(canonical as unknown as Record<string, unknown>, scrubChapterWorkState(payload) as Record<string, unknown>)
    candidate.textStyle = deepClone(settings.value.textStyle)
    candidate.pluginAgent = deepClone(settings.value.pluginAgent)
    const defaults = createDefaultSettings()
    const workflow = candidate as unknown as TranslationSettings
    const { modelName, customBaseUrl } = defaults.hqTranslation
    workflow.proofreading.rounds = workflow.proofreading.rounds.map(round =>
      Object.assign({ apiKey: '', modelName, customBaseUrl }, round),
    )
    const fallback = new Map(modelSections(defaults).map(([role, section]) => [role, section.provider]))
    for (const [role, section] of modelSections(workflow)) {
      const source = providerEntries.get(credentialIdentity(role, section.provider ?? ''))
      if (source?.payload.onlineModelId) {
        const { modelName, customBaseUrl, version, onlineModelId } = source.payload
        const model = role === 'ocr' ? { version } : { modelName, customBaseUrl }
        Object.assign(section, model, { provider: source.provider, onlineModelId })
      } else if (section.provider === 'online' || (section.provider && /^[\da-f-]{36}$/.test(section.provider))) {
        Object.assign(section, { provider: fallback.get(role) ?? defaults.hqTranslation.provider })
      }
    }
    const parsed = parseCurrentSettings(candidate)
    if (!parsed) return false
    settings.value = parsed
    return true
  }

  function hydrateChapterWorkState(
    chapterId: string,
    payload: Record<string, unknown>,
  ): boolean {
    const cloned = deepClone(payload)
    activeChapterWorkState = { chapterId, payload: cloned }
    if (applyChapterWorkState(cloned)) return true
    activeChapterWorkState = null
    return false
  }

  function clearChapterWorkState(chapterId?: string): void {
    if (
      chapterId
      && activeChapterWorkState
      && activeChapterWorkState.chapterId !== chapterId
    ) {
      return
    }
    activeChapterWorkState = null
  }

  function hydrateFromBackendDocument(document: V2SettingsDocument): boolean {
    try {
      applyBackendDocument(document)
      backendError.value = null
      isBackendReady.value = true
      return true
    } catch (error) {
      isBackendReady.value = false
      backendError.value = error instanceof Error ? error.message : '设置加载失败'
      return false
    }
  }

  function hydrateResourceCatalogs(fonts: V2Font[], prompts: V2Prompt[]): void {
    fontCatalog.value = deepClone(fonts)
    promptCatalog.value = deepClone(prompts)
  }

  function upsertFont(font: V2Font): void {
    const index = fontCatalog.value.findIndex(item => item.id === font.id)
    if (index >= 0) {
      fontCatalog.value[index] = deepClone(font)
      return
    }
    fontCatalog.value.push(deepClone(font))
  }

  async function loadFromBackend(): Promise<boolean> {
    if (loadPromise) return loadPromise
    loadPromise = (async () => {
      try {
        const document = await getV2Settings()
        await onlineModels.hydrate(document)
        return hydrateFromBackendDocument(document)
      } catch (error) {
        isBackendReady.value = false
        backendError.value = error instanceof Error ? error.message : '设置加载失败'
        return false
      }
    })()
    try {
      return await loadPromise
    } finally {
      loadPromise = null
    }
  }

  async function saveWorkflowPreferences(
    preferences: V2WorkflowPreferences,
  ): Promise<boolean> {
    try {
      const updated = await updateV2WorkflowPreferences(
        preferences,
        workflowPreferencesRevision,
      )
      workflowPreferencesRevision = updated.revision
      workflowPreferences.value = deepClone(preferences)
      return true
    } catch (error) {
      backendError.value = error instanceof Error
        ? error.message
        : '工作流偏好保存失败'
      return false
    }
  }

  function hydrateCredentialInputs(): void {
    const credentials = credentialSummaries.value
    const key = (domain: string, provider: string, field = providerKeyField(domain)) =>
      modelSelectionValue({ provider }) === 'online' ? '' :
        credentialText(credentials, providerEntries.get(credentialIdentity(domain, provider)), domain, provider, field)
    const providerTargets = [
      ['translation', settings.value.translation],
      ['hq', settings.value.hqTranslation],
      ['plugin_agent', settings.value.pluginAgent],
      ['ai_vision_ocr', settings.value.aiVisionOcr],
    ] as const
    providerTargets.forEach(([domain, target]) => {
      target.apiKey = key(domain, target.provider)
    })
    settings.value.baiduOcr.apiKey = ''
    settings.value.baiduOcr.secretKey = ''
    settings.value.proofreading.rounds.forEach((round) => {
      round.apiKey = key(proofreadingProviderDomain(round.id), round.provider)
    })
  }

  function applyTransactionResult(result: V2SettingsTransactionResult, submitted: V2SettingsTransaction): void {
    result.settings.forEach((entry) => {
      if (entry.domain === 'translation') settingsRevision = entry.revision
      if (entry.domain === 'text_style_defaults') {
        textStyleDefaultsRevision = entry.revision
      }
      if (entry.domain === 'workflow_preferences') {
        workflowPreferencesRevision = entry.revision
      }
      if (entry.domain === 'export_preferences') {
        exportPreferencesRevision = entry.revision
      }
      if (entry.domain === 'font_matching') fontMatchingRevision = entry.revision
      const change = submitted.settings?.find(row => row.domain === entry.domain)
      if (change) savedPayloads.set(entry.domain, deepClone(change.payload))
    })
    result.providerSettings.forEach((entry) => {
      if (!entry.provider) return
      const change = submitted.providerSettings?.find(row => row.domain === entry.domain && row.provider === entry.provider)
      if (!change) return
      const updated = result.credentials.find(row => row.domain === entry.domain && row.provider === entry.provider)
      const identity = credentialIdentity(entry.domain, entry.provider)
      const baseline = providerEntries.get(identity)
      const model = onlineModels.choices.find(card => card.id === entry.provider)
      const fields = model ? {
        onlineModelId: model.id,
        ...(entry.domain === 'ocr' ? { version: model.modelName }
          : { modelName: model.modelName, customBaseUrl: model.connection.baseUrl }),
      } : {}
      providerEntries.set(identity, {
        domain: entry.domain, provider: model ? onlineModelProvider(model.connection.provider) : baseline?.provider ?? entry.provider,
        revision: entry.revision,
        payload: { ...deepClone(baseline?.payload ?? {}), ...deepClone(change.payload), ...fields },
        credentialVersionId: updated?.credentialVersionId ?? change.credentialVersionId ?? null,
      })
    })
    credentialSummaries.value = mergeCredentialSummaries(
      credentialSummaries.value,
      result.credentials,
    )
    result.prompts.forEach((prompt) => {
      const index = promptCatalog.value.findIndex(item => item.id === prompt.id)
      if (index >= 0) promptCatalog.value[index] = deepClone(prompt)
    })
  }

  function addProviderMutation(
    providerSettings: V2ProviderSettingMutation[],
    credentialEdits: V2CredentialEdit[],
    {
      domain,
      provider,
      rawPayload,
      secret,
    }: {
      domain: string
      provider: string
      rawPayload: Record<string, unknown>
      secret?: Record<string, unknown>
    },
    source: {
      credentials?: V2CredentialSummary[]
    } = {},
  ): void {
    const selector = providerSettingIdentity({ provider, payload: rawPayload })
    if (!rawPayload.onlineModelId && modelSelectionValue({ provider }) === 'online') return
    appendProviderSettingChange(providerSettings, credentialEdits, {
      domain, provider, payload: withoutApiKey(rawPayload), secret,
      stored: providerEntries.get(credentialIdentity(domain, selector)),
      credentials: source.credentials ?? credentialSummaries.value,
    })
  }

  function snapshotProviderConfigs(): void {
    translationModule.saveTranslationProviderConfig(settings.value.translation.provider)
    hqTranslationModule.saveHqProviderConfig(settings.value.hqTranslation.provider)
    pluginAgentModule.savePluginAgentProviderConfig(settings.value.pluginAgent.provider)
    ocrModule.saveAiVisionOcrProviderConfig(settings.value.aiVisionOcr.provider)
  }

  function buildSettingsTransaction() {
    snapshotProviderConfigs()

    const providerSettings: V2ProviderSettingMutation[] = []
    const credentialEdits: V2CredentialEdit[] = []
    for (const [cacheDomain, domain] of Object.entries(PROVIDER_DOMAIN_BY_CACHE) as Array<
      [ProviderCacheDomain, string]
    >) {
      for (const [provider, rawConfig] of Object.entries(providerConfigs.value[cacheDomain])) {
        const config = deepClone(rawConfig) as Record<string, unknown>
        addProviderMutation(providerSettings, credentialEdits, {
          domain,
          provider,
          rawPayload: config,
          secret: domain === 'font_matching' && provider === 'valen' ? undefined : {
            [providerKeyField(domain)]:
              config.apiKey,
          },
        })
      }
    }

    const baiduApiKey = settings.value.baiduOcr.apiKey.trim()
    const baiduSecretKey = settings.value.baiduOcr.secretKey.trim()
    addProviderMutation(providerSettings, credentialEdits, {
      domain: 'ocr',
      provider: 'baidu',
      rawPayload: {
        version: settings.value.baiduOcr.version,
        sourceLanguage: settings.value.baiduOcr.sourceLanguage,
        ...(settings.value.baiduOcr.onlineModelId ? { onlineModelId: settings.value.baiduOcr.onlineModelId } : {}),
      },
      secret: {
        baidu_api_key: baiduApiKey,
        baidu_secret_key: baiduSecretKey,
      },
    })

    settings.value.proofreading.rounds.forEach((round) => {
      addProviderMutation(providerSettings, credentialEdits, {
        domain: proofreadingProviderDomain(round.id),
        provider: round.provider,
        rawPayload: proofreadingProviderPayload(round),
        secret: { api_key: round.apiKey },
      })
    })

    return {
      settings: [
        {
          domain: 'translation',
          payload: sanitizedSettingsPayload(settings.value),
          baseRevision: settingsRevision,
        },
        {
          domain: 'text_style_defaults',
          payload: deepClone(textStyleDefaults.value) as unknown as Record<string, unknown>,
          baseRevision: textStyleDefaultsRevision,
        },
        {
          domain: 'export_preferences',
          payload: deepClone(exportPreferences.value) as unknown as Record<string, unknown>,
          baseRevision: exportPreferencesRevision,
        },
        {
          domain: 'font_matching',
          payload: (() => {
            const payload: Record<string, unknown> = {
              provider: modelSelectionValue({
                provider: fontMatchingProvider.value,
                onlineModelId: providerConfigs.value.fontMatching[fontMatchingProvider.value]?.onlineModelId,
              }),
            }
            const prev = savedPayloads.get('font_matching')
            if (fontMatchingOcrEngine.value !== 'none' || (prev && 'ocrEngine' in prev)) {
              payload.ocrEngine = fontMatchingOcrEngine.value
            }
            if (fontMatchingPreferredFontIds.value.length > 0 || (prev && 'preferredFontIds' in prev)) {
              payload.preferredFontIds = [...fontMatchingPreferredFontIds.value]
            }
            return payload
          })(),
          baseRevision: fontMatchingRevision,
        },
      ].filter(row => !sameSettingValue(row.payload, savedPayloads.get(row.domain))),
      providerSettings,
      credentialEdits,
    }
  }

  async function saveToBackend(): Promise<boolean> {
    if (!isBackendReady.value) {
      backendError.value = '后端设置尚未加载，已阻止覆盖保存'
      return false
    }
    try {
      const submitted = buildSettingsTransaction() as V2SettingsTransaction
      if (!submitted.settings?.length && !submitted.providerSettings?.length) {
        backendError.value = null
        return true
      }
      const prepared = prepareBrowserCredentialTransaction(submitted)
      const result = await saveV2SettingsTransaction(prepared.transaction)
      applyTransactionResult(result, submitted)
      credentialSummaries.value = mergeCredentialSummaries(
        credentialSummaries.value,
        await prepared.commit(),
      )
      backendError.value = null
      return true
    } catch (error) {
      backendError.value = error instanceof Error ? error.message : '设置保存失败'
      return false
    }
  }

  async function savePluginAgentSettings(): Promise<boolean> {
    if (!isBackendReady.value) {
      backendError.value = '后端设置尚未加载，已阻止覆盖保存'
      return false
    }
    try {
      const authoritative = await getV2Settings([
        'translation',
        'plugin_agent',
      ])
      const translationEntry = authoritative.settings.find(
        row => row.domain === 'translation',
      )
      if (!translationEntry) {
        throw new Error('后端翻译设置缺失')
      }

      pluginAgentModule.savePluginAgentProviderConfig(
        settings.value.pluginAgent.provider,
      )
      const translationPayload = deepClone(translationEntry.payload)
      persistModelSelections(translationPayload as unknown as TranslationSettings)
      const previousAgent = translationPayload.pluginAgent
      const agentPayload = withoutApiKey(deepClone(settings.value.pluginAgent) as unknown as Record<string, unknown>)
      agentPayload.provider = modelSelectionValue(settings.value.pluginAgent)
      delete agentPayload.onlineModelId
      const loadedAgent = savedPayloads.get('translation')?.pluginAgent as { provider?: string } | undefined
      if (agentPayload.provider !== loadedAgent?.provider) {
        translationPayload.pluginAgent = agentPayload
      }
      const providerSettings: V2ProviderSettingMutation[] = []
      const credentialEdits: V2CredentialEdit[] = []
      for (const [provider, rawConfig] of Object.entries(
        providerConfigs.value.pluginAgent,
      )) {
        const config = deepClone(rawConfig) as Record<string, unknown>
        const baseline = providerEntries.get(credentialIdentity('plugin_agent', providerSettingIdentity({ provider, payload: config })))
        const previousKey = boundProviderCredential(credentialSummaries.value, baseline, 'plugin_agent', provider)?.secret.api_key ?? ''
        const keyChanged = String(config.apiKey ?? '').trim() !== previousKey
        if (!keyChanged && sameSettingValue(withoutApiKey(config), baseline?.payload)) continue
        addProviderMutation(
          providerSettings,
          credentialEdits,
          {
            domain: 'plugin_agent',
            provider,
            rawPayload: config,
            secret: keyChanged ? { api_key: config.apiKey } : undefined,
          },
          {
            credentials: authoritative.credentials,
          },
        )
      }

      const submitted: V2SettingsTransaction = {
        settings: sameSettingValue(translationPayload.pluginAgent, previousAgent) ? [] : [{
          domain: 'translation',
          payload: translationPayload,
          baseRevision: settingsRevision,
        }],
        providerSettings,
        credentialEdits,
      }
      if (!submitted.settings?.length && !submitted.providerSettings?.length) return true
      const prepared = prepareBrowserCredentialTransaction(submitted)
      const result = await saveV2SettingsTransaction(prepared.transaction)

      credentialSummaries.value = mergeCredentialSummaries(
        credentialSummaries.value,
        authoritative.credentials,
      )
      applyTransactionResult(result, submitted)
      credentialSummaries.value = mergeCredentialSummaries(
        credentialSummaries.value,
        await prepared.commit(),
      )
      backendError.value = null
      return true
    } catch (error) {
      backendError.value = error instanceof Error
        ? error.message
        : '插件 Agent 设置保存失败'
      return false
    }
  }

  return {
    settings,
    textStyleDefaults,
    providerConfigs,
    fontMatchingProvider,
    fontMatchingOcrEngine,
    fontMatchingPreferredFontIds,
    getModelOptions,
    credentialSummaries,
    fontCatalog,
    promptCatalog,
    workflowPreferences,
    exportPreferences,
    isBackendReady,
    backendError,
    theme,
    effectiveTheme,

    ocrEngine: ocrModule.ocrEngine,
    setOcrEngine: ocrModule.setOcrEngine,
    updateBaiduOcr: ocrModule.updateBaiduOcr,
    updatePaddleOcrVl: ocrModule.updatePaddleOcrVl,
    updateAiVisionOcr: ocrModule.updateAiVisionOcr,
    updateHybridOcr: ocrModule.updateHybridOcr,
    setAiVisionOcrProvider: ocrModule.setAiVisionOcrProvider,
    setAiVisionOcrPromptMode: ocrModule.setAiVisionOcrPromptMode,
    saveAiVisionOcrProviderConfig: ocrModule.saveAiVisionOcrProviderConfig,
    restoreAiVisionOcrProviderConfig: ocrModule.restoreAiVisionOcrProviderConfig,

    translationProvider: translationModule.translationProvider,
    setTranslationProvider: translationModule.setTranslationProvider,
    updateTranslationService: translationModule.updateTranslationService,
    setTranslatePrompt: translationModule.setTranslatePrompt,
    setTranslatePromptMode: translationModule.setTranslatePromptMode,
    saveTranslationProviderConfig: translationModule.saveTranslationProviderConfig,
    restoreTranslationProviderConfig: translationModule.restoreTranslationProviderConfig,

    setTextDetector: detectionModule.setTextDetector,
    setMinTextBlockAreaPercent: detectionModule.setMinTextBlockAreaPercent,
    setEnableAuxYoloDetection: detectionModule.setEnableAuxYoloDetection,
    setAuxYoloConfThreshold: detectionModule.setAuxYoloConfThreshold,
    setAuxYoloOverlapThreshold: detectionModule.setAuxYoloOverlapThreshold,
    setEnableSaberYoloRefine: detectionModule.setEnableSaberYoloRefine,
    setSaberYoloRefineOverlapThreshold: detectionModule.setSaberYoloRefineOverlapThreshold,
    updateBoxExpand: detectionModule.updateBoxExpand,
    updatePreciseMask: detectionModule.updatePreciseMask,

    hqProvider: hqTranslationModule.hqProvider,
    setHqProvider: hqTranslationModule.setHqProvider,
    updateHqTranslation: hqTranslationModule.updateHqTranslation,
    setHqUseStream: hqTranslationModule.setHqUseStream,
    setHqForceJsonOutput: hqTranslationModule.setHqForceJsonOutput,
    saveHqProviderConfig: hqTranslationModule.saveHqProviderConfig,
    restoreHqProviderConfig: hqTranslationModule.restoreHqProviderConfig,

    pluginAgentProvider: pluginAgentModule.pluginAgentProvider,
    setPluginAgentProvider: pluginAgentModule.setPluginAgentProvider,
    updatePluginAgent: pluginAgentModule.updatePluginAgent,
    savePluginAgentProviderConfig: pluginAgentModule.savePluginAgentProviderConfig,
    restorePluginAgentProviderConfig: pluginAgentModule.restorePluginAgentProviderConfig,


    isProofreadingEnabled: proofreadingModule.isProofreadingEnabled,
    setProofreadingEnabled: proofreadingModule.setProofreadingEnabled,
    addProofreadingRound: proofreadingModule.addProofreadingRound,
    updateProofreadingRound: proofreadingModule.updateProofreadingRound,
    removeProofreadingRound: proofreadingModule.removeProofreadingRound,

    setTextboxPrompt: promptsModule.setTextboxPrompt,
    setUseTextboxPrompt: promptsModule.setUseTextboxPrompt,

    textStyle: miscModule.textStyle,
    updateSettings: miscModule.updateSettings,
    updateTextStyle: miscModule.updateTextStyle,
    updateParallel: miscModule.updateParallel,
    setShowDetectionDebug: miscModule.setShowDetectionDebug,
    setRemoveTextWithOcr: miscModule.setRemoveTextWithOcr,
    setAiLineBreaks: miscModule.setAiLineBreaks,
    setCompressVisionImages: miscModule.setCompressVisionImages,
    setLamaDisableResize: miscModule.setLamaDisableResize,

    setTheme,
    toggleTheme,
    loadThemeFromStorage,
    initSettings,
    hydrateFromBackendDocument,
    hydrateResourceCatalogs,
    upsertFont,
    hydrateChapterWorkState,
    clearChapterWorkState,
    chapterWorkStatePayload,

    loadFromBackend,
    saveToBackend,
    savePluginAgentSettings,
    saveWorkflowPreferences,
  }
})

export type { ProviderConfigsCache } from './types'
