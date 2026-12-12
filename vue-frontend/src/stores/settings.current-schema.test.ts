import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const settingsApiMocks = vi.hoisted(() => ({
  getV2Settings: vi.fn(),
  saveV2SettingsTransaction: vi.fn(),
}))

vi.mock('@/api/v2/settings', () => ({
  getV2Settings: settingsApiMocks.getV2Settings,
  saveV2SettingsTransaction: settingsApiMocks.saveV2SettingsTransaction,
}))

import { useSettingsStore } from './settings'
import { createDefaultSettings } from './settings/defaults'

function workflowPreferencesEntry(revision = 1) {
  return {
    domain: 'workflow_preferences',
    revision,
    payload: {
      rememberWorkflowModeEnabled: false,
      lastWorkflowMode: 'translate-current',
    },
  }
}

function exportPreferencesEntry(revision = 1) {
  return {
    domain: 'export_preferences',
    revision,
    payload: { preserveOriginalFilenames: false },
  }
}

describe('useSettingsStore backend-first loading', () => {
  beforeEach(() => {
    localStorage.clear()
    setActivePinia(createPinia())
    settingsApiMocks.getV2Settings.mockReset()
    settingsApiMocks.saveV2SettingsTransaction.mockReset()
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('blocks backend writes while authoritative settings are unavailable', async () => {
    settingsApiMocks.getV2Settings.mockRejectedValue(new Error('offline'))

    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(false)
    expect(await store.saveToBackend()).toBe(false)
    expect(store.backendError).toContain('后端设置尚未加载')
  })

  it('rejects a backend document without the authoritative text-style defaults domain', async () => {
    const settings = createDefaultSettings()
    settingsApiMocks.getV2Settings.mockResolvedValue({
      settings: [
        {
          domain: 'translation',
          revision: 1,
          payload: {
            ...settings,
            textStyle: {
              ...settings.textStyle,
              textColor: '#FA0000',
              useAutoTextColor: true,
            },
          },
        },
        workflowPreferencesEntry(),
        exportPreferencesEntry(),
      ],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
    })

    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(false)
    expect(store.isBackendReady).toBe(false)
    expect(store.backendError).toContain('文字样式默认设置缺失')
    expect(store.settings.textStyle).toEqual(createDefaultSettings().textStyle)
  })

  it('loads text-style defaults using their values without a format version', async () => {
    const settings = createDefaultSettings()
    settingsApiMocks.getV2Settings.mockResolvedValue({
      settings: [
        {
          domain: 'translation',
          revision: 1,
          payload: settings,
        },
        {
          domain: 'text_style_defaults',
          revision: 1,
          payload: settings.textStyle,
        },
        workflowPreferencesEntry(),
        exportPreferencesEntry(),
      ],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
    })

    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    expect(store.settings.textStyle).toEqual(settings.textStyle)
  })

  it('rejects a partial text-style defaults fact instead of filling missing fields in the browser', async () => {
    const settings = createDefaultSettings()
    const { useAutoTextColor: _missing, ...partialTextStyle } = settings.textStyle
    settingsApiMocks.getV2Settings.mockResolvedValue({
      settings: [
        {
          domain: 'translation',
          revision: 1,
          payload: settings,
        },
        {
          domain: 'text_style_defaults',
          revision: 1,
          payload: partialTextStyle,
        },
        workflowPreferencesEntry(),
        exportPreferencesEntry(),
      ],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
    })

    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(false)
    expect(store.backendError).toContain('fields are incomplete')
    expect(store.settings.textStyle.useAutoTextColor).toBe(false)
  })

  it('loads a selected card without copying its connection credential into the feature', async () => {
    const settings = createDefaultSettings()
    Object.assign(settings.translation, { provider: 'openai', modelName: 'gpt-4o-mini', onlineModelId: 'text-card' })
    settingsApiMocks.getV2Settings.mockResolvedValue({
      settings: [
        { domain: 'translation', revision: 4, payload: settings },
        { domain: 'text_style_defaults', revision: 1, payload: settings.textStyle },
        workflowPreferencesEntry(), exportPreferencesEntry(),
      ],
      bookSettings: [], providerSettings: [], credentials: [],
    })
    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    expect(store.settings.translation).toMatchObject({ onlineModelId: 'text-card', apiKey: '', modelName: 'gpt-4o-mini' })
    expect(await store.saveToBackend()).toBe(true)
    expect(settingsApiMocks.saveV2SettingsTransaction).not.toHaveBeenCalled()
  })

  it('does not restore a stale chapter snapshot after saving parallel mode', async () => {
    const initialSettings = createDefaultSettings()
    settingsApiMocks.getV2Settings.mockResolvedValueOnce({
        settings: [
          {
            domain: 'translation',
            revision: 1,
            payload: initialSettings,
          },
          {
            domain: 'text_style_defaults',
            revision: 1,
            payload: initialSettings.textStyle,
          },
          workflowPreferencesEntry(),
          exportPreferencesEntry(),
        ],
        bookSettings: [],
        providerSettings: [],
        credentials: [],
      })
    settingsApiMocks.saveV2SettingsTransaction.mockResolvedValue({
      settings: [
        { domain: 'translation', revision: 2 },
        { domain: 'text_style_defaults', revision: 2 },
      ],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
      prompts: [],
    })

    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    expect(store.hydrateChapterWorkState('chapter-1', {
      parallel: { enabled: false, deepLearningLockSize: 1 },
    })).toBe(true)

    store.updateParallel({
      enabled: true,
      deepLearningLockSize: 2,
      maxActiveStages: 2,
      stageConcurrency: { ...store.settings.parallel.stageConcurrency, ocr: 2, translate: 3 },
    })

    expect(await store.saveToBackend()).toBe(true)
    expect(store.settings.parallel).toEqual({
      ...initialSettings.parallel,
      enabled: true,
      deepLearningLockSize: 2,
      maxActiveStages: 2,
      stageConcurrency: { ...initialSettings.parallel.stageConcurrency, ocr: 2, translate: 3 },
    })
  })

  it('keeps the saved card when an active chapter state is reapplied', async () => {
    const settings = createDefaultSettings()
    settings.translation.provider = 'siliconflow'
    settings.translation.onlineModelId = '11111111-1111-4111-8111-111111111111'
    const document = {
      settings: [
        {
          domain: 'translation',
          revision: 1,
          payload: settings,
        },
        {
          domain: 'text_style_defaults',
          revision: 1,
          payload: settings.textStyle,
        },
        workflowPreferencesEntry(),
        exportPreferencesEntry(),
      ],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
    }
    settingsApiMocks.getV2Settings.mockResolvedValueOnce(document)
    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    expect(store.hydrateChapterWorkState('chapter-1', {
      translation: { provider: '11111111-1111-4111-8111-111111111111' },
    })).toBe(true)
    expect(store.settings.translation.provider).toBe('siliconflow')
    expect(store.settings.translation.onlineModelId).toBe('11111111-1111-4111-8111-111111111111')

    settingsApiMocks.getV2Settings.mockResolvedValueOnce({
      ...document,
      providerSettings: [{
        domain: 'translation',
        provider: 'siliconflow',
        revision: 1,
        credentialVersionId: 'version-1',
        payload: { onlineModelId: '11111111-1111-4111-8111-111111111111', modelName: 'model-1', customBaseUrl: '' },
      }],
      credentials: [{
        credentialId: 'credential-1',
        credentialVersionId: 'version-1',
        currentVersion: 1,
        domain: 'translation',
        hasKey: true,
        provider: 'siliconflow',
        revision: 1,
        secret: { api_key: 'stored-api-key' },
      }],
    })

    expect(await store.loadFromBackend()).toBe(true)
    expect(store.settings.translation).toMatchObject({
      onlineModelId: '11111111-1111-4111-8111-111111111111',
      modelName: 'model-1',
      apiKey: '',
    })
  })

  it('keeps current-page text style separate from reloaded global defaults', async () => {
    const settings = createDefaultSettings()
    const globalTextDefaults = {
      ...settings.textStyle,
      inpaintMethod: 'solid' as const,
      layoutDirection: 'auto' as const,
    }
    const document = {
      settings: [
        {
          domain: 'translation',
          revision: 1,
          payload: settings,
        },
        {
          domain: 'text_style_defaults',
          revision: 2,
          payload: globalTextDefaults,
        },
        workflowPreferencesEntry(),
        exportPreferencesEntry(),
      ],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
    }
    settingsApiMocks.getV2Settings.mockResolvedValue(document)

    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    expect(store.hydrateChapterWorkState('chapter-1', {})).toBe(true)

    const currentPageStyle = {
      autoFontSize: false,
      fillColor: '#102030',
      fontFamily: 'page-font-id',
      fontSize: 41,
      inpaintMethod: 'lama_mpe' as const,
      layoutDirection: 'horizontal' as const,
      lineSpacing: 1.7,
      strokeColor: '#405060',
      strokeEnabled: false,
      strokeWidth: 5,
      inlineAlign: 'end' as const,
      blockAlign: 'center' as const,
      textColor: '#708090',
      useAutoTextColor: false,
    }
    store.updateTextStyle(currentPageStyle)
    expect(await store.loadFromBackend()).toBe(true)

    expect(store.settings.textStyle).toEqual(currentPageStyle)
    expect(store.textStyleDefaults.inpaintMethod).toBe('solid')
    expect(store.textStyleDefaults.layoutDirection).toBe('auto')
  })

  it('saves global text defaults without replacing them with the current-page style', async () => {
    const settings = createDefaultSettings()
    settingsApiMocks.getV2Settings.mockResolvedValue({
      settings: [
        {
          domain: 'translation',
          revision: 1,
          payload: settings,
        },
        {
          domain: 'text_style_defaults',
          revision: 1,
          payload: settings.textStyle,
        },
        workflowPreferencesEntry(),
        exportPreferencesEntry(),
      ],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
    })
    settingsApiMocks.saveV2SettingsTransaction.mockResolvedValue({
      settings: [
        { domain: 'translation', revision: 2 },
        { domain: 'text_style_defaults', revision: 2 },
      ],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
      prompts: [],
    })

    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    expect(store.hydrateChapterWorkState('chapter-1', {})).toBe(true)
    store.updateTextStyle({ inpaintMethod: 'lama_mpe' })
    store.textStyleDefaults = {
      ...store.textStyleDefaults,
      inpaintMethod: 'litelama',
    }

    expect(await store.saveToBackend()).toBe(true)

    const transaction = settingsApiMocks.saveV2SettingsTransaction.mock.calls[0]?.[0]
    const textDefaultsMutation = transaction.settings.find(
      (entry: { domain: string }) => entry.domain === 'text_style_defaults',
    )
    const translationMutation = transaction.settings.find(
      (entry: { domain: string }) => entry.domain === 'translation',
    )
    expect(textDefaultsMutation.payload.inpaintMethod).toBe('litelama')
    expect(translationMutation).toBeUndefined()
  })

  it('writes the chosen Baidu OCR card and its language without connection fields', async () => {
    const settings = createDefaultSettings()
    settingsApiMocks.getV2Settings.mockResolvedValue({
      settings: [
        { domain: 'translation', revision: 1, payload: settings },
        { domain: 'text_style_defaults', revision: 1, payload: settings.textStyle },
        workflowPreferencesEntry(), exportPreferencesEntry(),
      ],
      bookSettings: [], providerSettings: [], credentials: [],
    })
    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    store.updateBaiduOcr({ onlineModelId: 'ocr-card', version: 'high_precision', sourceLanguage: 'JAP' })
    settingsApiMocks.saveV2SettingsTransaction.mockResolvedValue({ settings: [], providerSettings: [], credentials: [], prompts: [] })
    expect(await store.saveToBackend()).toBe(true)
    const transaction = settingsApiMocks.saveV2SettingsTransaction.mock.calls[0]![0]
    expect(transaction.settings[0].payload.baiduOcr.provider).toBe('ocr-card')
    expect(transaction.providerSettings).toEqual([expect.objectContaining({
      domain: 'ocr', provider: 'ocr-card', payload: { sourceLanguage: 'JAP' },
    })])
    expect(transaction.credentialEdits).toEqual([])
  })


})
