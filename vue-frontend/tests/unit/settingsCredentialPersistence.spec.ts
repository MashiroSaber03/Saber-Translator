import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { defineComponent, h } from 'vue'
import { flushPromises, mount } from '@vue/test-utils'
import { useSettingsStore } from '@/stores/settings'
import { createDefaultSettings } from '@/stores/settings/defaults'
import { useBrowserExtensionSettings } from '@/composables/useBrowserExtensionSettings'

const mocks = vi.hoisted(() => ({ get: vi.fn(), save: vi.fn(), post: vi.fn(), prompts: vi.fn() }))
vi.mock('@/api/v2/settings', async (importOriginal) => ({
  ...await importOriginal<typeof import('@/api/v2/settings')>(),
  getV2Settings: mocks.get, saveV2SettingsTransaction: mocks.save, listV2Prompts: mocks.prompts,
}))
vi.mock('@/api/client', () => ({ apiClient: { post: mocks.post } }))

const roundId = '11111111-1111-4111-8111-111111111111'
const domains = ['translation', 'hq', 'ai_vision_ocr', 'plugin_agent', `proofreading_${roundId}`, 'ocr']
function authority() {
  const settings = createDefaultSettings()
  settings.aiVisionOcr.provider = 'siliconflow'
  settings.proofreading.rounds = [{ ...structuredClone(settings.hqTranslation), id: roundId, name: 'audit' }]
  for (const [section, role] of [
    [settings.translation, 'translation'], [settings.hqTranslation, 'hq'],
    [settings.aiVisionOcr, 'ai_vision_ocr'], [settings.pluginAgent, 'plugin_agent'],
    [settings.proofreading.rounds[0]!, `proofreading_${roundId}`], [settings.baiduOcr, 'ocr'],
  ] as const) section.onlineModelId = `card-${role}`
  const credentials = domains.map(domain => ({
    domain, provider: domain === 'ocr' ? 'baidu' : 'siliconflow', credentialId: `id-${domain}`,
    credentialVersionId: `version-${domain}`, revision: 1, currentVersion: 1, hasKey: true,
    secret: domain === 'ocr' ? { baidu_api_key: 'dummy-baidu-key', baidu_secret_key: 'dummy-baidu-secret' }
      : { [domain === 'ai_vision_ocr' ? 'ai_vision_api_key' : 'api_key']: `dummy-${domain}` },
  }))
  return {
    settings: [
      { domain: 'translation', revision: 1, payload: settings },
      { domain: 'text_style_defaults', revision: 1, payload: settings.textStyle },
      { domain: 'workflow_preferences', revision: 1, payload: { rememberWorkflowModeEnabled: false, lastWorkflowMode: 'translate-current' } },
      { domain: 'export_preferences', revision: 1, payload: { preserveOriginalFilenames: false } },
    ], providerSettings: credentials.map(credential => {
      const domain = credential.domain
      const source = domain === 'translation' ? settings.translation : domain === 'hq' ? settings.hqTranslation
        : domain === 'ai_vision_ocr' ? settings.aiVisionOcr : domain === 'plugin_agent' ? settings.pluginAgent
          : domain === 'ocr' ? settings.baiduOcr : settings.proofreading.rounds[0]!
      const fields = domain === 'translation' ? ['modelName', 'customBaseUrl', 'openaiOptions', 'translationMode']
        : domain === 'ai_vision_ocr' ? ['modelName', 'customBaseUrl', 'openaiOptions', 'prompt', 'promptMode', 'minImageSize']
          : domain === 'ocr' ? ['version', 'sourceLanguage'] : domain === 'plugin_agent' ? ['modelName', 'customBaseUrl', 'openaiOptions']
            : ['modelName', 'customBaseUrl', 'openaiOptions', 'prompt', 'batchSize']
      return { domain, provider: credential.provider, revision: 1, credentialVersionId: credential.credentialVersionId,
        payload: { ...Object.fromEntries(fields.map(field => [field, (source as any)[field]])), onlineModelId: source.onlineModelId } }
    }), credentials, bookSettings: [],
  }
}
function section(store: ReturnType<typeof useSettingsStore>, domain: string) {
  if (domain === 'translation') return store.settings.translation
  if (domain === 'hq') return store.settings.hqTranslation
  if (domain === 'ai_vision_ocr') return store.settings.aiVisionOcr
  if (domain === 'plugin_agent') return store.settings.pluginAgent
  if (domain === 'ocr') return store.settings.baiduOcr
  return store.settings.proofreading.rounds[0]!
}

describe('shared settings credential persistence', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    mocks.get.mockReset(); mocks.save.mockReset(); mocks.post.mockReset()
    mocks.get.mockImplementation(async () => structuredClone(authority()))
    mocks.save.mockImplementation(async (tx) => ({
      settings: tx.settings.map((r: any) => ({ domain: r.domain, revision: r.baseRevision + 1 })),
      providerSettings: tx.providerSettings.map((r: any) => ({ domain: r.domain, provider: r.provider, revision: r.baseRevision + 1 })),
      credentials: [], prompts: [], bookSettings: [],
    }))
    mocks.post.mockResolvedValue({ models: [] })
  })
  afterEach(() => vi.useRealTimers())

  it.each(domains)('keeps %s credentials owned by the card', async domain => {
    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    const target = section(store, domain)
    expect(target.apiKey).toBe('')
    expect(target.onlineModelId).toBe(`card-${domain}`)
    target.apiKey = 'never-persist-on-workflow'
    store.exportPreferences.preserveOriginalFilenames = true
    expect(await store.saveToBackend()).toBe(true)
    expect(mocks.save.mock.calls[0]![0].credentialEdits).toEqual([])
  })

  it('loading an unbound feature ignores historical credentials', async () => {
    const doc = authority()
    delete (doc.settings[0]!.payload as ReturnType<typeof createDefaultSettings>).translation.onlineModelId
    doc.providerSettings = doc.providerSettings.filter(row => row.domain !== 'translation')
    mocks.get.mockResolvedValueOnce(doc)
    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    expect(store.settings.translation.apiKey).toBe('')
    expect(store.settings.translation.onlineModelId).toBeUndefined()
  })

  it('saving the plugin assistant preserves pending translation key edits', async () => {
    const store = useSettingsStore()
    expect(await store.loadFromBackend()).toBe(true)
    store.settings.translation.apiKey = 'dummy-pending-edit'
    store.settings.pluginAgent.modelName = 'new-agent-model'
    expect(await store.savePluginAgentSettings()).toBe(true)
    expect(store.settings.translation.apiKey).toBe('dummy-pending-edit')
  })

  it.each(['translation', 'hq', 'ai_vision_ocr', 'plugin_agent', `proofreading_${roundId}`])('keyed %s diagnostics retain their domain', async domain => {
    const { fetchModels } = await import('@/api/v2/diagnostics')
    await fetchModels('custom', 'dummy-diagnostic-key', 'http://127.0.0.1:65530/v1', domain)
    const body = mocks.post.mock.calls[0]![1]
    expect(body.domain).toBe(domain)
    expect(body.secret).toHaveProperty(domain === 'ai_vision_ocr' ? 'ai_vision_api_key' : 'api_key')
  })

  it('persists a browser assistant model as a reference without copying keys', async () => {
    const defaults = createDefaultSettings()
    const document = {
      settings: [
        { domain: 'text_style_defaults', revision: 1, payload: defaults.textStyle },
        { domain: 'browser_dom_agent', revision: 1, payload: { ...defaults.pluginAgent, provider: 'siliconflow' } },
      ], providerSettings: [], credentials: [], bookSettings: [],
    }
    const api = vi.fn(async (path, method, transaction) => method === 'PUT'
      ? { settings: transaction.settings.map((row: any) => ({ ...row, revision: 2 })),
          providerSettings: transaction.providerSettings.map((row: any) => ({ ...row, revision: 1 })), credentials: [] }
      : path === '/fonts' ? { items: [] } : structuredClone(document))
    let hook!: ReturnType<typeof useBrowserExtensionSettings>
    const wrapper = mount(defineComponent({
      setup() { hook = useBrowserExtensionSettings(api as any); return () => h('div') },
    }))
    await flushPromises()
    hook.selectOnlineModel({
      id: 'card', modelName: 'shared', operation: 'text', extraBody: {},
      connection: { id: 'connection', provider: 'siliconflow', baseUrl: '' },
    })
    expect(await hook.save()).toBe(true)
    const submitted = api.mock.calls.find(call => call[1] === 'PUT')![2]
    expect(submitted.settings[0].payload.provider).toBe('card')
    expect(submitted.providerSettings[0].provider).toBe('card')
    expect(submitted.providerSettings[0].payload).not.toHaveProperty('modelName')
    expect(submitted.credentialEdits).toEqual([])
    wrapper.unmount()
  })

  it('does not copy a card key when Insight binds a different model', async () => {
    const doc = {
      settings: [{ domain: 'insight', revision: 1, payload: {
        analysis: { batch: { contextBatchCount: 3, layers: [
          { name: '批量分析', unitsPerGroup: 5 }, { name: '全书总结', unitsPerGroup: 0 },
        ] } },
        vlm: { provider: 'gemini' }, chat: { provider: 'gemini' },
        embedding: { provider: 'openai' }, reranker: { provider: 'jina' },
        imageGen: { provider: 'gpt2api' }, imageEdit: { provider: 'gpt2api' },
      } }], providerSettings: [], credentials: [], bookSettings: [],
    }
    mocks.get.mockImplementation(async () => structuredClone(doc))
    mocks.prompts.mockResolvedValue(['batch_analysis', 'segment_summary', 'qa_response'].map(type => ({
      id: `factory-${type}`, name: `audit-${type}`, content: `audit-${type}`, type, revision: 1, isFactoryDefault: true,
    })))
    const { getGlobalConfig, saveGlobalConfig } = await import('@/api/insight')
    const baseline = await getGlobalConfig()
    const draft = structuredClone(baseline)
    draft.config.imageEdit.onlineModelId = 'edit-card'
    await saveGlobalConfig(draft, baseline)
    expect(mocks.save.mock.calls[0]![0].credentialEdits).toEqual([])
  })


})
