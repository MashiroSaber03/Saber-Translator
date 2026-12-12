import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { getProviderOptionsForCapability, isLocalProviderId } from '../config/aiProviders'
import { modelSelectionValue, ONLINE_MODELS_DOMAIN, onlineModelProvider, readCatalogChoices, type OnlineModelChoice } from '../config/onlineModels'
import type { components } from '../api/generated/v2'
import type { PluginSettingsApi } from '../types/browserExtensionSettings'
import type { TextStyleSettings } from '../types/textStyleSettings'
import { parseCompleteTextStyleSettings } from '../defaults/textStyleDefaults'
import { deepClone } from '../utils/deepClone'
import { createDefaultOpenAiOptions } from '../utils/openaiOptions'
import { appendProviderSettingChange, findProviderSetting, providerSettingIdentity, sameSettingValue } from '../utils/providerSettings'
export function useBrowserExtensionSettings(api: PluginSettingsApi) {
  type Schema = components['schemas']
  type AgentDraft = {
    onlineModelId?: string
    modelName: string
    customBaseUrl: string
    openaiOptions: Record<string, unknown>
  }

  const document = ref<Schema['SettingsDocument'] | null>(null)
  const fonts = ref<Schema['FontList']['items']>([])
  const form = ref<HTMLFormElement>()
  const notice = ref('正在读取插件配置…')
  const hasError = ref(false)
  const busy = ref(false)
  const saving = ref(false)
  const saveError = ref('')
  let savePromise: Promise<boolean> | null = null
  let autoSaveTimer: ReturnType<typeof setTimeout> | undefined
  const diagnosing = ref(false)
  const drafts = ref<Record<string, AgentDraft>>({})
  const models = ref<Schema['ModelCatalogResponse']['models']>([])
  const dirtyProviders = new Set<string>()
  let original: Schema['SettingsDocument'] | null = null
  const style = computed(() => {
    const entry = document.value?.settings.find(row => row.domain === 'text_style_defaults')
    return entry ? parseCompleteTextStyleSettings(entry.payload) : null
  })
  const agent = computed(() =>
    document.value!.settings.find(row => row.domain === 'browser_dom_agent')!
  )
  const provider = computed(() => String(agent.value.payload.provider))
  const selectorFor = (payload: Record<string, unknown>) => modelSelectionValue({
    provider: typeof payload.provider === 'string' ? payload.provider : undefined,
    onlineModelId: typeof payload.onlineModelId === 'string' ? payload.onlineModelId : undefined,
  })
  const selector = computed(() => selectorFor(agent.value.payload))
  const draft = computed(() => drafts.value[selector.value]!)
  const onlineModels = computed(() => readCatalogChoices(document.value))
  const localProviders = getProviderOptionsForCapability('pluginAgent').filter(option => isLocalProviderId(option.value))
  const isLocal = computed(() => isLocalProviderId(provider.value))
  const fontOptions = computed(() =>
    fonts.value.map(font => ({ value: font.id, label: font.displayName }))
  )

  function message(text: string, error = false) {
    notice.value = text
    hasError.value = error
  }
  function updateStyle(value: TextStyleSettings) {
    document.value!.settings.find(row => row.domain === 'text_style_defaults')!.payload = {
      ...value,
    }
    scheduleAutoSave()
  }
  function changeStyle(patch: Partial<TextStyleSettings>) {
    if (style.value) updateStyle({ ...style.value, ...patch })
  }
  function updateFont(value: string | number) {
    if (typeof value === 'string' && style.value) updateStyle({ ...style.value, fontFamily: value })
  }
  function ensureDraft(value: string) {
    if (drafts.value[value]) return
    const stored = findProviderSetting(document.value!.providerSettings, 'browser_dom_agent', value)
    const initial = original!.settings.find(row => row.domain === 'browser_dom_agent')!.payload
    const active = selectorFor(initial) === value
    drafts.value[value] = {
      modelName: active ? String(initial.modelName) : '',
      customBaseUrl: active ? String(initial.customBaseUrl) : '',
      openaiOptions: active
        ? structuredClone(initial.openaiOptions) as Record<string, unknown>
        : { ...createDefaultOpenAiOptions({ request: { forceJsonOutput: true } }) },
      ...deepClone(stored?.payload ?? {}),
    }
  }
  function changeProvider(value: string | number) {
    if (typeof value !== 'string') return
    agent.value.payload.provider = value
    delete agent.value.payload.onlineModelId
    ensureDraft(selector.value)
    markProvider()
    models.value = []
  }
  function selectOnlineModel(model: OnlineModelChoice) {
    agent.value.payload.provider = onlineModelProvider(model.connection.provider)
    agent.value.payload.onlineModelId = model.id
    ensureDraft(model.id)
    Object.assign(draft.value, {
      onlineModelId: model.id, modelName: model.modelName, customBaseUrl: model.connection.baseUrl,
    })
    markProvider()
  }
  function markProvider() {
    if (selector.value !== 'online') dirtyProviders.add(selector.value)
    scheduleAutoSave()
  }
  async function load() {
    clearTimeout(autoSaveTimer)
    busy.value = true
    try {
      const [settings, catalog] = await Promise.all([
        api<Schema['SettingsDocument']>(`/settings?domains=text_style_defaults,browser_dom_agent,${ONLINE_MODELS_DOMAIN}`),
        api<Schema['FontList']>('/fonts'),
      ])
      original = structuredClone(settings)
      document.value = settings
      fonts.value = catalog.items
      drafts.value = {}
      dirtyProviders.clear()
      saveError.value = ''
      models.value = []
      ensureDraft(selector.value)
      message('')
      return true
    } catch (error) {
      message(error instanceof Error ? error.message : '读取失败', true)
      return false
    } finally {
      busy.value = false
    }
  }
  async function diagnose(kind: 'models' | 'connection') {
    diagnosing.value = true
    const selected = provider.value
    const body = {
      domain: 'browser_dom_agent',
      provider: selected,
      baseUrl: draft.value.customBaseUrl,
    }
    try {
      if (kind === 'models') {
        const result = await api<Schema['ModelCatalogResponse']>('/model-catalog', 'POST', body)
        if (provider.value === selected) models.value = result.models
        message(`已获取 ${result.models.length} 个模型`)
      } else {
        const result = await api<Schema['ConnectionTestResponse']>(
          '/connection-tests/llm',
          'POST',
          { ...body, model: draft.value.modelName }
        )
        message(result.message ?? (result.success ? '连接成功' : '连接失败'), !result.success)
      }
    } catch (error) {
      message(error instanceof Error ? error.message : '请求失败', true)
    } finally {
      diagnosing.value = false
    }
  }
  const fetchModels = () => diagnose('models')
  const testConnection = () => diagnose('connection')
  function scheduleAutoSave() {
    clearTimeout(autoSaveTimer)
    autoSaveTimer = setTimeout(() => void save(false), 450)
  }

  function buildTransaction(): Schema['SettingsTransaction'] {
    const current = document.value!
    const transaction: Schema['SettingsTransaction'] = {
      settings: [],
      providerSettings: [],
      credentialEdits: [],
    }
    for (const value of dirtyProviders) {
      const stored = findProviderSetting(current.providerSettings, 'browser_dom_agent', value)
      const changed = appendProviderSettingChange(transaction.providerSettings!, transaction.credentialEdits!, {
        domain: 'browser_dom_agent', provider: value, payload: { ...drafts.value[value]! }, stored,
        credentials: current.credentials,
      })
      if (!changed) dirtyProviders.delete(value)
    }
    for (const entry of current.settings) {
      const baseline = original!.settings.find(row => row.domain === entry.domain)?.payload
      if (entry.domain === 'browser_dom_agent'
        ? selector.value !== selectorFor(baseline ?? {})
        : entry.domain !== ONLINE_MODELS_DOMAIN && !sameSettingValue(entry.payload, baseline))
        transaction.settings!.push({
          domain: entry.domain,
          payload: entry.domain === 'browser_dom_agent'
            ? { provider: selector.value, modelName: '', customBaseUrl: '', openaiOptions: draft.value.openaiOptions }
            : entry.payload,
          baseRevision: entry.revision,
        })
    }
    // Freeze the submitted values so edits during the request stay in the form.
    return JSON.parse(JSON.stringify(transaction)) as Schema['SettingsTransaction']
  }

  function applySaved(
    transaction: Schema['SettingsTransaction'],
    result: Schema['SettingsTransactionResult']
  ) {
    for (const change of transaction.settings!) {
      const revision = result.settings.find(row => row.domain === change.domain)!.revision
      const baseline = original!.settings.find(row => row.domain === change.domain)!
      baseline.payload = change.domain === 'browser_dom_agent' && change.payload.provider !== 'online'
        && !isLocalProviderId(String(change.payload.provider))
        ? { ...change.payload, onlineModelId: change.payload.provider } : change.payload
      baseline.revision = revision
      document.value!.settings.find(row => row.domain === change.domain)!.revision = revision
    }
    for (const change of transaction.providerSettings!) {
      const revision = result.providerSettings.find(
        row => row.domain === change.domain && row.provider === change.provider
      )!.revision
      const key = result.credentials.find(
        row => row.domain === change.domain && row.provider === change.provider
      )
      const entry: Schema['ProviderSettingEntry'] = {
        domain: change.domain,
        provider: change.provider,
        payload: change.payload,
        revision,
        credentialVersionId: key?.credentialVersionId ?? change.credentialVersionId ?? null,
      }
      const index = document.value!.providerSettings.findIndex(
        row => row.domain === change.domain && providerSettingIdentity(row) === change.provider
      )
      if (index < 0) document.value!.providerSettings.push(entry)
      else document.value!.providerSettings[index] = entry
    }
  }

  async function persist(reportInvalid: boolean): Promise<boolean> {
    try {
      while (true) {
        clearTimeout(autoSaveTimer)
        if (
          form.value &&
          !(reportInvalid ? form.value.reportValidity() : form.value.checkValidity())
        )
          return false
        const transaction = buildTransaction()
        if (!transaction.settings!.length && !transaction.providerSettings!.length) {
          saveError.value = ''
          return true
        }
        saving.value = true
        const result = await api<Schema['SettingsTransactionResult']>(
          '/settings/transactions',
          'PUT',
          transaction
        )
        applySaved(transaction, result)
        saveError.value = ''
      }
    } catch (error) {
      clearTimeout(autoSaveTimer)
      saveError.value = `自动保存失败，修改尚未保存。${error instanceof Error ? error.message : ''}`
      return false
    } finally {
      saving.value = false
    }
  }
  function save(reportInvalid = true): Promise<boolean> {
    clearTimeout(autoSaveTimer)
    if (savePromise) return savePromise
    if (busy.value) return Promise.resolve(false)
    if (!document.value) return Promise.resolve(true)
    savePromise = persist(reportInvalid).finally(() => {
      savePromise = null
    })
    return savePromise
  }
  async function refresh() {
    if (busy.value || saving.value || saveError.value || (form.value && !form.value.checkValidity())) return
    if (document.value) {
      const transaction = buildTransaction()
      if (transaction.settings!.length || transaction.providerSettings!.length) return
    }
    await load()
  }
  onMounted(load)
  onBeforeUnmount(() => {
    void save(false)
  })
  return {
    document,
    style,
    fontOptions,
    form,
    notice,
    hasError,
    busy,
    saving,
    saveError,
    diagnosing,
    draft,
    provider,
    onlineModels,
    localProviders,
    isLocal,
    selectOnlineModel,
    models,
    changeStyle,
    updateFont,
    changeProvider,
    markProvider,
    load,
    refresh,
    save,
    fetchModels,
    testConnection,
  }
}
