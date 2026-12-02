import { computed, onBeforeUnmount, ref, watch, type Ref } from 'vue'
import type { PluginSettingsApi } from '../../../vue-frontend/src/types/browserExtensionSettings'
import type { TranslationSettings } from '../../../vue-frontend/src/types/translationSettings'
import { appendProviderSettingChange, findProviderSetting, providerSettingIdentity } from '../../../vue-frontend/src/utils/providerSettings'
import type { components } from '../../../vue-frontend/src/api/generated/v2'

import { modelSelectionValue, ONLINE_MODELS_DOMAIN, onlineModelProvider, onlineSelection, readCatalogChoices, type OnlineModelChoice } from '../../../vue-frontend/src/config/onlineModels'

type Schema = components['schemas']
export type ServiceKey = 'translation' | 'hqTranslation' | 'aiVisionOcr'
export const serviceDomains = {
  translation: 'translation',
  hqTranslation: 'hq',
  aiVisionOcr: 'ai_vision_ocr',
} as const
const fields: Record<string, string[]> = {
  translation: ['modelName', 'customBaseUrl', 'openaiOptions', 'translationMode'],
  hq: ['modelName', 'customBaseUrl', 'openaiOptions', 'batchSize', 'prompt'],
  ai_vision_ocr: [
    'modelName',
    'customBaseUrl',
    'openaiOptions',
    'prompt',
    'promptMode',
    'minImageSize',
  ],
  ocr: ['version', 'sourceLanguage'],
}
const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value))
const identity = (domain: string, provider: string) => `${domain}:${provider}`
export function useTranslatorSettings(api: PluginSettingsApi, active: Ref<boolean>) {
  const form = ref<HTMLFormElement>()
  const settings = ref<TranslationSettings>()
  const document = ref<Schema['SettingsDocument']>()
  const error = ref('')
  const loading = ref(false)
  const saving = ref(false)
  const dirty = ref(false)
  const drafts: Record<
    string,
    { domain: string; provider: string; payload: Record<string, unknown> }
  > = {}
  let baseline = ''
  let generation = 0
  let timer: ReturnType<typeof setTimeout> | undefined
  let pending: Promise<boolean> | null = null
  const globalApi: PluginSettingsApi = (path, method, body) =>
    api(`${path}${path.includes('?') ? '&' : '?'}scope=global`, method, body)
  const entry = computed(() => document.value!.settings.find(row => row.domain === 'translation')!)
  const onlineModels = computed(() => readCatalogChoices(document.value))
  const pick = (domain: string, source: object) =>
    Object.fromEntries(
      [...fields[domain]!, 'onlineModelId'].flatMap(key => {
        const value = (source as Record<string, unknown>)[key]
        return value === undefined ? [] : [[key, clone(value)]]
      })
    )
  function remember(key: ServiceKey | 'baiduOcr') {
    const domain = key === 'baiduOcr' ? 'ocr' : serviceDomains[key]
    const provider = modelSelectionValue(settings.value![key])
    if (provider === 'online') return
    drafts[identity(domain, provider)] = {
      domain,
      provider,
      payload: pick(domain, settings.value![key]),
    }
  }
  function change(key?: ServiceKey | 'baiduOcr') {
    if (key) remember(key)
    dirty.value = true
    generation++
    clearTimeout(timer)
    timer = setTimeout(() => void save(), 450)
  }
  function selectProvider(key: ServiceKey, provider: string) {
    const config = settings.value![key]
    if (config.provider === provider) return
    remember(key)
    const domain = serviceDomains[key]
    const cached =
      drafts[identity(domain, provider)]?.payload ??
      findProviderSetting(document.value!.providerSettings, domain, provider)?.payload
    Object.assign(config, { modelName: '', customBaseUrl: '', onlineModelId: undefined }, clone(cached ?? {}), { provider })
    change(key)
  }
  function selectOnlineModel(key: ServiceKey | 'baiduOcr', model: OnlineModelChoice) {
    remember(key)
    const domain = key === 'baiduOcr' ? 'ocr' : serviceDomains[key]
    const cached = drafts[identity(domain, model.id)]?.payload
      ?? findProviderSetting(document.value!.providerSettings, domain, model.id)?.payload
    Object.assign(settings.value![key], clone(cached ?? {}))
    if (key === 'baiduOcr') {
      Object.assign(settings.value!.baiduOcr, { onlineModelId: model.id, version: model.modelName })
    } else {
      Object.assign(settings.value![key], onlineSelection(model), { provider: onlineModelProvider(model.connection.provider) })
    }
    change(key)
  }
  async function load() {
    if (loading.value || saving.value) return
    clearTimeout(timer)
    loading.value = true
    try {
      const result = await globalApi<Schema['SettingsDocument']>(
        `/settings?domains=translation,hq,ai_vision_ocr,ocr,${ONLINE_MODELS_DOMAIN}`
      )
      document.value = result
      settings.value = clone(
        result.settings.find(row => row.domain === 'translation')!.payload
      ) as unknown as TranslationSettings
      for (const key of Object.keys(serviceDomains) as ServiceKey[]) {
        const config = settings.value[key]
        const saved = findProviderSetting(result.providerSettings, serviceDomains[key], modelSelectionValue(config))
        Object.assign(config, clone(saved?.payload ?? {}))
      }
      Object.assign(
        settings.value.baiduOcr,
        clone(
          findProviderSetting(result.providerSettings, 'ocr', modelSelectionValue(settings.value.baiduOcr))
            ?.payload ?? {}
        )
      )
      baseline = JSON.stringify(settings.value)
      for (const key of Object.keys(drafts)) delete drafts[key]
      dirty.value = false
      error.value = ''
    } catch (e) {
      error.value = (e as Error).message
    } finally {
      loading.value = false
    }
  }
  async function persist(): Promise<boolean> {
    saving.value = true
    try {
      while (dirty.value) {
        if (form.value && !form.value.checkValidity()) return false
        const version = generation
        const payload = clone(settings.value!) as unknown as Record<string, unknown>
        const submitted = JSON.stringify(payload)
        const translation = payload as unknown as TranslationSettings
        for (const selection of [
          translation.translation, translation.hqTranslation, translation.aiVisionOcr,
          translation.baiduOcr, translation.pluginAgent, ...translation.proofreading.rounds,
        ]) {
          Object.assign(selection, { provider: modelSelectionValue(selection) })
          delete selection.onlineModelId
        }
        const transaction: Schema['SettingsTransaction'] = {
          settings: [],
          providerSettings: [],
          credentialEdits: [],
        }
        if (submitted !== baseline)
          transaction.settings!.push({
            domain: 'translation',
            payload,
            baseRevision: entry.value.revision,
          })
        for (const draft of Object.values(drafts)) {
          const stored = findProviderSetting(document.value!.providerSettings, draft.domain, draft.provider)
          appendProviderSettingChange(transaction.providerSettings!, transaction.credentialEdits!, {
            ...clone(draft), stored, credentials: document.value!.credentials,
          })
        }
        if (transaction.settings!.length || transaction.providerSettings!.length) {
          const result = await globalApi<Schema['SettingsTransactionResult']>(
            '/settings/transactions',
            'PUT',
            transaction
          )
          for (const row of result.settings)
            if (row.domain === 'translation') entry.value.revision = row.revision
          for (const row of transaction.providerSettings!) {
            const revision = result.providerSettings.find(
              item => item.domain === row.domain && item.provider === row.provider
            )!.revision
            const saved = {
              domain: row.domain,
              provider: row.provider,
              payload: row.payload,
              revision,
              credentialVersionId:
                result.credentials.find(key => key.domain === row.domain && key.provider === row.provider)?.credentialVersionId
                ?? row.credentialVersionId ?? null,
            }
            const index = document.value!.providerSettings.findIndex(
              item => item.domain === row.domain && providerSettingIdentity(item) === row.provider
            )
            if (index < 0) document.value!.providerSettings.push(saved)
            else document.value!.providerSettings[index] = saved
          }
        }
        baseline = submitted
        dirty.value = version !== generation
        error.value = ''
      }
      for (const key of Object.keys(drafts)) delete drafts[key]
      return true
    } catch (e) {
      clearTimeout(timer)
      error.value = `自动保存失败，修改尚未保存。${(e as Error).message}`
      return false
    } finally {
      saving.value = false
    }
  }
  function save(): Promise<boolean> {
    clearTimeout(timer)
    if (pending) return pending
    if (form.value && !form.value.checkValidity()) return Promise.resolve(false)
    if (!dirty.value || !settings.value) return Promise.resolve(true)
    pending = persist().finally(() => {
      pending = null
    })
    return pending
  }
  watch(
    active,
    value => {
      if (value && !dirty.value) void load()
    },
    { immediate: true }
  )
  onBeforeUnmount(() => {
    void save()
  })
  return {
    form,
    settings,
    error,
    loading,
    saving,
    dirty,
    globalApi,
    change,
    selectProvider,
    selectOnlineModel,
    onlineModels,
    load,
    save,
  }
}
