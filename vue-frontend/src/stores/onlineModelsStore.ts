import { computed, ref } from 'vue'
import { defineStore } from 'pinia'
import { getV2Settings, saveV2SettingsTransaction, type V2CredentialSummary } from '@/api/v2/settings'
import {
  ONLINE_CONNECTION_DOMAIN, ONLINE_MODELS_DOMAIN,
  type OnlineModelCatalog,
} from '@/config/onlineModels'
import { prepareBrowserCredentialTransaction, restoreBrowserCredentialLeases } from '@/services/browserCredentials'

export const useOnlineModelsStore = defineStore('onlineModels', () => {
  const catalog = ref<OnlineModelCatalog>({ providerDefaults: {}, models: [] })
  const loaded = ref(false)
  const loading = ref(false)
  const error = ref('')
  let revision = 0
  let generation = 0
  let pending: Promise<void> | undefined
  const credentials = new Map<string, V2CredentialSummary>()

  const choices = computed(() => catalog.value.models)

  function rememberCredentials(rows: V2CredentialSummary[]) {
    for (const row of rows) {
      if (row.domain === ONLINE_CONNECTION_DOMAIN) credentials.set(row.provider, row)
    }
  }

  function secret(id: string): Record<string, string> {
    const fields = credentials.get(id)?.secret ?? {}
    return Object.fromEntries(Object.entries(fields).filter(
      (field): field is [string, string] => typeof field[1] === 'string',
    ))
  }

  async function load(force = false): Promise<void> {
    if (pending) return pending
    if (loaded.value && !force) return
    const context = generation
    error.value = ''
    loading.value = true
    const operation = (async () => {
      try {
        const document = await getV2Settings([ONLINE_MODELS_DOMAIN, ONLINE_CONNECTION_DOMAIN])
        const browser = await restoreBrowserCredentialLeases(document)
        if (context !== generation) return
        const entry = document.settings.find(row => row.domain === ONLINE_MODELS_DOMAIN)
        catalog.value = entry ? entry.payload as OnlineModelCatalog : { providerDefaults: {}, models: [] }
        revision = entry?.revision ?? 0
        credentials.clear()
        rememberCredentials([...document.credentials, ...browser])
        loaded.value = true
      } catch (cause) {
        if (context === generation) {
          error.value = cause instanceof Error ? cause.message : '在线模型加载失败'
        }
      } finally {
        if (context === generation) loading.value = false
      }
    })()
    pending = operation
    try {
      await operation
    } finally {
      if (pending === operation) pending = undefined
    }
  }

  async function save(next: OnlineModelCatalog, credential?: { id: string; secret: Record<string, string> }): Promise<void> {
    if (!loaded.value) throw new Error('请先加载在线模型')
    const context = generation
    const prepared = await prepareBrowserCredentialTransaction({
      settings: [{ domain: ONLINE_MODELS_DOMAIN, payload: next, baseRevision: revision }],
      credentialEdits: credential ? [{
        domain: ONLINE_CONNECTION_DOMAIN,
        provider: credential.id,
        baseRevision: 0,
        clientRef: credential.id,
        secret: credential.secret,
      }] : [],
    })
    if (context !== generation) throw new Error('设置会话已切换')
    const result = await saveV2SettingsTransaction(prepared.transaction)
    if (context !== generation) throw new Error('设置会话已切换')
    revision = result.settings.find(row => row.domain === ONLINE_MODELS_DOMAIN)!.revision
    catalog.value = next
    rememberCredentials([...result.credentials, ...prepared.summaries])
  }

  function reset() {
    generation++
    pending = undefined
    catalog.value = { providerDefaults: {}, models: [] }
    credentials.clear()
    revision = 0
    loaded.value = false
    loading.value = false
    error.value = ''
  }

  return { catalog, choices, loaded, loading, error, load, save, secret, reset }
})
