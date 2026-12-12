import { computed, ref, shallowRef } from 'vue'
import { defineStore } from 'pinia'
import {
  getV2Settings, saveV2SettingsTransaction,
  type V2CredentialSummary, type V2SettingsDocument, type V2SettingsTransactionResult,
} from '@/api/v2/settings'
import {
  ONLINE_CONNECTION_DOMAIN, ONLINE_MODELS_DOMAIN,
  type OnlineModelCatalog,
} from '@/config/onlineModels'
import { prepareBrowserCredentialTransaction, restoreBrowserCredentialLeases } from '@/services/browserCredentials'

export type ModelRemoval = {
  ids: Set<string>
  unbound: NonNullable<V2SettingsTransactionResult['modelUnbindings']>
}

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
  const lastRemoval = shallowRef<ModelRemoval>()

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

  // The app bootstrap already reads the catalog. Opening a picker or the
  // settings modal shouldn't submit the same browser credentials again.
  async function hydrate(document: V2SettingsDocument, force = false): Promise<void> {
    const entry = document.settings.find(row => row.domain === ONLINE_MODELS_DOMAIN)
    if (!force && (!entry || (loaded.value && entry.revision <= revision))) return
    const context = generation
    const browser = await restoreBrowserCredentialLeases(document)
    if (context !== generation) return
    catalog.value = entry ? entry.payload as OnlineModelCatalog : { providerDefaults: {}, models: [] }
    revision = entry?.revision ?? 0
    credentials.clear()
    rememberCredentials([...document.credentials, ...browser])
    loaded.value = true
    error.value = ''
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
        if (context === generation) await hydrate(document, true)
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
    const prepared = prepareBrowserCredentialTransaction({
      settings: [{ domain: ONLINE_MODELS_DOMAIN, payload: next, baseRevision: revision }],
      credentialEdits: credential ? [{
        domain: ONLINE_CONNECTION_DOMAIN,
        provider: credential.id,
        baseRevision: 0,
        clientRef: credential.id,
        secret: credential.secret,
      }] : [],
    })
    const result = await saveV2SettingsTransaction(prepared.transaction)
    if (context !== generation) throw new Error('设置会话已切换')
    revision = result.settings.find(row => row.domain === ONLINE_MODELS_DOMAIN)!.revision
    const removed = new Set(catalog.value.models.map(model => model.id))
    for (const model of next.models) removed.delete(model.id)
    catalog.value = next
    if (removed.size) lastRemoval.value = { ids: removed, unbound: result.modelUnbindings ?? [] }
    const browser = await prepared.commit()
    if (context !== generation) throw new Error('设置会话已切换')
    rememberCredentials([...result.credentials, ...browser])
  }

  function reset() {
    generation++
    lastRemoval.value = undefined
    pending = undefined
    catalog.value = { providerDefaults: {}, models: [] }
    credentials.clear()
    revision = 0
    loaded.value = false
    loading.value = false
    error.value = ''
  }

  return { catalog, choices, lastRemoval, loaded, loading, error, hydrate, load, save, secret, reset }
})
