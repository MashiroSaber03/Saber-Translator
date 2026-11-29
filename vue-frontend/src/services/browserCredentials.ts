import { apiClient } from '@/api/client'
import { getV2Settings, saveV2SettingsTransaction, type V2SettingsDocument } from '@/api/v2/settings'
import type {
  V2CredentialEdit,
  V2CredentialSummary,
  V2SettingsTransaction,
} from '@/api/v2/settings'
import { ONLINE_CONNECTION_DOMAIN, ONLINE_MODELS_DOMAIN, type OnlineModelCatalog } from '@/config/onlineModels'
import { createUuid } from '@/utils/uuid'

const DATABASE_NAME = 'saber-public-credentials'
const STORE_NAME = 'credentials'

interface BrowserCredentialRecord {
  key: string
  ownerUserId: string
  domain: string
  provider: string
  secret: Record<string, string>
}

let enabled = false
let ownerUserId = ''

export function configureBrowserCredentials(active: boolean, userId = ''): void {
  enabled = active
  ownerUserId = active ? userId : ''
}

export function usesBrowserCredentials(): boolean {
  return enabled && Boolean(ownerUserId)
}

function recordKey(domain: string, provider: string): string {
  return `${ownerUserId}\0${domain}\0${provider}`
}

function openDatabase(): Promise<IDBDatabase> {
  if (!globalThis.indexedDB) {
    return Promise.reject(new Error('当前浏览器不支持本地密钥存储'))
  }
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DATABASE_NAME)
    request.onupgradeneeded = () => {
      const database = request.result
      if (!database.objectStoreNames.contains(STORE_NAME)) {
        database.createObjectStore(STORE_NAME, { keyPath: 'key' })
      }
    }
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error ?? new Error('无法打开浏览器密钥库'))
  })
}

async function transact<T>(
  mode: IDBTransactionMode,
  operation: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  const database = await openDatabase()
  try {
    return await new Promise<T>((resolve, reject) => {
      const transaction = database.transaction(STORE_NAME, mode)
      const request = operation(transaction.objectStore(STORE_NAME))
      transaction.oncomplete = () => resolve(request.result)
      request.onerror = () => reject(request.error ?? new Error('浏览器密钥库操作失败'))
      transaction.onerror = () => reject(transaction.error ?? new Error('浏览器密钥库事务失败'))
      transaction.onabort = () => reject(transaction.error ?? new Error('浏览器密钥库事务失败'))
    })
  } finally {
    database.close()
  }
}

function validatedSecret(value: Record<string, unknown>): Record<string, string> {
  const entries = Object.entries(value)
  if (entries.length === 0 || entries.some(([, child]) => typeof child !== 'string')) {
    throw new Error('API Key 内容无效')
  }
  return Object.fromEntries(entries) as Record<string, string>
}

async function loadRecords(): Promise<BrowserCredentialRecord[]> {
  if (!usesBrowserCredentials()) return []
  const records = await transact<BrowserCredentialRecord[]>('readonly', store => store.getAll())
  return records.filter(record => record.ownerUserId === ownerUserId)
}

async function uploadLease(record: BrowserCredentialRecord): Promise<void> {
  await apiClient.put(
    `/api/v2/browser-credentials/${encodeURIComponent(record.domain)}/${encodeURIComponent(record.provider)}`,
    { secret: record.secret },
  )
}

function summary(record: BrowserCredentialRecord): V2CredentialSummary {
  const reference = `browser:${record.domain}:${record.provider}`
  return {
    credentialId: reference,
    credentialVersionId: reference,
    domain: record.domain,
    provider: record.provider,
    secret: { ...record.secret },
    hasKey: Object.values(record.secret).some(value => value !== ''),
    currentVersion: 1,
    revision: 0,
  }
}

async function legacyConnectionId(record: BrowserCredentialRecord): Promise<string> {
  const namespace = [107, 167, 184, 17, 157, 173, 17, 209, 128, 180, 0, 192, 79, 212, 48, 200]
  const name = new TextEncoder().encode(`saber/online-models/${record.domain}/${record.provider}`)
  const bytes = new Uint8Array(namespace.length + name.length)
  bytes.set(namespace)
  bytes.set(name, namespace.length)
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-1', bytes)).slice(0, 16)
  digest[6] = (digest[6]! & 0x0f) | 0x50
  digest[8] = (digest[8]! & 0x3f) | 0x80
  const hex = Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('')
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-')
}

async function migrateBrowserModels(document: V2SettingsDocument, records: BrowserCredentialRecord[]): Promise<void> {
  const owner = ownerUserId
  const row = document.settings.find(value => value.domain === ONLINE_MODELS_DOMAIN)
  if (!row) return
  const catalog = structuredClone(row.payload) as OnlineModelCatalog
  const connections = new Set([
    ...Object.values(catalog.providerDefaults).map(value => value.id),
    ...catalog.models.map(model => model.connection.id),
  ])
  for (const record of records) {
    if (record.domain === ONLINE_CONNECTION_DOMAIN || !globalThis.crypto?.subtle) continue
    const id = await legacyConnectionId(record)
    if (owner !== ownerUserId) return
    const key = recordKey(ONLINE_CONNECTION_DOMAIN, id)
    if (!connections.has(id) || records.some(value => value.key === key)) continue
    const secret = record.domain === 'ai_vision_ocr'
      ? { api_key: record.secret.ai_vision_api_key ?? '' }
      : record.secret
    try {
      await transact<IDBValidKey>('readwrite', store => store.add({
        ...record, key, domain: ONLINE_CONNECTION_DOMAIN, provider: id, secret,
      }))
    } catch (error) {
      // Another tab may have already transferred this key.
      if (!(error instanceof DOMException) || error.name !== 'ConstraintError') throw error
    }
  }

  // These two legacy services kept half of the credential in the provider row.
  const change: V2SettingsTransaction = { settings: [], providerSettings: [], credentialEdits: [] }
  for (const record of records) {
    if (record.domain !== 'translation' || !['baidu_translate', 'youdao_translate'].includes(record.provider)) continue
    const provider = document.providerSettings.find(value =>
      value.domain === record.domain && value.provider === record.provider)
    const appSecret = provider?.payload.modelName
    if (!provider || typeof appSecret !== 'string' || !appSecret || !record.secret.api_key
        || provider.payload.onlineModelId) continue
    const connectionId = createUuid()
    const modelId = createUuid()
    const { modelName: _name, customBaseUrl: _url, ...payload } = provider.payload
    const connection = { id: connectionId, provider: record.provider, baseUrl: '' }
    catalog.providerDefaults[record.provider] ??= connection
    catalog.models.push({ id: modelId, connection, modelName: '', tags: ['text'], extraBody: {} })
    change.credentialEdits!.push({
      domain: ONLINE_CONNECTION_DOMAIN, provider: connectionId, baseRevision: 0, clientRef: connectionId,
      secret: { api_key: record.secret.api_key, app_secret: appSecret },
    })
    change.providerSettings!.push({
      domain: record.domain, provider: record.provider, baseRevision: provider.revision,
      payload: { ...payload, onlineModelId: modelId },
    })
  }
  if (!change.providerSettings!.length || owner !== ownerUserId) return
  change.settings!.push({ domain: ONLINE_MODELS_DOMAIN, payload: catalog, baseRevision: row.revision })
  const prepared = await prepareBrowserCredentialTransaction(change)
  if (owner !== ownerUserId) return
  try {
    await saveV2SettingsTransaction(prepared.transaction)
  } catch (error) {
    if ((error as { status?: number }).status !== 409) throw error
  }
  Object.assign(document, await getV2Settings())
}

export async function restoreBrowserCredentialLeases(document?: V2SettingsDocument): Promise<V2CredentialSummary[]> {
  let records = await loadRecords()
  if (document && records.some(record => record.domain !== ONLINE_CONNECTION_DOMAIN)) {
    await migrateBrowserModels(document, records)
    records = await loadRecords()
  }
  // The legacy preset key is copied into a model lease during migration.
  const runtimeRecords = records.filter(record => record.domain !== 'custom_ai_profile')
  await Promise.all(runtimeRecords.map(uploadLease))
  return runtimeRecords.map(summary)
}

async function saveCredentialEdit(edit: V2CredentialEdit): Promise<BrowserCredentialRecord> {
  const record: BrowserCredentialRecord = {
    key: recordKey(edit.domain, edit.provider),
    ownerUserId,
    domain: edit.domain,
    provider: edit.provider,
    secret: validatedSecret(edit.secret),
  }
  await transact<IDBValidKey>('readwrite', store => store.put(record))
  await uploadLease(record)
  return record
}

export async function prepareBrowserCredentialTransaction(
  transaction: V2SettingsTransaction,
): Promise<{
  transaction: V2SettingsTransaction
  summaries: V2CredentialSummary[]
}> {
  if (!usesBrowserCredentials()) return { transaction, summaries: [] }
  const records = await Promise.all(
    (transaction.credentialEdits ?? []).map(saveCredentialEdit),
  )
  return {
    transaction: {
      ...transaction,
      providerSettings: (transaction.providerSettings ?? []).map(row => {
        const clean = { ...row }
        delete clean.credentialEditRef
        delete clean.credentialVersionId
        return clean
      }),
      credentialEdits: [],
    },
    summaries: records.map(summary),
  }
}
