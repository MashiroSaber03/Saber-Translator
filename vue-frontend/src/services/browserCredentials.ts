import { apiClient } from '@/api/client'
import type { V2CredentialSummary, V2SettingsDocument, V2SettingsTransaction } from '@/api/v2/settings'
import { ONLINE_CONNECTION_DOMAIN, ONLINE_MODELS_DOMAIN, type OnlineModelCatalog } from '@/config/onlineModels'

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
  if (record.ownerUserId !== ownerUserId) throw new Error('设置会话已切换')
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
    let secret = record.domain === 'ai_vision_ocr'
      ? { api_key: record.secret.ai_vision_api_key ?? '' }
      : record.secret
    const migrated = catalog.models.find(model => model.connection.id === id)
    if (migrated?.operation === 'translation' && ['baidu_translate', 'youdao_translate'].includes(record.provider)) {
      const legacy = document.providerSettings.find(value =>
        value.domain === record.domain && value.provider === record.provider && !value.payload.onlineModelId)
      const appSecret = legacy?.payload.modelName
      if (typeof appSecret !== 'string' || !appSecret) continue
      secret = { api_key: record.secret.api_key ?? '', app_secret: appSecret }
    }
    try {
      await transact<IDBValidKey>('readwrite', store => store.add({
        ...record, key, domain: ONLINE_CONNECTION_DOMAIN, provider: id, secret,
      }))
    } catch (error) {
      // Another tab may have already transferred this key.
      if (!(error instanceof DOMException) || error.name !== 'ConstraintError') throw error
    }
  }
}

export async function restoreBrowserCredentialLeases(document: V2SettingsDocument): Promise<V2CredentialSummary[]> {
  if (!usesBrowserCredentials()) return []
  const owner = ownerUserId
  const catalog = document.settings.find(row => row.domain === ONLINE_MODELS_DOMAIN)?.payload as OnlineModelCatalog | undefined
  const pending = new Set(document.pendingCredentialRefs)
  let records = await loadRecords()
  if (owner !== ownerUserId) return []
  if (catalog && records.some(record => record.domain !== ONLINE_CONNECTION_DOMAIN)) {
    await migrateBrowserModels(document, records)
    records = await loadRecords()
  }
  if (owner !== ownerUserId) return []
  const active = new Set(catalog?.models.map(model => model.connection.id))
  const prefill = new Set(Object.values(catalog?.providerDefaults ?? {}).map(connection => connection.id))
  const visible: V2CredentialSummary[] = []
  const leases = records.filter(record => {
    const connection = record.domain === ONLINE_CONNECTION_DOMAIN
    const inUse = connection && active.has(record.provider)
    if (inUse || (connection && prefill.has(record.provider))) visible.push(summary(record))
    return inUse || pending.has(`browser:${record.domain}:${record.provider}`)
  })
  await Promise.all(leases.map(uploadLease))
  return visible
}

export function prepareBrowserCredentialTransaction(transaction: V2SettingsTransaction) {
  if (!usesBrowserCredentials()) return { transaction, commit: async () => [] as V2CredentialSummary[] }
  const records = (transaction.credentialEdits ?? []).map(edit => ({
    key: recordKey(edit.domain, edit.provider),
    ownerUserId,
    domain: edit.domain,
    provider: edit.provider,
    secret: validatedSecret(edit.secret),
  }))
  return {
    transaction: {
      ...transaction,
      providerSettings: transaction.providerSettings?.map(row => {
        const clean = { ...row }
        delete clean.credentialEditRef
        delete clean.credentialVersionId
        return clean
      }),
      credentialEdits: [],
    },
    async commit(): Promise<V2CredentialSummary[]> {
      // A rejected settings revision must never replace a local key or its live lease.
      for (const record of records) {
        if (record.ownerUserId !== ownerUserId) throw new Error('设置会话已切换')
        await transact<IDBValidKey>('readwrite', store => store.put(record))
        await uploadLease(record)
      }
      return records.map(summary)
    },
  }
}
