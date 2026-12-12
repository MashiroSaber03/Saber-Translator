import { afterEach, expect, it, vi } from 'vitest'
import { createPinia } from 'pinia'
import { useOnlineModelsStore } from '@/stores/onlineModelsStore'
import {
  configureBrowserCredentials,
  prepareBrowserCredentialTransaction,
} from '@/services/browserCredentials'
import type { V2SettingsDocument, V2SettingsTransaction } from '@/api/v2/settings'

const { upload } = vi.hoisted(() => ({
  upload: vi.fn().mockResolvedValue({}),
}))
vi.mock('@/api/client', () => ({ apiClient: { put: upload } }))

afterEach(() => {
  configureBrowserCredentials(false)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
})

function storageTransaction(change?: V2SettingsTransaction) {
  const request = {
    result: 'saved-key',
    error: null as Error | null,
    onsuccess: null as (() => void) | null,
    onerror: null as (() => void) | null,
  }
  const put = vi.fn(() => request)
  const transaction = {
    objectStore: () => ({ put }),
    error: null as Error | null,
    oncomplete: null as (() => void) | null,
    onabort: null as (() => void) | null,
    onerror: null as (() => void) | null,
  }
  const close = vi.fn()
  vi.stubGlobal('indexedDB', {
    open: () => {
      const opened = {
        result: { transaction: () => transaction, close },
        onsuccess: null as (() => void) | null,
      }
      queueMicrotask(() => opened.onsuccess?.())
      return opened
    },
  })
  configureBrowserCredentials(true, 'test-user')
  const prepared = prepareBrowserCredentialTransaction(change ?? {
    credentialEdits: [{
      domain: 'translation',
      provider: 'custom',
      secret: { apiKey: 'test-key' },
      baseRevision: 0,
      clientRef: 'test-credential',
    }],
  })
  expect(put).not.toHaveBeenCalled()
  expect(prepared.transaction.credentialEdits).toEqual([])
  return { transaction, request, put, close, pending: prepared.commit() }
}

it('uploads the lease only after the local credential transaction commits', async () => {
  const { transaction, request, put, close, pending } = storageTransaction()
  await vi.waitFor(() => expect(put).toHaveBeenCalledOnce())
  request.onsuccess?.()
  await Promise.resolve()
  expect(upload).not.toHaveBeenCalled()
  expect(close).not.toHaveBeenCalled()
  transaction.oncomplete?.()
  await pending
  expect(upload).toHaveBeenCalledOnce()
  expect(close).toHaveBeenCalledOnce()
})

it('does not upload a lease when the local transaction aborts after request success', async () => {
  const { transaction, request, put, close, pending } = storageTransaction()
  const rejected = expect(pending).rejects.toThrow('commit failed')
  await vi.waitFor(() => expect(put).toHaveBeenCalledOnce())
  request.onsuccess?.()
  transaction.error = new Error('commit failed')
  transaction.onabort?.()
  await rejected
  expect(upload).not.toHaveBeenCalled()
  expect(close).toHaveBeenCalledOnce()
})

it('clearing a provider stores an empty browser field and uploads the empty value', async () => {
  const { transaction, put, pending } = storageTransaction({
    credentialEdits: [{ domain: 'translation', provider: 'custom', baseRevision: 0,
      secret: { api_key: '' }, clientRef: 'cleared-key' }],
  })
  await vi.waitFor(() => expect(put).toHaveBeenCalledWith(expect.objectContaining({ secret: { api_key: '' } })))
  expect(upload).not.toHaveBeenCalled()
  transaction.oncomplete?.()
  expect(await pending).toEqual([expect.objectContaining({ hasKey: false, secret: { api_key: '' } })])
  expect(upload).toHaveBeenCalledWith('/api/v2/browser-credentials/translation/custom', { secret: { api_key: '' } })
})

it('does not touch the local store or upload leases for rejected settings', () => {
  const open = vi.fn()
  vi.stubGlobal('indexedDB', { open })
  configureBrowserCredentials(true, 'test-user')
  const staged = prepareBrowserCredentialTransaction({
    credentialEdits: [{ domain: 'online_model_connection', provider: 'new', baseRevision: 0,
      secret: { api_key: 'discarded' }, clientRef: 'new' }],
  })
  expect(staged.transaction.credentialEdits).toEqual([])
  expect(open).not.toHaveBeenCalled()
  expect(upload).not.toHaveBeenCalled()
})

it('only renews active and pending leases and keeps prefill local', async () => {
  configureBrowserCredentials(true, 'alice')
  const records = ['active', 'prefill', 'pending', 'deleted', 'other'].map(provider => ({
    ownerUserId: provider === 'other' ? 'bob' : 'alice',
    domain: 'online_model_connection', provider, secret: { api_key: provider },
  }))
  vi.stubGlobal('indexedDB', { open() {
    const tx = { objectStore: () => ({ getAll: () => ({ result: records }) }), oncomplete: null as (() => void) | null }
    const opened = {
      result: { transaction: () => tx, close: vi.fn() },
      onsuccess: null as (() => void) | null,
    }
    queueMicrotask(() => { opened.onsuccess?.(); queueMicrotask(() => tx.oncomplete?.()) })
    return opened
  } })
  const document: V2SettingsDocument = {
    settings: [{ domain: 'online_models', revision: 3, payload: {
      providerDefaults: { custom: { id: 'prefill' } },
      models: [{ connection: { id: 'active' } }, { connection: { id: 'other' } }],
    } }],
    providerSettings: [], credentials: [], bookSettings: [],
    pendingCredentialRefs: ['browser:online_model_connection:pending'],
  }
  const models = useOnlineModelsStore(createPinia())
  await models.hydrate(document)
  await models.load()
  await models.hydrate(document)
  expect(models.secret('active')).toEqual({ api_key: 'active' })
  expect(models.secret('prefill')).toEqual({ api_key: 'prefill' })
  expect(models.secret('pending')).toEqual({})
  expect(upload.mock.calls.map(([, data]) => data.secret.api_key)).toEqual(['active', 'pending'])
})
