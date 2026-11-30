import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, expect, it, vi } from 'vitest'
import { useRuntimeStore } from './runtimeStore'
import { usePublicUserAccess } from '../composables/usePublicUserAccess'

const api = vi.hoisted(() => ({ getCapabilities: vi.fn() }))
vi.mock('@/api/v2/auth', () => api)
beforeEach(() => { setActivePinia(createPinia()); vi.clearAllMocks() })

it('refreshes one shared inventory and retains it on transient errors', async () => {
  const store = useRuntimeStore()
  store.assumeLocalForTests()
  const initial = { ...store.capabilities! }
  const updated = { ...initial, installedModels: ['paddle_ocr'] }
  let finish!: (value: typeof updated) => void
  api.getCapabilities.mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
  const first = store.load(true)
  const second = store.load(true)
  expect(api.getCapabilities).toHaveBeenCalledTimes(1)
  finish(updated)
  await Promise.all([first, second])
  expect(store.capabilities!.installedModels).toEqual(['paddle_ocr'])
  const current = store.capabilities
  api.getCapabilities.mockResolvedValueOnce(updated)
  await store.load(true)
  expect(store.capabilities).toBe(current)
  await store.load()
  expect(api.getCapabilities).toHaveBeenCalledTimes(2)
  api.getCapabilities.mockRejectedValueOnce(new Error('offline'))
  await expect(store.load(true)).rejects.toThrow('offline')
  expect(store.capabilities!.installedModels).toEqual(['paddle_ocr'])
})

it('distinguishes missing weights from public policy restrictions', () => {
  const store = useRuntimeStore()
  store.assumeLocalForTests()
  store.capabilities = { ...store.capabilities!, installedModels: ['lama_manga'] }
  const access = usePublicUserAccess()
  expect(access.modelAllowed('lama_manga')).toBe(true)
  expect(access.modelAllowed('litelama')).toBe(false)
  expect(access.modelPermitted('litelama')).toBe(true)
  store.capabilities.profile = 'public'
  store.capabilities.publicUserPolicy.models.lama_manga = false
  expect(access.modelPermitted('lama_manga')).toBe(false)
  expect(access.modelAllowed('lama_manga')).toBe(false)
  store.capabilities.installedModels.push('detector_ctd', 'detector_default')
  store.capabilities.publicUserPolicy.models.detector_default = false
  expect(access.modelAllowed('detector_ctd')).toBe(false)
})
