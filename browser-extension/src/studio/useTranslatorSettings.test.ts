// @vitest-environment jsdom
import { createApp, h, ref, type App } from 'vue'
import { afterEach, expect, it, vi } from 'vitest'
import { useTranslatorSettings } from './useTranslatorSettings'
import type { PluginSettingsApi } from '../../../vue-frontend/src/types/browserExtensionSettings'
let app: App
let state: ReturnType<typeof useTranslatorSettings>
const active = ref(true)
const options = {
  request: { forceJsonOutput: false },
  execution: { useStream: false, rpmLimit: 0, businessRetries: 1, transportRetries: 1 },
}
function document() {
  return {
    settings: [
      {
        domain: 'translation',
        revision: 3,
        payload: {
          textDetector: 'default',
          ocrEngine: 'manga_ocr',
          pluginAgent: { provider: 'siliconflow' },
          imageTranslation: { provider: 'openai', onlineModelId: 'image-card' },
          proofreading: { enabled: true, rounds: [{ id: 'keep' }] },
          translation: {
            provider: 'ollama',
            modelName: 'old',
            customBaseUrl: '',
            openaiOptions: options,
            translationMode: 'batch',
          },
          hqTranslation: {
            provider: 'siliconflow',
            modelName: '',
            customBaseUrl: '',
            openaiOptions: options,
            batchSize: 3,
            prompt: 'hq',
          },
          aiVisionOcr: {
            provider: 'gemini',
            modelName: '',
            customBaseUrl: '',
            openaiOptions: options,
            prompt: 'ocr',
            promptMode: 'normal',
            minImageSize: 32,
          },
          baiduOcr: { version: 'standard', sourceLanguage: 'JAP' },
        },
      },
    ],
    credentials: [],
    providerSettings: [
      {
        domain: 'translation',
        provider: 'ollama',
        revision: 1,
        credentialVersionId: null,
        payload: {
          modelName: 'cached-model',
          customBaseUrl: '',
          openaiOptions: options,
          translationMode: 'batch',
        },
      },
    ],
    bookSettings: [],
  }
}
let revision = 3
const result = (body: any) => ({
  settings: body.settings.map((s: any) => ({ domain: s.domain, revision: ++revision })),
  providerSettings: body.providerSettings.map((s: any) => ({
    domain: s.domain,
    provider: s.provider,
    revision: s.baseRevision + 1,
  })),
  credentials: [],
  prompts: [],
})
const flush = async () => {
  await new Promise(resolve => setTimeout(resolve, 0))
}
async function mount(api: ReturnType<typeof vi.fn>) {
  active.value = true
  revision = 3
  globalThis.document.body.innerHTML = '<div id="app"></div>'
  app = createApp({
    setup() {
      state = useTranslatorSettings(api as PluginSettingsApi, active)
      return () => h('div')
    },
  })
  app.mount('#app')
  await flush()
}
afterEach(() => {
  app.unmount()
  vi.restoreAllMocks()
})
it('reads global provider memories and writes the same translation document without touching unrelated domains', async () => {
  const api = vi.fn(async (_path, method, body) => (method === 'PUT' ? result(body) : document()))
  await mount(api)
  expect(state.settings.value!.translation.modelName).toBe('cached-model')
  state.settings.value!.textDetector = 'ctd'
  state.change()
  expect(await state.save()).toBe(true)
  const [path, , body] = api.mock.calls.find(call => call[1] === 'PUT')!
  expect(path).toBe('/settings/transactions?scope=global')
  expect(body.settings).toHaveLength(1)
  expect(body.settings[0]).toMatchObject({
    domain: 'translation',
    baseRevision: 3,
    payload: { textDetector: 'ctd', proofreading: { enabled: true, rounds: [{ id: 'keep' }] } },
  })
  expect(body.credentialEdits).toEqual([])
})
it('queues edits made while a request is in flight without overwriting newer input', async () => {
  let finish!: (value: any) => void
  const api = vi.fn(async (_path, method, _body) =>
    method === 'PUT'
      ? new Promise(resolve => {
          finish = resolve
        })
      : document()
  )
  await mount(api)
  state.settings.value!.textDetector = 'ctd'
  state.change()
  const saved = state.save()
  const first = api.mock.calls.at(-1)![2]
  state.settings.value!.textDetector = 'yolo'
  state.change()
  finish(result(first))
  await flush()
  const second = api.mock.calls.at(-1)![2]
  expect(second.settings[0].payload.textDetector).toBe('yolo')
  expect(second.settings[0].baseRevision).toBe(first.settings[0].baseRevision + 1)
  finish(result(second))
  expect(await saved).toBe(true)
  expect(state.settings.value!.textDetector).toBe('yolo')
})
it('keeps failed drafts when hidden and resumes only on explicit retry', async () => {
  const api = vi.fn(async (_path, method, body) => (method === 'PUT' ? result(body) : document()))
  await mount(api)
  api.mockRejectedValueOnce(new Error('版本冲突'))
  state.settings.value!.textDetector = 'ctd'
  state.change()
  expect(await state.save()).toBe(false)
  active.value = false
  await flush()
  active.value = true
  await flush()
  expect(state.settings.value!.textDetector).toBe('ctd')
  expect(state.error.value).toContain('版本冲突')
  expect(api).toHaveBeenCalledTimes(2)
  expect(await state.save()).toBe(true)
})
it('persists a saved model by ID and restores the local model when switching back', async () => {
  const api = vi.fn(async (_path, method, body) => (method === 'PUT' ? result(body) : document()))
  await mount(api)
  const choice = {
    id: 'cloud', modelName: 'cloud-model', operation: 'text' as const,
    connection: { id: 'account', provider: 'siliconflow', baseUrl: '' }, extraBody: {},
  }
  state.selectProvider('translation', choice)
  state.selectProvider('translation', 'ollama')
  expect(state.settings.value!.translation.modelName).toBe('cached-model')
  state.selectProvider('translation', choice)
  expect(state.settings.value!.translation.onlineModelId).toBe(choice.id)
  expect(await state.save()).toBe(true)
  const body = api.mock.calls.find(call => call[1] === 'PUT')![2]
  expect(body.settings[0].payload.translation.onlineModelId).toBeUndefined()
  expect(body.settings[0].payload.imageTranslation).toEqual({ provider: 'image-card' })
  expect(JSON.stringify(body.settings)).not.toMatch(/"(?:apiKey|secretKey|onlineModelId)":/)
  expect(body.settings[0].payload.translation.provider).toBe(choice.id)
  expect(body.credentialEdits).toEqual([])
  expect(body.providerSettings).toEqual([expect.objectContaining({
    domain: 'translation', provider: choice.id,
  })])
  expect(body.providerSettings[0].payload.modelName).toBeUndefined()
})

it.each([
  ['translation', 0],
  ['hqTranslation', 7],
  ['aiVisionOcr', 0],
] as const)('switches %s options by card ID even within a single supplier', async (key, rpm) => {
  const api = vi.fn(async (_path, method, body) => method === 'PUT' ? result(body) : document())
  await mount(api)
  const first = {
    id: 'card-a', modelName: 'first', operation: 'vision' as const,
    connection: { id: 'account-a', provider: 'openai', baseUrl: '' }, extraBody: {},
  }
  const other = { ...first, id: 'card-b', modelName: 'second', extraBody: { seed: 22 } }
  state.selectProvider(key, first)
  const config = state.settings.value![key]
  config.openaiOptions.execution.rpmLimit = 45
  config.openaiOptions.request.extraBody = { seed: 11 }
  state.change(key)
  state.selectProvider(key, other)
  expect(config.openaiOptions.execution.rpmLimit).toBe(rpm)
  expect(config.openaiOptions.request.extraBody).toBeUndefined()
  expect(await state.save()).toBe(true)
  const body = api.mock.calls.at(-1)![2]
  expect(body.settings[0].payload[key].provider).toBe(other.id)
  expect(body.settings[0].payload[key]).not.toHaveProperty('apiKey')
  state.selectProvider(key, first)
  expect(config.openaiOptions.execution.rpmLimit).toBe(45)
  expect(config.openaiOptions.request.extraBody).toEqual({ seed: 11 })
})

it('does not create provider drafts or save when selecting the current provider', async () => {
  const api = vi.fn(async (_path, method, body) => method === 'PUT' ? result(body) : document())
  await mount(api)
  state.selectProvider('translation', 'ollama')
  expect(state.dirty.value).toBe(false)
  expect(await state.save()).toBe(true)
  expect(api).toHaveBeenCalledTimes(1)
})

it('binds the Baidu variant card without changing the OCR language', async () => {
  const api = vi.fn(async (_path, method, body) => method === 'PUT' ? result(body) : document())
  await mount(api)
  state.selectBaiduOcr({
    id: 'baidu-ocr', modelName: 'high_precision',
    operation: 'ocr', extraBody: {},
    connection: { id: 'baidu', provider: 'baidu_ocr', baseUrl: '' },
  })
  expect(await state.save()).toBe(true)
  const transaction = api.mock.calls.find(call => call[1] === 'PUT')![2]
  expect(transaction.credentialEdits).toEqual([])
  expect(transaction.providerSettings).toEqual([expect.objectContaining({
    domain: 'ocr', provider: 'baidu-ocr',
    payload: { sourceLanguage: 'JAP' },
  })])
})
