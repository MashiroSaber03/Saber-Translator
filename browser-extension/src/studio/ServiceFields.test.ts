// @vitest-environment jsdom
import { createApp, nextTick, reactive, type App } from 'vue'
import { afterEach, expect, it, vi } from 'vitest'
import ServiceFields from './ServiceFields.vue'
let app: App
const config = {
  provider: 'siliconflow',
  modelName: 'test-model',
  customBaseUrl: 'https://example.invalid/v1',
  openaiOptions: {
    request: { forceJsonOutput: false },
    execution: { useStream: false, rpmLimit: 0, businessRetries: 1, transportRetries: 1 },
  },
}
async function mount(overrides: Record<string, unknown> = {}) {
  document.body.innerHTML = '<div id="app"></div>'
  const api = vi.fn().mockResolvedValue({ models: [], success: true, message: '测试成功' })
  app = createApp(ServiceFields, {
    config,
    domain: 'translation',
    capability: 'translation',
    api,
    onlineModels: [],
    ...overrides,
  })
  app.mount('#app')
  await nextTick()
  return api
}
const click = (text: string) =>
  [...document.querySelectorAll('button')].find(b => b.textContent?.trim() === text)!.click()
afterEach(() => {
  app.unmount()
  vi.unstubAllGlobals()
})
it('allows Sakura streaming to be disabled without hiding its switch', async () => {
  const draft = reactive({ ...config, provider: 'sakura',
    openaiOptions: { ...config.openaiOptions, execution: { ...config.openaiOptions.execution, useStream: true } },
  })
  const changed = vi.fn(patch => Object.assign(draft, patch))
  await mount({ config: draft, onChange: changed })
  const input = [...document.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')]
    .find(node => node.closest('label')?.textContent?.includes('流式调用'))!
  expect(input.checked).toBe(true)
  input.click()
  await nextTick()
  expect(draft.openaiOptions.execution.useStream).toBe(false)
  expect(input.checked).toBe(false)
})
it('hides unsupported controls for traditional translators while retaining retry settings', async () => {
  const draft = reactive({ ...config, provider: 'caiyun' })
  await mount({ config: draft })
  expect(document.body.textContent).not.toContain('模型名称')
  expect(document.body.textContent).not.toContain('源语言 (可选)')
  expect(document.body.textContent).not.toContain('RPM 限制')
  expect(document.body.textContent).not.toContain('流式调用')
  expect(document.body.textContent).not.toContain('附加请求字段')
  expect(document.body.textContent).toContain('业务重试次数')
  draft.provider = 'baidu_translate'
  await nextTick()
  expect(document.body.textContent).not.toContain('App Key')
  draft.provider = 'siliconflow'
  await nextTick()
  expect(document.body.textContent).not.toContain('本地模型名称')
  expect(document.body.textContent).toContain('流式调用')
  expect(document.body.textContent).toContain('附加请求字段')
})
it('filters catalogue options to the selected role without displaying credentials', async () => {
  vi.stubGlobal('IntersectionObserver', class {
    observe() {}
    disconnect() {}
  })
  const selection = vi.fn()
  const connection = { id: 'account', provider: 'siliconflow', baseUrl: '' }
  const models = [
    { id: 'chat', connection, modelName: 'chat-example', operation: 'text', extraBody: {} },
    { id: 'vec', connection, modelName: 'embed-example', operation: 'embedding', extraBody: {} },
  ]
  const api = vi.fn().mockResolvedValue({
    settings: [{ domain: 'online_models', payload: { providerDefaults: {}, models } }],
  })
  await mount({
    api,
    onSelectOnline: selection,
  })
  const popup = document.querySelector<HTMLElement>('[popover]')!
  Object.defineProperty(popup, 'hidePopover', { value: vi.fn() })
  popup.dispatchEvent(Object.assign(new Event('toggle'), { newState: 'open' }))
  await vi.waitFor(() => expect(popup.textContent).toContain('chat-example'))
  expect(api).toHaveBeenCalledWith('/settings?domains=online_models')
  const options = [...popup.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')]
  expect(options.some(option => option.textContent?.includes('embed-example'))).toBe(false)
  options.find(option => option.textContent?.includes('chat-example'))!.click()
  expect(selection).toHaveBeenCalledWith(expect.objectContaining({ id: 'chat' }))
  expect(document.querySelector('input[type=password]')).toBeNull()
})

it('keeps model discovery available for Ollama', async () => {
  const api = await mount({ config: { ...config, provider: 'ollama', customBaseUrl: '' } })
  click('获取模型列表')
  expect(api).toHaveBeenCalledWith('/model-catalog', 'POST', {
    provider: 'ollama', domain: 'translation', baseUrl: '',
  })
})

it.each([
  ['translation', 'translation'],
  ['hq', 'hqTranslation'],
  ['ai_vision_ocr', 'visionOcr'],
])('offers Ollama for %s', async (domain, capability) => {
  vi.stubGlobal('IntersectionObserver', class {
    observe() {}
    disconnect() {}
  })
  await mount({ domain, capability })
  const popup = document.querySelector<HTMLElement>('[popover]')!
  popup.dispatchEvent(Object.assign(new Event('toggle'), { newState: 'open' }))
  await vi.waitFor(() => expect(popup.textContent).toContain('Ollama (本地)'))
})

it('uses the Sakura diagnostic without OpenAI fields', async () => {
  const api = await mount({ config: { ...config, provider: 'sakura' } })
  click('测试连接')
  expect(api).toHaveBeenCalledWith('/connection-tests/sakura', 'POST', {
    domain: 'translation', baseUrl: config.customBaseUrl,
  })
})

it('uses the OCR diagnostic for the local visual model', async () => {
  const api = await mount({
    domain: 'ai_vision_ocr', capability: 'visionOcr',
    config: { ...config, provider: 'ollama', customBaseUrl: '', prompt: 'Read text' },
  })
  click('测试连接')
  expect(api).toHaveBeenCalledWith('/connection-tests/ai_vision_ocr', 'POST',
    expect.objectContaining({
      provider: 'ollama', domain: 'ai_vision_ocr', model: 'test-model', prompt: 'Read text',
    }))
})

it('ignores a failed diagnostic after switching away from its provider', async () => {
  const draft = reactive({ ...config, provider: 'ollama' })
  const api = await mount({ config: draft })
  let reject!: (error: Error) => void
  api.mockImplementation(() => new Promise((_resolve, fail) => { reject = fail }))
  click('测试连接')
  draft.provider = 'siliconflow'
  await nextTick()
  reject(new Error('上一个服务商无法连接'))
  await new Promise(resolve => setTimeout(resolve, 0))
  expect(document.body.textContent).not.toContain('上一个服务商无法连接')
})
