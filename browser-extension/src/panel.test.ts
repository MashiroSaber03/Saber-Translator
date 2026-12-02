// @vitest-environment jsdom
import { nextTick } from 'vue'
import { afterEach, expect, it, vi } from 'vitest'
import factoryStyle from '../../src/shared/text_style_defaults_factory.json'



afterEach(() => vi.unstubAllGlobals())

it('edits only plugin text style and the optional DOM assistant, preserving drafts across tabs', async () => {
  document.body.innerHTML =
    '<div id="app"></div>'
  Element.prototype.scrollTo = vi.fn()
  const settings = {
    settings: [
      {
        domain: 'text_style_defaults',
        revision: 1,
        payload: {
          ...factoryStyle,
          fontFamily: 'font',
          autoFontSize: true,
          useAutoTextColor: false,
          inpaintMethod: 'solid',
          strokeEnabled: true,
        },
      },
      {
        domain: 'browser_dom_agent',
        revision: 0,
        payload: {
          provider: 'ollama',
          modelName: 'agent-model',
          customBaseUrl: '',
          openaiOptions: {
            request: { forceJsonOutput: false },
            execution: {
              useStream: false,
              rpmLimit: 0,
              businessRetries: 1,
              transportRetries: 1,
            },
          },
        },
      },
      {
        domain: 'online_models', revision: 1, payload: {
          providerDefaults: {},
          models: ['new-agent-model', 'updated-model'].map(modelName => ({
            id: modelName, modelName, operation: 'text', extraBody: {},
            connection: { id: 'account', provider: 'siliconflow', baseUrl: '' },
          })),
        },
      },
    ],
    credentials: [],
    providerSettings: [],
    bookSettings: [],
  }
  vi.stubGlobal('chrome', {
    runtime: { getManifest: () => ({ version: '1.1.3' }), sendMessage: async () => ({ ok: true, data: {} }) },
    management: { getSelf: async () => ({ installType: 'development' }) },
    storage: {
      onChanged: { addListener: vi.fn(), removeListener: vi.fn() },
      local: {
        get: async () => ({
          'saber-extension-settings-v1': {
            token: 'test-pairing-token',
            serverPort: 5000,
            domains: {},
          },
        }),
      },
    },
  })
  const transactions: Array<Record<string, unknown>> = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string, init: RequestInit) => {
      if (url.endsWith('/system/models/installed'))
        return Response.json({ installedModels: ['ocr_48px', 'lama_mpe'] })
      if (url.endsWith('/settings/transactions')) {
        const transaction = JSON.parse(String(init.body))
        transactions.push(transaction)
        return Response.json({
          settings: transaction.settings.map((row: { domain: string; baseRevision: number }) => ({ domain: row.domain, revision: row.baseRevision + 1 })),
          providerSettings: transaction.providerSettings.map((row: { domain: string; provider: string; baseRevision: number }) => ({ domain: row.domain, provider: row.provider, revision: row.baseRevision + 1 })),
          credentials: transaction.credentialEdits.map((row: { domain: string; provider: string; secret: unknown }) => ({ ...row, credentialId: 'key', credentialVersionId: 'version', revision: 1, currentVersion: 1, hasKey: true })),
          bookSettings: [], prompts: [],
        })
      }
      if (url.includes('/settings?')) {
        const domains = new URL(url).searchParams.get('domains')
        if (domains === 'online_models') {
          return Response.json({ ...settings, settings: settings.settings.filter(row => row.domain === domains) })
        }
        expect(domains).toBe('text_style_defaults,browser_dom_agent,online_models')
        return Response.json(settings)
      }
      if (url.endsWith('/fonts'))
        return Response.json({
          items: [{ id: 'font', displayName: '测试字体' }],
        })
      if (url.includes('/jobs?'))
        return Response.json({
          items: [],
          workerOnline: true,
          queuePaused: false,
        })
      throw new Error(`Unexpected endpoint ${url}`)
    }),
  )
  vi.stubGlobal('matchMedia', () => ({ matches: false, addEventListener: vi.fn() }))
  vi.stubGlobal('IntersectionObserver', class { observe() {} disconnect() {} })
  await import('./panel')
  await vi.waitFor(() => expect(document.querySelector('[aria-label="翻译配置"]')).not.toBeNull())
  document.querySelector<HTMLButtonElement>('[aria-label="翻译配置"]')!.click()
  const input = (label: string) => {
    const node = document.querySelector<HTMLInputElement | HTMLSelectElement>(`[aria-label="${label}"]`)
    const fieldLabel = [...document.querySelectorAll('label')].find(node => node.textContent?.trim() === label)
    return (node ?? fieldLabel?.querySelector<HTMLInputElement>('input') ?? null)!
  }
  const edit = async (label: string, value: string) => {
    const node = input(label)
    if (node.tagName === 'BUTTON') {
      node.click()
      await nextTick()
      document.querySelector<HTMLElement>(`[data-value="${value}"]`)!.click()
      await nextTick()
      return
    }
    node.value = value
    node.dispatchEvent(new Event('input'))
    node.dispatchEvent(new Event('change'))
    await nextTick()
  }
  const toggle = async (label: string, checked: boolean) => {
    const node = input(label) as HTMLInputElement
    node.checked = checked
    node.dispatchEvent(new Event('change'))
    await nextTick()
  }
  const selectAgentModel = async (name: string) => {
    const trigger = document.querySelector<HTMLButtonElement>('[aria-haspopup="dialog"][aria-label^="模型"]')!
    const popup = document.getElementById(trigger.getAttribute('aria-controls')!)!
    Object.defineProperty(popup, 'hidePopover', { value: vi.fn(), configurable: true })
    popup.dispatchEvent(Object.assign(new Event('toggle'), { newState: 'open' }))
    await nextTick()
    const option = [...popup.querySelectorAll<HTMLButtonElement>('button[aria-pressed]')]
      .find(node => node.querySelector('strong')?.textContent === name)!
    option.click()
    popup.dispatchEvent(Object.assign(new Event('toggle'), { newState: 'closed' }))
    await nextTick()
  }
  await vi.waitFor(() => expect(input('配置分类')).not.toBeNull())
  await edit('配置分类', 'style')
  await vi.waitFor(() => expect(input('文本字体')).not.toBeNull())
  expect(transactions).toHaveLength(0)
  expect(document.body.textContent).not.toContain('保存插件配置')
  expect(document.body.textContent).not.toContain('重新读取')
  for (const label of [
    '目标语言',
    'OCR 引擎',
    '文本检测',
    '并行翻译',
    '普通翻译提示词',
  ])
    expect(input(label)).toBeNull()
  expect(input('字号').disabled).toBe(true)
  await toggle('自动计算初始字号', false)
  expect(input('字号').disabled).toBe(false)
  await toggle('自动识别文字颜色', true)
  expect(input('文字颜色').disabled).toBe(true)
  await edit('气泡填充方式', 'lama_mpe')
  expect(input('填充颜色')).toBeNull()
  await toggle('启用描边', false)
  expect(input('描边颜色')).toBeNull()
  await toggle('启用描边', true)
  await edit('描边宽度 (px)', '1.2')
  await edit('行内对齐', 'center')
  await edit('文本块对齐', 'end')
  document.querySelector<HTMLButtonElement>('[aria-label="任务中心"]')!.click()
  await vi.waitFor(() =>
    expect(document.body.textContent).toContain('暂无任务'),
  )
  document.querySelector<HTMLButtonElement>('[aria-label="翻译配置"]')!.click()
  await vi.waitFor(() => expect(input('描边宽度 (px)')?.value).toBe('1.2'))
  await selectAgentModel('new-agent-model')
  await vi.waitFor(() => expect(transactions).toHaveLength(1))
  expect(transactions[0]).toMatchObject({
    settings: [
      {
        domain: 'text_style_defaults',
        baseRevision: 1,
        payload: { strokeWidth: 1.2, inlineAlign: 'center', blockAlign: 'end' },
      },
      {
        domain: 'browser_dom_agent',
        baseRevision: 0,
        payload: { provider: 'new-agent-model' },
      },
    ],
    providerSettings: [
      {
        domain: 'browser_dom_agent',
        provider: 'new-agent-model',
      },
    ],
    credentialEdits: [],
  })
  expect(input('API Key')).toBeNull()
  await selectAgentModel('updated-model')
  await vi.waitFor(() => expect(transactions).toHaveLength(2))
  expect(transactions[1]).toMatchObject({
    settings: [{ domain: 'browser_dom_agent', payload: { provider: 'updated-model' } }],
    credentialEdits: [],
    providerSettings: [{ provider: 'updated-model', baseRevision: 0, credentialVersionId: null }],
  })
})
