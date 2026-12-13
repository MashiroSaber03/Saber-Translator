import { beforeEach, describe, expect, it, vi } from 'vitest'

const { getMock, putMock } = vi.hoisted(() => ({
  getMock: vi.fn(),
  putMock: vi.fn(),
}))

vi.mock('@/api/client', () => {
  const apiClient = {
    get: getMock,
    put: putMock,
    post: vi.fn(),
    patch: vi.fn(),
    delete: vi.fn(),
    upload: vi.fn(),
  }
  return { apiClient, default: apiClient }
})

const visionId = '11111111-1111-4111-8111-111111111111'
const settingsDocument = {
  settings: [
    {
      domain: 'insight',
      payload: {
        analysis: {
          batch: {
            contextBatchCount: 3,
            layers: [
              { name: '批量分析', unitsPerGroup: 5 },
              { name: '段落总结', unitsPerGroup: 5 },
              { name: '全书总结', unitsPerGroup: 0 },
            ],
          },
        },
        vlm: { provider: 'gemini', onlineModelId: visionId },
        chat: { provider: 'gemini' },
        embedding: { provider: 'openai' },
        reranker: { provider: 'jina' },
        imageGen: { provider: 'gpt2api' },
        imageEdit: { provider: 'gpt2api' },
      },
      revision: 3,
    },
  ],
  bookSettings: [],
  providerSettings: [
    {
      domain: 'insight_vlm',
      provider: 'gemini',
      payload: {
        onlineModelId: visionId,
        modelName: 'old-model',
        customBaseUrl: '',
        openaiOptions: {
          request: {
            force_json_output: false,
            temperature: 0.3,
            extra_body: {},
          },
          execution: {
            use_stream: true,
            rpm_limit: 0,
            transport_retries: 1,
            business_retries: 0,
          },
        },
        imageMaxSize: 0,
      },
      revision: 4,
      credentialVersionId: 'credential-version-1',
    },
  ],
  credentials: [
    {
      credentialId: 'credential-1',
      credentialVersionId: 'credential-version-1',
      currentVersion: 1,
      domain: 'insight_vlm',
      hasKey: true,
      provider: 'gemini',
      revision: 5,
      secret: { api_key: 'stored-gemini-key' },
    },
  ],
}

const insightFactoryPrompts = [
  ['batch_analysis', '默认批次分析'],
  ['segment_summary', '默认段落总结'],
  ['qa_response', '默认问答响应'],
].map(([type, name]) => ({
  id: `factory-${type}`,
  name,
  content: `${name}内容`,
  type,
  revision: 1,
  isFactoryDefault: true,
}))

describe('insight v2 settings ownership', () => {
  beforeEach(() => {
    vi.resetModules()
    getMock.mockReset()
    putMock.mockReset()
    getMock.mockImplementation((url: string) => {
      if (url === '/api/v2/settings') return Promise.resolve(settingsDocument)
      if (url === '/api/v2/prompts') return Promise.resolve({ items: insightFactoryPrompts })
      throw new Error(`Unexpected GET ${url}`)
    })
    putMock.mockResolvedValue({
      settings: [],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
      prompts: [],
    })
  })

  it('loads Insight configuration from unified v2 settings and prompts', async () => {
    const { getGlobalConfig } = await import('@/api/insight')

    const config = await getGlobalConfig()

    expect(config.config.vlm).toMatchObject({
      provider: 'gemini',
      model: 'old-model',
      apiKey: '',
      onlineModelId: visionId,
    })
    expect(config.providerDrafts.vlm[visionId]).toMatchObject({
      model: 'old-model',
      imageMaxSize: 0,
    })
    expect(getMock).toHaveBeenCalledWith('/api/v2/settings', {
      params: {
        domains: [
          'insight',
          'insight_vlm',
          'insight_chat',
          'insight_embedding',
          'insight_reranker',
          'insight_image_gen',
          'insight_image_edit',
        ].join(','),
      },
    })
    expect(getMock).toHaveBeenCalledWith('/api/v2/prompts', { params: {} })
  })

  it('uses shared current provider defaults before a provider draft is first saved', async () => {
    getMock.mockImplementation((url: string) => {
      if (url === '/api/v2/settings') {
        return Promise.resolve({ ...settingsDocument, providerSettings: [] })
      }
      if (url === '/api/v2/prompts') return Promise.resolve({ items: insightFactoryPrompts })
      throw new Error(`Unexpected GET ${url}`)
    })
    const { getGlobalConfig } = await import('@/api/insight')

    const snapshot = await getGlobalConfig()

    expect(snapshot.config.vlm.model).toBe('gemini-4-hydrogen')
    expect(snapshot.config.llm.model).toBe('gemini-4-hydrogen')
    expect(snapshot.config.embedding.model).toBe('text-embedding-3-small')
    expect(snapshot.config.reranker.model).toBe('jina-reranker-v2-base-multilingual')
    expect(snapshot.config.imageGen.model).toBe('gpt-image-2')
    expect(snapshot.providerDrafts.vlm).toEqual({})
  })

  it('reads the prompt catalog from the backend for each independent view', async () => {
    getMock.mockImplementation((url: string) => {
      if (url === '/api/v2/settings') return Promise.resolve(settingsDocument)
      if (url === '/api/v2/prompts') {
        return Promise.resolve({
          items: [
            {
              id: 'factory-batch',
              name: '默认批次分析',
              content: '默认内容',
              type: 'batch_analysis',
              revision: 1,
              isFactoryDefault: true,
            },
            {
              id: 'saved-batch',
              name: '自定义批次分析',
              content: '自定义内容',
              type: 'batch_analysis',
              revision: 1,
              isFactoryDefault: false,
            },
            ...(['segment_summary', 'qa_response'] as const).map(type => ({
              id: `factory-${type}`,
              name: `默认 ${type}`,
              content: `${type} 默认内容`,
              type,
              revision: 1,
              isFactoryDefault: true,
            })),
          ],
        })
      }
      throw new Error(`Unexpected GET ${url}`)
    })
    const { getDefaultPrompts, getGlobalConfig, getPromptsLibrary } = await import('@/api/insight')

    await getGlobalConfig()
    const defaults = await getDefaultPrompts()
    const library = await getPromptsLibrary()

    expect(defaults.batch_analysis).toBe('默认内容')
    expect(library).toEqual([
      expect.objectContaining({ id: 'saved-batch', name: '自定义批次分析' }),
    ])
    expect(getMock.mock.calls.filter(([url]) => url === '/api/v2/prompts')).toHaveLength(3)
  })

  it('rejects an incomplete factory prompt catalog', async () => {
    getMock.mockImplementation((url: string) => {
      if (url === '/api/v2/prompts') {
        return Promise.resolve({
          items: [
            {
              id: 'factory-batch',
              name: '默认批次分析',
              content: '默认内容',
              type: 'batch_analysis',
              revision: 1,
              isFactoryDefault: true,
            },
          ],
        })
      }
      throw new Error(`Unexpected GET ${url}`)
    })
    const { getDefaultPrompts } = await import('@/api/insight')

    await expect(getDefaultPrompts()).rejects.toThrow('后端默认提示词不存在：segment_summary')
  })

  it('rejects an incomplete backend Insight fact instead of applying browser defaults', async () => {
    getMock.mockImplementation((url: string) => {
      if (url === '/api/v2/settings') {
        return Promise.resolve({
          ...settingsDocument,
          settings: [
            {
              domain: 'insight',
              payload: {},
              revision: 3,
            },
          ],
        })
      }
      if (url === '/api/v2/prompts') return Promise.resolve({ items: [] })
      throw new Error(`Unexpected GET ${url}`)
    })
    const { getGlobalConfig } = await import('@/api/insight')

    await expect(getGlobalConfig()).rejects.toThrow('Insight 设置字段不完整')
  })

  it('rejects malformed current Insight fields instead of coercing them', async () => {
    getMock.mockImplementation((url: string) => {
      if (url === '/api/v2/settings') {
        return Promise.resolve({
          ...settingsDocument,
          settings: [
            {
              ...settingsDocument.settings[0],
              payload: {
                ...settingsDocument.settings[0]!.payload,
                analysis: {
                  batch: {
                    ...settingsDocument.settings[0]!.payload.analysis.batch,
                    contextBatchCount: '5',
                  },
                },
              },
            },
          ],
        })
      }
      if (url === '/api/v2/prompts') return Promise.resolve({ items: [] })
      throw new Error(`Unexpected GET ${url}`)
    })
    const { getGlobalConfig } = await import('@/api/insight')

    await expect(getGlobalConfig()).rejects.toThrow('Insight 批量设置字段类型无效')
  })

  it('saves options under the active card ID and leaves its credentials in the catalog', async () => {
    const { getGlobalConfig, saveGlobalConfig } = await import('@/api/insight')
    const baseline = await getGlobalConfig()
    const draft = structuredClone(baseline)
    draft.config.vlm.imageMaxSize = 1024
    await saveGlobalConfig(draft, baseline)
    const request = putMock.mock.calls.at(-1)?.[1]
    expect(request.settings).toEqual([])
    expect(request.credentialEdits).toEqual([])
    expect(request.providerSettings).toEqual([expect.objectContaining({
      domain: 'insight_vlm', provider: visionId, baseRevision: 4,
      payload: expect.objectContaining({ imageMaxSize: 1024 }),
    })])
    expect(request.providerSettings[0].payload).not.toHaveProperty('modelName')
    expect(request.providerSettings[0].payload).not.toHaveProperty('customBaseUrl')
  })

  it('saves separate bindings for text-to-image and image-to-image with the same model name', async () => {
    const { getGlobalConfig, saveGlobalConfig } = await import('@/api/insight')
    const baseline = await getGlobalConfig()
    const draft = structuredClone(baseline)
    Object.assign(draft.config.imageGen, { provider: 'openai', model: 'same-image', onlineModelId: 'generations-card' })
    Object.assign(draft.config.imageEdit, { provider: 'openai', model: 'same-image', onlineModelId: 'edits-card' })
    await saveGlobalConfig(draft, baseline)
    const request = putMock.mock.calls.at(-1)?.[1]
    expect(request.settings[0]).toMatchObject({
      domain: 'insight', baseRevision: 3,
      payload: { imageGen: { provider: 'generations-card' }, imageEdit: { provider: 'edits-card' } },
    })
    expect(request.providerSettings.map((row: { domain: string; provider: string }) => [row.domain, row.provider])).toEqual([
      ['insight_image_gen', 'generations-card'], ['insight_image_edit', 'edits-card'],
    ])
    expect(request.credentialEdits).toEqual([])
  })

  it('commits changed factory prompts in the same settings transaction', async () => {
    const factoryPrompt = {
      id: 'factory-batch',
      name: '默认批次分析',
      content: '旧提示词',
      type: 'batch_analysis',
      revision: 7,
      isFactoryDefault: true,
    }
    getMock.mockImplementation((url: string) => {
      if (url === '/api/v2/settings') return Promise.resolve(settingsDocument)
      if (url === '/api/v2/prompts') {
        return Promise.resolve({
          items: [
            factoryPrompt,
            ...insightFactoryPrompts.filter(prompt => prompt.type !== 'batch_analysis'),
          ],
        })
      }
      throw new Error(`Unexpected GET ${url}`)
    })
    putMock.mockResolvedValue({
      settings: [],
      bookSettings: [],
      providerSettings: [],
      credentials: [],
      prompts: [{ ...factoryPrompt, content: '新提示词', revision: 8 }],
    })
    const { getGlobalConfig, saveGlobalConfig } = await import('@/api/insight')
    const current = await getGlobalConfig()

    await saveGlobalConfig({
      ...current,
      config: {
        ...current.config,
        prompts: { ...current.config.prompts, batch_analysis: '新提示词' },
      },
    }, current)

    expect(putMock).toHaveBeenCalledTimes(1)
    expect(putMock).toHaveBeenCalledWith(
      '/api/v2/settings/transactions',
      expect.objectContaining({
        promptEdits: [
          {
            id: 'factory-batch',
            name: '默认批次分析',
            content: '新提示词',
            baseRevision: 7,
          },
        ],
      }),
      { headers: { 'Idempotency-Key': expect.any(String) } }
    )
  })
  it('does not write any rows when the loaded form is unchanged', async () => {
    const { getGlobalConfig, saveGlobalConfig } = await import('@/api/insight')
    const baseline = await getGlobalConfig()
    await saveGlobalConfig(structuredClone(baseline), baseline)
    expect(putMock).not.toHaveBeenCalled()
  })

  it('does not overwrite a newer untouched provider from another page', async () => {
    const { getGlobalConfig, saveGlobalConfig } = await import('@/api/insight')
    const baseline = await getGlobalConfig()
    const draft = structuredClone(baseline)
    draft.config.vlm.imageMaxSize = 1024
    const newer = {
      ...structuredClone(settingsDocument),
      providerSettings: [
        ...structuredClone(settingsDocument.providerSettings),
        {
          domain: 'insight_embedding', provider: 'openai', revision: 7,
          credentialVersionId: null,
          payload: {
            modelName: 'peer-embedding', customBaseUrl: '', onlineModelId: 'peer-embedding-card',
            rpmLimit: 0, transportRetries: 3, businessRetries: 3, timeoutSeconds: 0,
          },
        },
      ],
    }
    getMock.mockImplementation((url: string) => Promise.resolve(
      url === '/api/v2/settings' ? newer : { items: insightFactoryPrompts },
    ))
    await saveGlobalConfig(draft, baseline)
    const body = putMock.mock.calls.at(-1)?.[1]
    expect(body.providerSettings).toHaveLength(1)
    expect(body.providerSettings[0]).toMatchObject({ domain: 'insight_vlm', payload: { imageMaxSize: 1024 } })
    expect(body.settings).toEqual([])
  })

  it('rejects a changed provider if another page changed the same provider', async () => {
    const { getGlobalConfig, saveGlobalConfig } = await import('@/api/insight')
    const baseline = await getGlobalConfig()
    const draft = structuredClone(baseline)
    draft.config.vlm.imageMaxSize = 1024
    const newer = structuredClone(settingsDocument)
    newer.providerSettings[0]!.payload.imageMaxSize = 512
    getMock.mockImplementation((url: string) => Promise.resolve(
      url === '/api/v2/settings' ? newer : { items: insightFactoryPrompts },
    ))
    await expect(saveGlobalConfig(draft, baseline)).rejects.toThrow('其他页面更新')
    expect(putMock).not.toHaveBeenCalled()
  })

  it('leaves a newer untouched prompt alone while saving a model change', async () => {
    const { getGlobalConfig, saveGlobalConfig } = await import('@/api/insight')
    const baseline = await getGlobalConfig()
    const draft = structuredClone(baseline)
    draft.config.vlm.imageMaxSize = 1024
    const newer = insightFactoryPrompts.map(prompt => ({ ...prompt, content: 'peer prompt' }))
    getMock.mockImplementation((url: string) => Promise.resolve(
      url === '/api/v2/settings' ? settingsDocument : { items: newer },
    ))
    await saveGlobalConfig(draft, baseline)
    expect(putMock.mock.calls.at(-1)?.[1].promptEdits).toEqual([])
  })
})
