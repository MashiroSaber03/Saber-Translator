import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it } from 'vitest'

import { useInsightStore } from './insightStore'
import {
  normalizeInsightImageGenConfig,
  normalizeInsightRerankerConfig,
} from './insight/insightConfigDefaults'

describe('useInsightStore imageGen config', () => {
  beforeEach(() => {
    localStorage.clear()
    setActivePinia(createPinia())
  })

  it('preserves an explicitly selected image generation provider instead of forcing gpt2api', () => {
    const store = useInsightStore()

    store.updateImageGenConfig({
      provider: 'future-image-provider',
      apiKey: 'future-key',
      model: 'future-image-model',
      baseUrl: 'https://future.example.com/v1',
      transportRetries: 7,
      businessRetries: 8,
      timeoutSeconds: 9,
    })

    expect(store.config.imageGen).toEqual({
      provider: 'future-image-provider',
      apiKey: 'future-key',
      model: 'future-image-model',
      baseUrl: 'https://future.example.com/v1',
      transportRetries: 7,
      businessRetries: 8,
      timeoutSeconds: 9,
    })
  })

  it('restores retry settings by card ID even when both cards use the same supplier', () => {
    const store = useInsightStore()
    const first = {
      id: 'first', operation: 'textToImage' as const, modelName: 'same-image-model', extraBody: {},
      connection: { id: 'connection-first', provider: 'openai', baseUrl: '' },
    }
    const second = { ...first, id: 'second', connection: { ...first.connection, id: 'connection-second' } }
    store.updateImageGenConfig({ ...store.onlineModelDraft('imageGen', first, store.config.imageGen), timeoutSeconds: 6 })
    store.updateImageGenConfig({ ...store.onlineModelDraft('imageGen', second, store.config.imageGen), timeoutSeconds: 9 })
    const restored = store.onlineModelDraft('imageGen', first, store.config.imageGen)
    expect(restored).toMatchObject({ onlineModelId: first.id, timeoutSeconds: 6, apiKey: '', baseUrl: '' })
  })

  it('preserves explicit zero business retries in settings snapshots', () => {
    const store = useInsightStore()
    const snapshot = store.getConfigForApi()
    snapshot.config.imageGen = {
      provider: 'gpt2api',
      apiKey: 'image-key',
      model: 'gpt-image-2',
      baseUrl: 'https://image.example.com/v1',
      transportRetries: 10,
      businessRetries: 0,
      timeoutSeconds: 0,
    }

    store.setConfigFromApi(snapshot)

    expect(store.config.imageGen.businessRetries).toBe(0)
  })

  it('normalizes provider defaults through the insight config defaults helper', () => {
    expect(normalizeInsightRerankerConfig()).toMatchObject({
      provider: 'jina',
      model: 'jina-reranker-v2-base-multilingual',
      transportRetries: 3,
      businessRetries: 3,
      timeoutSeconds: 0,
    })

    expect(normalizeInsightImageGenConfig({ provider: 'newapi' })).toMatchObject({
      provider: 'newapi',
      model: '',
      baseUrl: '',
      transportRetries: 3,
      businessRetries: 3,
      timeoutSeconds: 0,
    })
  })

  it('round-trips current provider drafts without a second transport shape', () => {
    const store = useInsightStore()
    const snapshot = store.getConfigForApi()
    snapshot.providerDrafts = {
      vlm: {
        gemini: {
          apiKey: 'vlm-key',
          model: 'gemini-2.0-flash',
          baseUrl: '',
          openaiOptions: {
            request: { forceJsonOutput: true, temperature: 0.2 },
            execution: {
              useStream: false,
              rpmLimit: 11,
              transportRetries: 2,
              businessRetries: 3,
            },
          },
          imageMaxSize: 1024,
        },
      },
      llm: {},
      embedding: {},
      reranker: {
        jina: {
          apiKey: 'reranker-key',
          model: 'jina-reranker-v2-base-multilingual',
          baseUrl: '',
          transportRetries: 10,
          businessRetries: 10,
          timeoutSeconds: 0,
        },
      },
      imageEdit: {},
      imageGen: {
        gpt2api: {
          apiKey: 'image-key',
          model: 'gpt-image-2',
          baseUrl: '',
          transportRetries: 10,
          businessRetries: 0,
          timeoutSeconds: 0,
        },
      },
    }
    store.setConfigFromApi(snapshot)
    const restored = store.getConfigForApi().providerDrafts

    expect(restored.vlm.gemini?.openaiOptions.request.forceJsonOutput).toBe(true)
    expect(restored.vlm.gemini?.openaiOptions.execution.rpmLimit).toBe(11)
    expect(restored.vlm.gemini?.imageMaxSize).toBe(1024)
    expect(restored.reranker.jina?.transportRetries).toBe(10)
    expect(restored.imageGen.gpt2api?.businessRetries).toBe(0)
  })

  it('uses the current card address instead of stale draft metadata', () => {
    const store = useInsightStore()
    const card = {
      id: 'card', operation: 'imageToImage' as const, modelName: 'same-image-model', extraBody: {},
      connection: { id: 'connection', provider: 'openai', baseUrl: '' },
    }
    store.updateImageGenConfig({ onlineModelId: card.id, baseUrl: 'https://stale.example/v1' }, 'imageEdit')
    expect(store.onlineModelDraft('imageEdit', card, store.config.imageEdit).baseUrl).toBe('')
    expect(store.config.imageGen.onlineModelId).toBeUndefined()
  })

  it('does not retain references owned by an applied settings snapshot', () => {
    const store = useInsightStore()
    const snapshot = store.getConfigForApi()

    store.setConfigFromApi(snapshot)
    snapshot.config.imageGen.model = 'mutated-after-apply'

    expect(store.config.imageGen.model).not.toBe('mutated-after-apply')
  })
})
