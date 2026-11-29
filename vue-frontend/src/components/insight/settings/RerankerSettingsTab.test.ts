import { createPinia, setActivePinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'

import RerankerSettingsTab from './RerankerSettingsTab.vue'
import { useInsightStore } from '@/stores/insightStore'

function latestConfig<T>(wrapper: ReturnType<typeof mount>): T {
  const latestEvent = wrapper.emitted('update:config')?.at(-1)
  if (!latestEvent) throw new Error('Missing update:config event')
  return latestEvent[0] as T
}

describe('RerankerSettingsTab', () => {
  it('syncs runtime retry settings from the store', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    const store = useInsightStore()
    store.updateRerankerConfig({
      provider: 'jina',
      apiKey: 'rerank-key',
      model: 'jina-reranker-v2-base-multilingual',
      baseUrl: 'https://rerank.example.com/v1',
      transportRetries: 7,
      businessRetries: 8,
      timeoutSeconds: 9,
    })

    const wrapper = mount(RerankerSettingsTab, {
      global: {
        plugins: [pinia],
      },
    })

    await flushPromises()

    expect(latestConfig(wrapper)).toEqual({
      provider: 'jina',
      apiKey: 'rerank-key',
      model: 'jina-reranker-v2-base-multilingual',
      baseUrl: 'https://rerank.example.com/v1',
      transportRetries: 7,
      businessRetries: 8,
      timeoutSeconds: 9,
    })
  })

})
