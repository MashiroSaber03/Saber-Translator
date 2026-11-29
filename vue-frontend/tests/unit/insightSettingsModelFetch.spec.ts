import { describe, expect, it, vi, beforeEach } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import type { Component } from 'vue'

import VlmSettingsTab from '@/components/insight/settings/VlmSettingsTab.vue'
import LlmSettingsTab from '@/components/insight/settings/LlmSettingsTab.vue'
import EmbeddingSettingsTab from '@/components/insight/settings/EmbeddingSettingsTab.vue'
import RerankerSettingsTab from '@/components/insight/settings/RerankerSettingsTab.vue'
import ImageGenSettingsTab from '@/components/insight/settings/ImageGenSettingsTab.vue'
import InsightSettingsPanel from '@/components/insight/settings/InsightSettingsPanel.vue'
import OnlineModelSelect from '@/components/settings/OnlineModelSelect.vue'
import { useOnlineModelsStore } from '@/stores/onlineModelsStore'
import { requiredOnlineModelTags, type OnlineModelChoice, type OnlineModelRole } from '@/config/onlineModels'
import UiCheckbox from '@/components/ui/UiCheckbox.vue'
import UiField from '@/components/ui/UiField.vue'
import UiModelPicker from '@/components/ui/UiModelPicker.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'

const { fetchModelsMock } = vi.hoisted(() => ({
  fetchModelsMock: vi.fn(),
}))

vi.mock('@/api/insight', () => ({
  fetchModels: fetchModelsMock,
  testVlmConnection: vi.fn(),
  testLlmConnection: vi.fn(),
  testEmbeddingConnection: vi.fn(),
  testRerankerConnection: vi.fn(),
}))

function createDeferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((resolver) => {
    resolve = resolver
  })
  return { promise, resolve }
}

function latestConfig<T>(wrapper: ReturnType<typeof mount>): T {
  const latestEvent = wrapper.emitted('update:config')?.at(-1)
  if (!latestEvent) throw new Error('Missing update:config event')
  return latestEvent[0] as T
}

type SettingsFetchCase = {
  name: string
  component: Component
  domain: OnlineModelRole
  expectedProviderInputId: string
  expectedNumberFields: Array<{
    inputId: string
    min: number
    max?: number
    step?: number
  }>
}

const settingsFetchCases: SettingsFetchCase[] = [
  {
    name: 'VLM',
    component: VlmSettingsTab,
    domain: 'insight_vlm',
    expectedProviderInputId: 'insight-vlm-provider',
    expectedNumberFields: [
      { inputId: 'insight-vlm-rpm-limit', min: 0 },
      { inputId: 'insight-vlm-transport-retries', min: 0 },
      { inputId: 'insight-vlm-business-retries', min: 0 },
      { inputId: 'insight-vlm-temperature', min: 0, max: 2, step: 0.1 },
      { inputId: 'insight-vlm-image-max-size', min: 0, step: 128 },
    ],
  },
  {
    name: 'LLM',
    component: LlmSettingsTab,
    domain: 'insight_chat',
    expectedProviderInputId: 'insight-llm-provider',
    expectedNumberFields: [
      { inputId: 'insight-llm-rpm-limit', min: 0 },
      { inputId: 'insight-llm-transport-retries', min: 0 },
      { inputId: 'insight-llm-business-retries', min: 0 },
    ],
  },
  {
    name: 'Embedding',
    component: EmbeddingSettingsTab,
    domain: 'insight_embedding',
    expectedProviderInputId: 'insight-embedding-provider',
    expectedNumberFields: [
      { inputId: 'insight-embedding-rpm-limit', min: 0 },
      { inputId: 'insight-embedding-transport-retries', min: 0 },
      { inputId: 'insight-embedding-business-retries', min: 0 },
      { inputId: 'insight-embedding-timeout-seconds', min: 0, step: 0.1 },
    ],
  },
  {
    name: 'Reranker',
    component: RerankerSettingsTab,
    domain: 'insight_reranker',
    expectedProviderInputId: 'reranker-provider',
    expectedNumberFields: [
      { inputId: 'reranker-transport-retries', min: 0 },
      { inputId: 'reranker-business-retries', min: 0 },
      { inputId: 'reranker-timeout-seconds', min: 0, step: 0.1 },
    ],
  },
]

const settingsFormIdCases = [
  ...settingsFetchCases,
  {
    name: 'ImageGen',
    component: ImageGenSettingsTab,
    domain: 'insight_image_gen' as const,
    expectedProviderInputId: 'insight-imagegen-provider',
  },
]

describe('Insight settings model selection', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    useOnlineModelsStore().loaded = true
    fetchModelsMock.mockReset()
  })

  const connection = { id: 'catalog-connection', provider: 'custom', baseUrl: 'https://example.invalid/v1' }
  function choice(role: OnlineModelRole): OnlineModelChoice {
    return {
      id: 'catalog-model', connection, modelName: 'review-model',
      tags: requiredOnlineModelTags(role), extraBody: {},
    }
  }

  it.each(settingsFormIdCases)('applies a compatible $name card and keeps its runtime fields', async testCase => {
    const wrapper = mount(testCase.component)
    const picker = wrapper.getComponent(OnlineModelSelect)
    const model = choice(testCase.domain)
    expect(wrapper.getComponent(InsightSettingsPanel).exists()).toBe(true)
    expect(picker.props('role')).toBe(testCase.domain)
    expect(picker.props('inputId')).toBe(testCase.expectedProviderInputId)
    picker.vm.$emit('select', model)
    await flushPromises()
    expect(latestConfig(wrapper)).toMatchObject({
      apiKey: '', provider: 'custom', model: model.modelName, baseUrl: connection.baseUrl, onlineModelId: model.id,
    })
    expect(picker.props('modelId')).toBe(model.id)
    expect(wrapper.find('input[type=password]').exists()).toBe(false)
  })

  const localCases = settingsFetchCases.slice(0, 3)
  it.each(localCases)('discovers local $name models and keeps the saved local choice', async testCase => {
    fetchModelsMock.mockResolvedValue({ models: [{ id: 'local-candidate', name: 'Local candidate' }] })
    const wrapper = mount(testCase.component)
    const picker = wrapper.getComponent(OnlineModelSelect)
    picker.vm.$emit('local', 'ollama')
    await flushPromises()
    const local = wrapper.getComponent(UiModelPicker)
    local.vm.$emit('fetch')
    await flushPromises()
    expect(fetchModelsMock).toHaveBeenCalled()
    local.vm.$emit('update:modelValue', 'local-candidate')
    await flushPromises()
    expect(latestConfig(wrapper)).toMatchObject({ provider: 'ollama', model: 'local-candidate' })
  })

  it.each(localCases)('discards delayed local $name discovery when switching to a card', async testCase => {
    const pending = createDeferred<{ models: Array<{ id: string; name: string }> }>()
    fetchModelsMock.mockReturnValueOnce(pending.promise)
    const wrapper = mount(testCase.component)
    const picker = wrapper.getComponent(OnlineModelSelect)
    picker.vm.$emit('local', 'ollama')
    await flushPromises()
    wrapper.getComponent(UiModelPicker).vm.$emit('fetch')
    picker.vm.$emit('select', choice(testCase.domain))
    await flushPromises()
    pending.resolve({ models: [{ id: 'stale', name: 'Stale Model' }] })
    await flushPromises()
    expect(wrapper.findComponent(UiModelPicker).exists()).toBe(false)
    expect(latestConfig(wrapper)).toMatchObject({ provider: 'custom', model: 'review-model' })
  })

  it('uses the current checkbox primitive for LLM boolean options', () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useOnlineModelsStore().loaded = true

    const wrapper = mount(LlmSettingsTab, {
      global: {
        plugins: [pinia],
      },
    })

    expect(wrapper.findAllComponents(UiCheckbox)).toHaveLength(2)
  })

  it('uses the current checkbox primitive for VLM boolean options', () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useOnlineModelsStore().loaded = true

    const wrapper = mount(VlmSettingsTab, {
      global: {
        plugins: [pinia],
      },
    })

    expect(wrapper.findAllComponents(UiCheckbox)).toHaveLength(2)
  })

  it.each(settingsFetchCases)('uses the shared number-field primitive for $name numeric settings', (testCase) => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useOnlineModelsStore().loaded = true

    const wrapper = mount(testCase.component, {
      global: {
        plugins: [pinia],
      },
    })

    const numberFields = wrapper.findAllComponents(UiNumberField)
    expect(numberFields.map(field => ({
      inputId: field.props('inputId'),
      min: field.props('min'),
      max: field.props('max'),
      step: field.props('step'),
    }))).toEqual(testCase.expectedNumberFields.map(field => ({
      inputId: field.inputId,
      min: field.min,
      max: field.max,
      step: field.step ?? 1,
    })))
  })

})
