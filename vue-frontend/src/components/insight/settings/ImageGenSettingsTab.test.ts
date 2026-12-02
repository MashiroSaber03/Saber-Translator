import { createPinia, setActivePinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'

import ImageGenSettingsTab from './ImageGenSettingsTab.vue'
import { useInsightStore } from '@/stores/insightStore'
import UiField from '@/components/ui/UiField.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'

function latestConfig<T>(wrapper: ReturnType<typeof mount>): T {
  const latestEvent = wrapper.emitted('update:config')?.at(-1)
  if (!latestEvent) throw new Error('Missing update:config event')
  return latestEvent[0] as T
}

describe('ImageGenSettingsTab', () => {
  it('keeps cleared model and URL values when another field is updated', () => {
    setActivePinia(createPinia())
    const store = useInsightStore()
    store.updateImageGenConfig({ model: '', baseUrl: '' })
    store.updateImageGenConfig({ transportRetries: 4 })
    expect(store.config.imageGen.model).toBe('')
    expect(store.config.imageGen.baseUrl).toBe('')
  })
  it('syncs provider changes from the store', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    const store = useInsightStore()
    store.updateImageGenConfig({
      provider: 'gpt2api',
      apiKey: 'image-key',
      model: 'gpt-image-2',
      baseUrl: 'https://gateway.example.com/v1',
      transportRetries: 5,
      businessRetries: 6,
      timeoutSeconds: 7,
    })

    const wrapper = mount(ImageGenSettingsTab, {
      global: {
        plugins: [pinia],
      },
    })

    await flushPromises()

    expect(latestConfig(wrapper)).toEqual({
      provider: 'gpt2api',
      apiKey: 'image-key',
      model: 'gpt-image-2',
      baseUrl: 'https://gateway.example.com/v1',
      transportRetries: 5,
      businessRetries: 6,
      timeoutSeconds: 7,
    })
  })

  it('uses the settings field primitive for form layout', () => {
    const pinia = createPinia()
    setActivePinia(pinia)

    const wrapper = mount(ImageGenSettingsTab, {
      global: {
        plugins: [pinia],
      },
    })

    expect(wrapper.findAllComponents(UiField).length).toBeGreaterThan(0)
    expect(wrapper.find('.insight-settings-field').exists()).toBe(false)
  })

  it('uses the shared number-field primitive for runtime retry settings', () => {
    const pinia = createPinia()
    setActivePinia(pinia)

    const wrapper = mount(ImageGenSettingsTab, {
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
    }))).toEqual([
      { inputId: 'insight_image_gen-transport-retries', min: 0, step: 1 },
      { inputId: 'insight_image_gen-business-retries', min: 0, step: 1 },
      { inputId: 'insight_image_gen-timeout-seconds', min: 0, max: undefined, step: 0.1 },
    ])
  })

})

