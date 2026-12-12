import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { defineComponent, h } from 'vue'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import OnlineModelSelect from '@/components/settings/OnlineModelSelect.vue'
import { useOnlineModelsStore } from '@/stores/onlineModelsStore'
import UiField from '@/components/ui/UiField.vue'
import UiModelPicker from '@/components/ui/UiModelPicker.vue'
import UiSelect from '@/components/ui/UiSelect.vue'

const {
  fetchModelsMock,
  testAiTranslateConnectionMock,
  testSakuraConnectionMock,
} = vi.hoisted(() => ({
  fetchModelsMock: vi.fn(),
  testAiTranslateConnectionMock: vi.fn(),
  testSakuraConnectionMock: vi.fn(),
}))

vi.mock('@/api/v2/diagnostics', () => ({
  fetchModels: fetchModelsMock,
  testAiTranslateConnection: testAiTranslateConnectionMock,
  testSakuraConnection: testSakuraConnectionMock,
  testBaiduTranslateConnection: vi.fn(),
  testYoudaoTranslateConnection: vi.fn(),
}))

vi.mock('@/utils/toast', () => ({
  useToast: () => ({
    success: vi.fn(),
    error: vi.fn(),
    warning: vi.fn(),
    info: vi.fn(),
  }),
}))

vi.mock('@/components/ui/UiCombobox.vue', () => ({
  default: defineComponent({
    props: ['modelValue', 'options'],
    emits: ['change'],
    setup(props, { emit }) {
      return () => h(
        'select',
        {
          class: 'ui-combobox-stub',
          value: props.modelValue,
          onChange: (event: Event) => emit('change', (event.target as HTMLSelectElement).value),
        },
        (props.options || []).map((option: { label: string; value: string }) =>
          h('option', { value: option.value }, option.label)
        )
      )
    },
  }),
}))

vi.mock('@/components/settings/SavedPromptsPicker.vue', () => ({
  default: defineComponent({
    setup() {
      return () => h('div', 'SavedPromptsPicker stub')
    },
  }),
}))

import TranslationSettings from '@/components/settings/TranslationSettings.vue'
import { useSettingsStore } from '@/stores/settings'


const onlineChoice = {
  id: 'catalog-model', modelName: 'configured-model',
  connection: { id: 'connection', provider: 'deepseek', baseUrl: '' },
  operation: 'text' as const, extraBody: {},
}

const componentSourcePath = resolve(process.cwd(), 'src/components/settings/TranslationSettings.vue')

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((promiseResolve, promiseReject) => {
    resolve = promiseResolve
    reject = promiseReject
  })
  return { promise, resolve, reject }
}

describe('TranslationSettings', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    useOnlineModelsStore().loaded = true
    localStorage.clear()

    fetchModelsMock.mockReset()
    testAiTranslateConnectionMock.mockReset()
    testSakuraConnectionMock.mockReset()

    fetchModelsMock.mockResolvedValue({
      models: [{ id: 'llama3.2', name: 'llama3.2' }],
    })
    testAiTranslateConnectionMock.mockResolvedValue({
      success: true,
      message: '连接成功',
    })
  })

  it('uses the shared model-fetch endpoint for ollama local model discovery', async () => {
    const store = useSettingsStore()
    store.settings.translation.provider = 'ollama'
    store.settings.translation.modelName = 'llama3.2'

    const wrapper = mount(TranslationSettings)
    const modelPickers = wrapper.findAllComponents(UiModelPicker)

    expect(modelPickers.length).toBeGreaterThan(0)
    modelPickers[modelPickers.length - 1]!.vm.$emit('fetch')
    await flushPromises()

    expect(fetchModelsMock).toHaveBeenCalledWith('ollama', '', '')
    const optionTexts = wrapper.findAll('.ui-combobox-stub option').map(option => option.text())
    expect(optionTexts).toContain('llama3.2')
    expect(optionTexts).not.toContain('[object Object]')
  })

  it('uses the shared AI translate connection test for ollama local providers', async () => {
    const store = useSettingsStore()
    store.settings.translation.provider = 'ollama'
    store.settings.translation.modelName = 'llama3.2'

    const wrapper = mount(TranslationSettings)
    const testButton = wrapper.findAll('button').find(button => button.text().includes('测试连接'))
    expect(testButton).toBeTruthy()

    await testButton!.trigger('click')
    await flushPromises()

    expect(testAiTranslateConnectionMock).toHaveBeenCalledWith({
      provider: 'ollama',
      apiKey: '',
      modelName: 'llama3.2',
      baseUrl: '',
    })
  })

  it('switches translation mode without routine console output', async () => {
    const store = useSettingsStore()
    store.settings.translation.translationMode = 'batch'

    const wrapper = mount(TranslationSettings)
    const modeSelect = wrapper.findAllComponents(UiSelect)
      .find(select =>
        (select.props('options') || [])
          .some((option: { value: string | number }) => option.value === 'single')
      )
    expect(modeSelect).toBeTruthy()

    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => undefined)
    try {
      modeSelect!.vm.$emit('update:modelValue', 'single')
      modeSelect!.vm.$emit('change', 'single')
      await flushPromises()
      expect(logSpy).not.toHaveBeenCalled()
    } finally {
      logSpy.mockRestore()
    }

    expect(store.settings.translation.translationMode).toBe('single')
  })

  it('isolates options across two cards from the same provider, including quick switches', () => {
    const store = useSettingsStore()
    const other = { ...onlineChoice, id: 'other', modelName: 'other', extraBody: { seed: 22 } }
    for (const [select, section] of [
      [store.setTranslationProvider, store.settings.translation],
      [store.setHqProvider, store.settings.hqTranslation],
      [store.setAiVisionOcrProvider, store.settings.aiVisionOcr],
      [store.setPluginAgentProvider, store.settings.pluginAgent],
    ] as const) {
      const defaults = JSON.parse(JSON.stringify(section.openaiOptions))
      select(onlineChoice)
      section.openaiOptions.request.extraBody = { seed: 11 }
      section.openaiOptions.execution.rpmLimit = 45
      section.openaiOptions.execution.useStream = !defaults.execution.useStream
      select(other)
      expect(section.onlineModelId).toBe(other.id)
      expect(section.openaiOptions).toEqual(defaults)
      section.openaiOptions.execution.rpmLimit = 31
      select(onlineChoice)
      expect(section.openaiOptions.request.extraBody).toEqual({ seed: 11 })
      expect(section.openaiOptions.execution.rpmLimit).toBe(45)
      select(other)
      expect(section.openaiOptions.execution.rpmLimit).toBe(31)
      expect(section.openaiOptions.request.extraBody).toBeUndefined()
    }
  })

  it('restores prompt mode, translation mode, and prompt when switching cards', async () => {
    const store = useSettingsStore()
    const cachedOptions = JSON.parse(
      JSON.stringify(store.settings.translation.openaiOptions),
    ) as typeof store.settings.translation.openaiOptions
    cachedOptions.request.forceJsonOutput = true
    store.settings.translation.singleJsonPrompt = 'cached single JSON prompt'
    store.providerConfigs.translation[onlineChoice.id] = {
      onlineModelId: onlineChoice.id,
      apiKey: '',
      modelName: 'deepseek-chat',
      customBaseUrl: '',
      openaiOptions: cachedOptions,
      translationMode: 'single',
    }

    const wrapper = mount(TranslationSettings)
    wrapper.getComponent(OnlineModelSelect).vm.$emit('select', onlineChoice)
    await flushPromises()

    expect(store.settings.translation.provider).toBe('deepseek')
    expect(store.settings.translation.translationMode).toBe('single')
    expect(store.settings.translation.openaiOptions.request.forceJsonOutput).toBe(true)
    expect(wrapper.get<HTMLTextAreaElement>('#settingsPromptContent').element.value)
      .toBe('cached single JSON prompt')
    const selectedValues = wrapper.findAllComponents(UiSelect)
      .map(select => select.props('modelValue'))
    expect(selectedValues).toContain('single')
    expect(selectedValues).toContain('json')
  })

  it('keeps controls and the active prompt bound to a replaced store draft', async () => {
    const store = useSettingsStore()
    const wrapper = mount(TranslationSettings)
    const replacement = JSON.parse(JSON.stringify(store.settings)) as typeof store.settings
    replacement.translation.provider = 'ollama'
    replacement.translation.modelName = 'replacement-local-model'
    replacement.translation.translationMode = 'single'
    replacement.translation.openaiOptions.request.forceJsonOutput = true
    replacement.translation.singleJsonPrompt = 'replacement single JSON prompt'
    store.settings = replacement
    await wrapper.vm.$nextTick()

    const modelPickers = wrapper.findAllComponents(UiModelPicker)
    expect(modelPickers.some(picker => picker.props('modelValue') === 'replacement-local-model'))
      .toBe(true)
    expect(wrapper.get<HTMLTextAreaElement>('#settingsPromptContent').element.value)
      .toBe('replacement single JSON prompt')
    const selectedValues = wrapper.findAllComponents(UiSelect).map(select => select.props('modelValue'))
    expect(wrapper.getComponent(OnlineModelSelect).props('localProvider')).toBe('ollama')
    expect(selectedValues).toContain('single')
    expect(selectedValues).toContain('json')
  })

  it('uses model cards for services and fixed selects for prompt modes', () => {
    const wrapper = mount(TranslationSettings)

    const selects = wrapper.findAllComponents(UiSelect)
    const optionValues = selects.map(select =>
      (select.props('options') || []).map((option: { value: string | number }) => option.value)
    )

    expect(wrapper.getComponent(OnlineModelSelect).props('role')).toBe('translation')
    expect(optionValues).toContainEqual(expect.arrayContaining(['batch', 'single']))
    expect(optionValues).toContainEqual(expect.arrayContaining(['normal', 'json']))
  })

  it('routes labels and hints through typed UiField props', () => {
    const source = readFileSync(componentSourcePath, 'utf8')
    const wrapper = mount(TranslationSettings)
    const fields = wrapper.findAllComponents(UiField)
    const fieldByLabel = (label: string) => fields.find(field => field.props('label') === label)
    const fieldByControlId = (controlId: string) =>
      fields.find(field => field.props('controlId') === controlId)

    expect(source).not.toMatch(/<label\b/)
    expect(source).not.toContain('class="ui-form-hint"')

    expect(fieldByLabel('翻译模型')?.props('controlId')).toBe('settingsModelProvider')
    expect(fieldByControlId('settingsLocalModelName')?.props('label')).toBe('模型名称')
    expect(fieldByLabel('RPM限制')?.props('hint')).toBe('每分钟请求数，0表示无限制')
    expect(fieldByLabel('重试次数')?.props('hint')).toBe('业务重试：空结果/结构解析失败')
    expect(fieldByLabel('传输重试')?.props('hint')).toBe('网络超时/429/5xx')
    expect(fieldByLabel('翻译模式')?.props('hint')).toContain('整页批量翻译')
    expect(fieldByLabel('翻译提示词')?.props('controlId')).toBe('settingsPromptContent')
    expect(fieldByLabel('文本框提示词')?.props('controlId')).toBe('settingsTextboxPromptContent')
  })

  it('ignores stale model-list responses after provider changes', async () => {
    const store = useSettingsStore()
    store.settings.translation.provider = 'ollama'
    const pendingModels = deferred<{ models: Array<{ id: string; name: string }> }>()
    fetchModelsMock.mockReturnValueOnce(pendingModels.promise)

    const wrapper = mount(TranslationSettings)
    wrapper.getComponent(UiModelPicker).vm.$emit('fetch')

    wrapper.getComponent(OnlineModelSelect).vm.$emit('select', onlineChoice)
    wrapper.getComponent(OnlineModelSelect).vm.$emit('local', 'ollama')
    await flushPromises()

    pendingModels.resolve({
      models: [{ id: 'stale-model', name: 'stale-model' }],
    })
    await flushPromises()

    const optionTexts = wrapper.findAll('.ui-combobox-stub option').map(option => option.text())
    expect(optionTexts).not.toContain('stale-model')
  })
})
