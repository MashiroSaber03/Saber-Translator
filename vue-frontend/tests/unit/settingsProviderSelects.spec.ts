import { flushPromises, mount } from '@vue/test-utils'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { createPinia, setActivePinia, type Pinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import DetectionSettings from '@/components/settings/DetectionSettings.vue'
import FontMatchingSettings from '@/components/settings/FontMatchingSettings.vue'
import HqTranslationSettings from '@/components/settings/HqTranslationSettings.vue'
import OcrSettings from '@/components/settings/OcrSettings.vue'
import ProofreadingSettings from '@/components/settings/ProofreadingSettings.vue'
import UiCombobox from '@/components/ui/UiCombobox.vue'
import OnlineModelEditor from '@/components/settings/OnlineModelEditor.vue'
import OnlineModelSelect from '@/components/settings/OnlineModelSelect.vue'
import ModelPicker from '@/components/settings/ModelPicker.vue'
import { useOnlineModelsStore } from '@/stores/onlineModelsStore'
import UiField from '@/components/ui/UiField.vue'
import UiModelPicker from '@/components/ui/UiModelPicker.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import { ONLINE_MODEL_LABELS, matchesOnlineModel } from '@/config/onlineModels'
import { useSettingsStore } from '@/stores/settings'
import { useRuntimeStore } from '@/stores/runtimeStore'


const onlineChoice = {
  id: 'catalog-model', modelName: 'configured-model',
  connection: { id: 'connection', provider: 'gemini', baseUrl: '' },
  operation: 'vision' as const, extraBody: {},
}

const { fetchModelsMock } = vi.hoisted(() => ({
  fetchModelsMock: vi.fn(),
}))

vi.mock('@/api/v2/diagnostics', () => ({
  fetchModels: fetchModelsMock,
  testAiTranslateConnection: vi.fn(),
  testAiVisionOcrConnection: vi.fn(),
  testBaiduOcrConnection: vi.fn(),
}))

vi.mock('@/utils/toast', () => ({
  useToast: () => ({
    success: vi.fn(),
    error: vi.fn(),
    warning: vi.fn(),
    info: vi.fn(),
  }),
}))

const globalMountOptions = (pinia: Pinia) => ({
  global: {
    plugins: [pinia],
    stubs: {
      OpenAIExtraBodyEditor: true,
      ParallelSettings: true,
      SavedPromptsPicker: true,
    },
  },
})

function mountedSelectOptionValues(wrapper: ReturnType<typeof mount>) {
  return wrapper.findAllComponents(UiSelect).map(select =>
    (select.props('options') || []).map((option: { value: string | number }) => option.value)
  )
}

function createDeferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((resolver) => {
    resolve = resolver
  })
  return { promise, resolve }
}

function mountedComboboxOptionValues(wrapper: ReturnType<typeof mount>) {
  return wrapper.findAllComponents(UiCombobox).flatMap(combobox =>
    (combobox.props('options') || []).map((option: { value: string | number }) => String(option.value))
  )
}

describe('settings provider select contracts', () => {
  let pinia: Pinia

  beforeEach(() => {
    pinia = createPinia()
    setActivePinia(pinia)
    useOnlineModelsStore().loaded = true
    useRuntimeStore().assumeLocalForTests()
    localStorage.clear()
    fetchModelsMock.mockReset()
  })

  it('keeps downloadable OCR choices visible without rewriting the saved engine', async () => {
    const runtime = useRuntimeStore()
    const store = useSettingsStore()
    store.setOcrEngine('paddleocr_vl')
    const original = JSON.stringify(store.settings)
    runtime.capabilities!.installedModels = []
    const wrapper = mount(OcrSettings, globalMountOptions(pinia))
    const engines = () => wrapper.getComponent(OnlineModelSelect).props('localOptions')?.map(option => option.value)
    expect(engines()).toEqual(['manga_ocr', 'paddle_ocr', 'paddleocr_vl', '48px_ocr', 'ollama'])
    expect(wrapper.get('#settingsOcrEngine').text()).toContain('PaddleOCR-VL')
    expect(wrapper.get('#settingsHybridOcrEnabled').attributes('disabled')).toBeDefined()
    runtime.capabilities!.installedModels = ['manga_ocr', 'ocr_48px']
    await flushPromises()
    expect(engines()).toEqual(['manga_ocr', 'paddle_ocr', 'paddleocr_vl', '48px_ocr', 'ollama'])
    expect(wrapper.get('#settingsHybridOcrEnabled').attributes('disabled')).toBeUndefined()
    expect(JSON.stringify(store.settings)).toBe(original)
    wrapper.unmount()

  })

  it('uses the shared online model picker with the capability for each settings tab', () => {
    const store = useSettingsStore()
    store.setProofreadingEnabled(true)
    store.addProofreadingRound({ ...structuredClone(JSON.parse(JSON.stringify(store.settings.hqTranslation))),
      id: '11111111-1111-4111-8111-111111111111', name: '校对' })
    const roles = [HqTranslationSettings, OcrSettings, ProofreadingSettings].flatMap(component =>
      mount(component, globalMountOptions(pinia)).findAllComponents(OnlineModelSelect).map(picker => picker.props('role'))
    )
    expect(roles).toEqual(['hq', 'ocr_picker', 'proofreading'])
  })

  it('combines the two OCR adapters in Saber while keeping their separate bindings supplier-specific', () => {
    const baidu = { ...onlineChoice, operation: 'ocr' as const, connection: { ...onlineChoice.connection, provider: 'baidu_ocr' } }
    expect(matchesOnlineModel(onlineChoice, 'ocr_picker')).toBe(true)
    expect(matchesOnlineModel(baidu, 'ocr_picker')).toBe(true)
    expect(matchesOnlineModel(onlineChoice, 'ocr')).toBe(false)
    expect(matchesOnlineModel(baidu, 'ai_vision_ocr')).toBe(false)
  })

  it('offers text-vision cards for text workflows and keeps image input requirements', () => {
    expect(ONLINE_MODEL_LABELS).toMatchObject({ vision: '文本-视觉', translation: '机器翻译', ocr: '机器OCR' })
    for (const role of ['translation', 'insight_chat', 'plugin_agent', 'browser_dom_agent'] as const) {
      expect(matchesOnlineModel(onlineChoice, role)).toBe(true)
    }
    expect(matchesOnlineModel({ ...onlineChoice, operation: 'text' }, 'ai_vision_ocr')).toBe(false)
    expect(matchesOnlineModel(onlineChoice, 'web_import_agent')).toBe(false)
  })

  it('builds the complete provider configuration when selecting Valen for the first time', () => {
    const settings = useSettingsStore()
    const wrapper = mount(FontMatchingSettings, {
      ...globalMountOptions(pinia),
      props: { active: true, saving: true },
    })

    wrapper.getComponent(OnlineModelSelect).vm.$emit('local', 'Valen-0.8B')

    expect(settings.fontMatchingProvider).toBe('valen')
    expect(settings.providerConfigs.fontMatching.valen).toEqual({ modelName: 'Valen-0.8B', customBaseUrl: '' })
    wrapper.unmount()
  })

  it('allows selecting a local OCR engine for open-set font matching', async () => {
    const settings = useSettingsStore()
    const wrapper = mount(FontMatchingSettings, {
      ...globalMountOptions(pinia),
      props: { active: true, saving: true },
    })

    const select = wrapper.findAllComponents(UiSelect).find(
      comp => comp.find('#fontMatchOcrEngine').exists(),
    )
    expect(select).toBeDefined()
    expect(select!.props('modelValue')).toBe('none')
    expect(select!.props('options')).toContainEqual(
      expect.objectContaining({ value: 'paddleocr_vl' }),
    )
    select!.vm.$emit('change', 'paddleocr_vl')
    await flushPromises()
    expect(settings.fontMatchingOcrEngine).toBe('paddleocr_vl')
    wrapper.unmount()
  })

  it('allows adding and removing preferred canonical fonts', async () => {
    const settings = useSettingsStore()
    settings.hydrateResourceCatalogs([
      { id: 'hei-med', displayName: '[toolbox]黑体-简繁-Medium(v2.4)', isDefault: false, isBuiltin: false },
      { id: 'song-med', displayName: '[toolbox]宋体-简繁-Medium(v2.4)', isDefault: false, isBuiltin: false },
    ], [])
    const wrapper = mount(FontMatchingSettings, {
      ...globalMountOptions(pinia),
      props: { active: true, saving: true },
    })

    const combobox = wrapper.findAllComponents(UiCombobox).find(
      comp => comp.find('#fontMatchPreferredFontAdd').exists(),
    )
    expect(combobox).toBeDefined()
    expect(combobox!.props('options')).toHaveLength(2)

    combobox!.vm.$emit('change', 'hei-med')
    await flushPromises()
    expect(settings.fontMatchingPreferredFontIds).toEqual(['hei-med'])
    expect(wrapper.text()).toContain('[toolbox]黑体-简繁-Medium(v2.4)')
    expect(combobox!.props('options')).toHaveLength(1)

    const removeBtn = wrapper.find('button[aria-label="移除 [toolbox]黑体-简繁-Medium(v2.4)"]')
    expect(removeBtn.exists()).toBe(true)
    await removeBtn.trigger('click')
    await flushPromises()
    expect(settings.fontMatchingPreferredFontIds).toEqual([])
    wrapper.unmount()
  })
  it('offers a dedicated Gemini Decisions card with the Google endpoint and model prefilled', async () => {
    const options = globalMountOptions(pinia)
    const wrapper = mount(OnlineModelEditor, {
      props: { role: 'font_matching' },
      global: { ...options.global, stubs: { ...options.global.stubs, Teleport: true } },
    })
    await flushPromises()
    const supplier = wrapper.findAllComponents(UiSelect)[0]!
    expect(supplier.props('options')).toContainEqual({ value: 'gemini_decisions', label: 'Gemini Decisions' })
    expect(supplier.props('options')).not.toContainEqual(expect.objectContaining({ value: 'gemini' }))
    supplier.vm.$emit('change', 'gemini_decisions')
    await flushPromises()

    expect(wrapper.findAllComponents(UiSelect)[1]!.props('modelValue')).toBe('decision')
    expect((wrapper.get('#online-model-address').element as HTMLInputElement).value)
      .toBe('https://generativelanguage.googleapis.com/v1beta')
    expect(wrapper.getComponent(UiModelPicker).props('modelValue')).toBe('gemini-decision-1')
    wrapper.unmount()
  })

  it('retries the same model when the catalog was saved but the browser credential failed', async () => {
    const store = useOnlineModelsStore()
    const save = vi.spyOn(store, 'save').mockImplementationOnce(async next => {
      store.catalog = next
      throw new Error('凭据暂不可用')
    }).mockResolvedValueOnce()
    const options = globalMountOptions(pinia)
    const wrapper = mount(OnlineModelEditor, {
      props: { role: 'font_matching' },
      global: { ...options.global, stubs: { ...options.global.stubs, Teleport: true } },
    })
    await flushPromises()
    wrapper.findAllComponents(UiSelect)[0]!.vm.$emit('change', 'gemini_decisions')
    await flushPromises()
    await wrapper.get('#online-model-api_key').setValue('test-only')
    const add = wrapper.findAll('button').find(button => button.text() === '添加')!
    await add.trigger('click')
    await flushPromises()
    expect(wrapper.text()).toContain('凭据暂不可用')
    expect(wrapper.emitted('saved')).toBeUndefined()
    await add.trigger('click')
    await flushPromises()
    expect(save).toHaveBeenCalledTimes(2)
    expect(save.mock.calls[1]).toEqual(save.mock.calls[0])
    expect(save.mock.calls[1]![0].models).toHaveLength(1)
    expect(wrapper.emitted('saved')).toHaveLength(1)
    wrapper.unmount()
  })

  it('uses fixed select primitives for flat OCR enum fields', () => {
    const wrapper = mount(OcrSettings, globalMountOptions(pinia))
    const optionValues = mountedSelectOptionValues(wrapper)

    expect(optionValues).toContainEqual(expect.arrayContaining(['auto_detect', 'JAP']))
    expect(optionValues).toContainEqual(expect.arrayContaining(['normal', 'json', 'paddleocr_vl']))
  })

  it('makes the supported detector models available to the shared model picker', () => {
    const wrapper = mount(DetectionSettings, globalMountOptions(pinia))
    const picker = wrapper.getComponent(ModelPicker)
    expect(picker.props('localOptions')?.map(option => option.value)).toEqual(['ctd', 'yolo', 'default'])
    expect(picker.props('requiredModels')).toContain('saber_yolo')
    expect(picker.props('localModelKeys')?.yolo).toBe('detector_yolo')
  })

  it('routes detection setting labels and hints through typed UiField props', () => {
    const source = readFileSync(resolve(process.cwd(), 'src/components/settings/DetectionSettings.vue'), 'utf8')

    expect(source).not.toMatch(/<label\b/)
    expect(source).not.toContain('class="ui-form-hint"')
    expect(source).toContain('label="检测器类型"')
    expect(source).toContain('control-id="settingsTextDetector"')

    const wrapper = mount(DetectionSettings, globalMountOptions(pinia))
    const fields = wrapper.findAllComponents(UiField)
    const fieldByLabel = (label: string) => fields.find(field => field.props('label') === label)

    expect(fieldByLabel('检测器类型')?.props('controlId')).toBe('settingsTextDetector')
    expect(fieldByLabel('最小文本框面积占比 (%)')?.props('hint')).toContain('极小文本框')
    expect(fieldByLabel('SaberYOLO 拆分阈值 (%)')?.props('hint')).toContain('默认 50%')
    expect(fieldByLabel('掩膜膨胀大小')?.props('hint')).toContain('4–6 px')
    expect(fieldByLabel('掩膜膨胀大小')?.props('hint')).toContain('粗描边')
  })

  it('keeps detection controls bound to the current store draft after it is replaced', async () => {
    const store = useSettingsStore()
    const wrapper = mount(DetectionSettings, globalMountOptions(pinia))
    const replacement = JSON.parse(JSON.stringify(store.settings)) as typeof store.settings
    replacement.textDetector = 'yolo'
    replacement.boxExpand.ratio = 17
    store.settings = replacement
    await wrapper.vm.$nextTick()

    const detector = wrapper.getComponent(ModelPicker)
    const numbers = wrapper.findAllComponents({ name: 'UiNumberField' })

    expect(detector.props('localProvider')).toBe('yolo')
    expect(numbers.some(field => (
      field.props('inputId') === 'settingsBoxExpandRatio'
        && field.props('modelValue') === 17
    ))).toBe(true)
  })

  it('keeps continuous detection fields on decimal input steps', () => {
    const wrapper = mount(DetectionSettings, globalMountOptions(pinia))
    const numberFields = wrapper.findAllComponents({ name: 'UiNumberField' })
    const fieldsById = new Map(numberFields.map(field => [field.props('inputId'), field]))
    const expectedSteps = new Map<string, number>([
      ['settingsMinTextBlockAreaPercent', 0.01],
      ['settingsAuxYoloConfThreshold', 0.05],
      ['settingsAuxYoloOverlapThreshold', 0.05],
      ['settingsSaberYoloRefineOverlapThreshold', 0.1],
      ['settingsBoxExpandRatio', 0.1],
      ['settingsBoxExpandTop', 0.1],
      ['settingsBoxExpandBottom', 0.1],
      ['settingsBoxExpandLeft', 0.1],
      ['settingsBoxExpandRight', 0.1],
      ['settingsMaskBoxExpandRatio', 0.1],
    ])

    for (const [inputId, step] of expectedSteps) {
      expect(fieldsById.get(inputId)?.props('step')).toBe(step)
    }
    expect(fieldsById.get('settingsMaskDilateSize')?.props('step')).toBe(1)
  })

  it('routes HQ translation labels and hints through typed UiField props', () => {
    const source = readFileSync(resolve(process.cwd(), 'src/components/settings/HqTranslationSettings.vue'), 'utf8')

    expect(source).not.toMatch(/<label\b/)
    expect(source).not.toContain('class="ui-form-hint"')

    const wrapper = mount(HqTranslationSettings, globalMountOptions(pinia))
    const fields = wrapper.findAllComponents(UiField)
    const fieldByLabel = (label: string) => fields.find(field => field.props('label') === label)

    expect(fieldByLabel('高质量翻译模型')?.props('controlId')).toBe('settingsHqTranslateProvider')
    expect(fieldByLabel('批次大小')?.props('hint')).toBe('每批处理的图片数量 (推荐3-5张)')
    expect(fieldByLabel('RPM限制')?.props('hint')).toBe('每分钟请求数，0表示无限制')
    expect(fieldByLabel('重试次数')?.props('hint')).toBe('业务重试：空结果/结构解析失败')
    expect(fieldByLabel('传输重试')?.props('hint')).toBe('网络超时/429/5xx')

    expect(fields.map(field => field.props('hint')).filter(Boolean)).toEqual(expect.arrayContaining([
      '使用 response_format: json_object',
      '使用流式API调用',
    ]))

    const batchSize = wrapper.findAllComponents({ name: 'UiNumberField' })
      .find(field => field.props('inputId') === 'settingsHqBatchSize')
    expect(batchSize?.props('min')).toBe(1)
    expect(batchSize?.props('max')).toBeUndefined()
  })

  it('keeps HQ translation controls bound to the current store draft after it is replaced', async () => {
    const store = useSettingsStore()
    const wrapper = mount(HqTranslationSettings, globalMountOptions(pinia))
    const replacement = JSON.parse(JSON.stringify(store.settings)) as typeof store.settings
    replacement.hqTranslation.onlineModelId = 'replacement-model'
    replacement.hqTranslation.batchSize = 7
    replacement.hqTranslation.openaiOptions.execution.rpmLimit = 321
    store.settings = replacement
    await wrapper.vm.$nextTick()

    expect(wrapper.getComponent(OnlineModelSelect).props('modelId')).toBe('replacement-model')
    const numbers = wrapper.findAllComponents({ name: 'UiNumberField' })
    expect(numbers.find(field => field.props('inputId') === 'settingsHqBatchSize')?.props('modelValue'))
      .toBe(7)
    expect(numbers.find(field => field.props('inputId') === 'settingsHqRpmLimit')?.props('modelValue'))
      .toBe(321)
  })

  it('routes proofreading round labels and hints through typed UiField props', () => {
    const store = useSettingsStore()
    store.setProofreadingEnabled(true)
    store.addProofreadingRound({
      id: '11111111-1111-4111-8111-111111111111',
      name: '第一轮校对',
      provider: 'siliconflow',
      apiKey: '',
      modelName: '',
      customBaseUrl: '',
      openaiOptions: {
        request: {
          forceJsonOutput: false,
        },
        execution: {
          useStream: true,
          rpmLimit: 0,
          transportRetries: 1,
          businessRetries: 1,
        },
      },
      batchSize: 3,
      prompt: '校对提示词',
    })
    const source = readFileSync(resolve(process.cwd(), 'src/components/settings/ProofreadingSettings.vue'), 'utf8')

    expect(source).not.toMatch(/<label\b/)
    expect(source).not.toContain('class="ui-form-hint"')

    const wrapper = mount(ProofreadingSettings, globalMountOptions(pinia))
    const fields = wrapper.findAllComponents(UiField)
    const fieldByControlId = (controlId: string) =>
      fields.find(field => field.props('controlId') === controlId)
    const roundControlId = (field: string) =>
      `proofreadingRound-11111111-1111-4111-8111-111111111111-${field}`

    expect(fieldByControlId('settingsProofreadingMaxRetries')).toBeUndefined()
    expect(source).not.toContain('全局重试次数')
    expect(fieldByControlId(roundControlId('Name'))?.props('label')).toBe('轮次名称')
    expect(fieldByControlId(roundControlId('Provider'))?.props('label')).toBe('校对模型')
    expect(fieldByControlId(roundControlId('BatchSize'))?.props('label')).toBe('批次大小')
    expect(fieldByControlId(roundControlId('RpmLimit'))?.props('label')).toBe('RPM限制')
    expect(fieldByControlId(roundControlId('BusinessRetries'))?.props('label')).toBe('业务重试')
    expect(fieldByControlId(roundControlId('TransportRetries'))?.props('label')).toBe('传输重试')
    expect(fieldByControlId(roundControlId('Prompt'))?.props('label')).toBe('校对偏好')

    expect(fields.map(field => field.props('hint')).filter(Boolean)).toEqual(expect.arrayContaining([
      '翻译完成后自动进行AI校对',
      '使用 response_format: json_object',
      '使用流式API调用，避免超时',
    ]))

    const batchSize = wrapper.findAllComponents({ name: 'UiNumberField' })
      .find(field => field.props('inputId') === roundControlId('BatchSize'))
    expect(batchSize?.props('min')).toBe(1)
    expect(batchSize?.props('max')).toBeUndefined()
  })

  it('routes OCR setting labels and hints through typed UiField props', () => {
    const source = readFileSync(resolve(process.cwd(), 'src/components/settings/OcrSettings.vue'), 'utf8')

    expect(source).not.toMatch(/<label\b/)
    expect(source).not.toContain('class="ui-form-hint"')
    expect(source).not.toContain('paddleocr-vl-lang-selector label')
    expect(source).not.toContain('.ocr-settings__prompt-language-field .ui-combobox')
    expect(source).toContain('class="ocr-settings__prompt-language-combobox"')
    expect(source).toContain('class="ocr-settings__prompt-mode-hint"')

    const store = useSettingsStore()
    store.updateHybridOcr({ enabled: true })
    store.updateAiVisionOcr({ promptMode: 'paddleocr_vl' })
    const wrapper = mount(OcrSettings, globalMountOptions(pinia))
    const fields = wrapper.findAllComponents(UiField)
    const fieldByControlId = (controlId: string) =>
      fields.find(field => field.props('controlId') === controlId)

    expect(fieldByControlId('settingsOcrEngine')?.props('label')).toBe('OCR 模型')
    expect(fieldByControlId('settingsSourceLanguage')).toBeUndefined()
    expect(fieldByControlId('settingsHybridOcrEnabled')?.props('label')).toBe('启用混合OCR')
    expect(fieldByControlId('settingsHybridOcrEnabled')?.props('hint')).toContain('textline')
    expect(fieldByControlId('settingsHybridSecondaryOcr')?.props('label')).toBe('备用OCR')
    expect(fieldByControlId('settingsHybridThreshold')?.props('label')).toBe('混合阈值')
    expect(fieldByControlId('settingsPaddleOcrVlSourceLanguage')?.props('hint'))
      .toContain('生成 PaddleOCR-VL 识别提示词')
    expect(fieldByControlId('settingsBaiduSourceLanguage')?.props('label')).toBe('源语言')
    expect(fieldByControlId('settingsAiVisionOcrPrompt')?.props('label')).toBe('OCR提示词')
    expect(fieldByControlId('settingsAiVisionPaddleOcrVlSourceLanguage')?.props('label')).toBe('源语言')
    expect(fieldByControlId('settingsAiVisionPaddleOcrVlSourceLanguage')?.props('hint'))
      .toContain('重新生成 OCR 模型提示词')
    expect(fieldByControlId('settingsRpmAiVisionOcr')?.props('hint')).toBe('0 表示无限制')
    expect(fieldByControlId('settingsAiVisionUseStream')?.props('hint')).toBe('使用流式请求并在终端输出流式日志')
    expect(fieldByControlId('settingsMinImageSize')?.props('hint')).toContain('VLM模型通常要求图片尺寸')
  })

  it('keeps OCR controls bound to the current store draft after it is replaced', async () => {
    const store = useSettingsStore()
    store.setOcrEngine('ai_vision')
    const wrapper = mount(OcrSettings, globalMountOptions(pinia))
    const replacement = JSON.parse(JSON.stringify(store.settings)) as typeof store.settings
    replacement.baiduOcr.onlineModelId = 'replacement-baidu'
    replacement.aiVisionOcr.onlineModelId = 'replacement-vision-model'
    replacement.aiVisionOcr.openaiOptions.execution.rpmLimit = 456
    store.settings = replacement
    await wrapper.vm.$nextTick()

    const picker = wrapper.getComponent(OnlineModelSelect)
    expect(picker.props('modelId')).toBe('replacement-vision-model')
    const numbers = wrapper.findAllComponents({ name: 'UiNumberField' })
    expect(numbers.find(field => field.props('inputId') === 'settingsRpmAiVisionOcr')?.props('modelValue'))
      .toBe(456)
    store.setOcrEngine('baidu_ocr')
    await wrapper.vm.$nextTick()
    expect(picker.props('modelId')).toBe('replacement-baidu')
  })

  it('passes stable ids and accessible names into searchable combobox fields', () => {
    const files = [
      'src/components/settings/OcrSettings.vue',
      'src/components/settings/TextStyleForm.vue',
      'src/components/translate/settings-sidebar/TextStyleSection.vue',
      'src/components/product/ProductBookSelector.vue',
    ]

    for (const file of files) {
      const source = readFileSync(resolve(process.cwd(), file), 'utf8')
      const comboboxTags = source.match(/<UiCombobox[\s\S]*?>/g) ?? []
      expect(comboboxTags.length, `${file} should render searchable comboboxes`).toBeGreaterThan(0)

      for (const tag of comboboxTags) {
        expect(tag, `${file} combobox should expose a stable trigger id`).toMatch(/input-id=|:input-id=/)
        expect(tag, `${file} combobox should expose an accessible name`).toMatch(/aria-label=|:aria-label=/)
      }
    }
  })

  it('keeps credential and service address inputs out of function settings', () => {
    for (const component of [HqTranslationSettings, OcrSettings, ProofreadingSettings]) {
      expect(mount(component, globalMountOptions(pinia)).find('input[type="password"]').exists()).toBe(false)
    }
  })

  it('uses product action rows for settings prompt controls instead of local reset and format skins', () => {
    const promptFiles = [
      'src/components/settings/HqTranslationSettings.vue',
      'src/components/settings/OcrSettings.vue',
      'src/components/settings/ProofreadingSettings.vue',
      'src/components/settings/TranslationSettings.vue',
    ]

    for (const file of promptFiles) {
      const source = readFileSync(resolve(process.cwd(), file), 'utf8')
      expect(source, `${file} should use ProductActionRow for prompt actions`).toContain('ProductActionRow')
      expect(source, `${file} should not keep local prompt format skins`).not.toContain('prompt-format-selector')
      expect(source, `${file} should not keep local reset button skins`).not.toContain('reset-btn')
      expect(source, `${file} should not keep HQ reset skins`).not.toContain('hq-reset-prompt-btn')
    }

    const savedPromptsPicker = readFileSync(
      resolve(process.cwd(), 'src/components/settings/SavedPromptsPicker.vue'),
      'utf8',
    )
    expect(savedPromptsPicker).toContain('ProductChipList')
    expect(savedPromptsPicker).not.toContain('prompt-chip')
    expect(savedPromptsPicker).not.toContain('prompts-chips-container')
    expect(savedPromptsPicker).not.toContain('picker-label')
  })

  it('uses panel textarea variants for settings prompt editors', () => {
    const promptFiles = [
      'src/components/settings/HqTranslationSettings.vue',
      'src/components/settings/OcrSettings.vue',
      'src/components/settings/ProofreadingSettings.vue',
      'src/components/settings/TranslationSettings.vue',
    ]

    for (const file of promptFiles) {
      const source = readFileSync(resolve(process.cwd(), file), 'utf8')
      const textareaTags = source.match(/<UiTextarea[\s\S]*?>/g) ?? []
      expect(textareaTags.length, `${file} should render prompt textareas`).toBeGreaterThan(0)
      for (const tag of textareaTags) {
        expect(tag, `${file} prompt textareas should use the product panel variant`).toContain('variant="panel"')
      }
    }
  })

  it('keeps HQ and proofreading settings on shared button primitives without owner button skins', () => {
    const files = [
      'src/components/settings/HqTranslationSettings.vue',
      'src/components/settings/ProofreadingSettings.vue',
    ]

    for (const file of files) {
      const source = readFileSync(resolve(process.cwd(), file), 'utf8')
      expect(source, `${file} should express actions through UiButton`).toContain('<UiButton')
      expect(source, `${file} should not override shared button tokens`).not.toContain('--ui-button-')
    }

    const proofreadingSource = readFileSync(
      resolve(process.cwd(), 'src/components/settings/ProofreadingSettings.vue'),
      'utf8',
    )
    expect(proofreadingSource).toContain('variant="danger"')
    expect(proofreadingSource).toContain('class="proofreading-settings__add-round-action"')
    expect(proofreadingSource).toContain('class="proofreading-settings__round-delete-action"')
    expect(proofreadingSource).toContain('<UiIcon name="plus"')
    expect(proofreadingSource).not.toContain('+ 添加轮次')
    expect(proofreadingSource).not.toContain('class="proofreading-round"')
    expect(proofreadingSource).not.toContain('class="round-header"')
    expect(proofreadingSource).not.toContain('class="round-title"')
    expect(proofreadingSource).not.toContain('class="round-content"')
  })

  it('groups standalone settings connection tests with product action rows', () => {
    const translationSettings = readFileSync(
      resolve(process.cwd(), 'src/components/settings/TranslationSettings.vue'),
      'utf8',
    )
    const ocrSettings = readFileSync(
      resolve(process.cwd(), 'src/components/settings/OcrSettings.vue'),
      'utf8',
    )

    expect(translationSettings).toContain('aria-label="本地翻译连接测试"')
    expect(translationSettings).not.toMatch(/<UiField v-show="isLocalProvider" variant="settings">\s*<UiButton/)
    expect(translationSettings).not.toMatch(/<UiField v-show="!isLocalProvider" variant="settings">\s*<UiButton/)

    expect(ocrSettings).toContain('aria-label="AI 视觉 OCR 操作"')
    expect(ocrSettings).not.toMatch(/<UiButton variant="secondary" block @click="testBaiduOcr"/)
    expect(ocrSettings).not.toMatch(/<UiButton variant="secondary" block @click="testAiVisionOcr"/)
  })

  it('removes the obsolete PP-OCR language control but routes PaddleOCR-VL through the store', () => {
    const source = readFileSync(resolve(process.cwd(), 'src/components/settings/OcrSettings.vue'), 'utf8')

    expect(source).not.toContain('setSourceLanguage')
    expect(source).not.toContain('settingsSourceLanguage')
    expect(source).toContain('settingsStore.updatePaddleOcrVl')
  })

  it('uses primary model-fetch emphasis in settings pages without changing embedded model pickers', () => {
    const settingsFiles = [
      'src/components/settings/TranslationSettings.vue',
      'src/components/settings/OcrSettings.vue',
      'src/components/settings/HqTranslationSettings.vue',
      'src/components/settings/ProofreadingSettings.vue',
    ]
    for (const file of settingsFiles) {
      const source = readFileSync(resolve(process.cwd(), file), 'utf8')
      const modelPickerTags = source.match(/<UiModelPicker[\s\S]*?>/g) ?? []
      expect(modelPickerTags.length, `${file} should render model picker fields`).toBeGreaterThan(0)
      for (const tag of modelPickerTags) {
        if (tag.includes(':show-fetch="false"') || tag.includes('show-fetch="false"')) {
          continue
        }
        expect(tag, `${file} should use primary model-fetch emphasis`).toContain('fetch-variant="primary"')
      }
    }

    const insightModelProviderSource = readFileSync(
      resolve(process.cwd(), 'src/components/insight/settings/InsightModelProviderSection.vue'),
      'utf8',
    )
    expect(insightModelProviderSource).toContain('<UiModelPicker')
    expect(insightModelProviderSource).toContain('fetch-variant="primary"')

    const embeddedFiles = [
      'src/components/translate/web-import/WebImportBasicSettingsPanel.vue',
      'src/components/settings/PluginAgentModal.vue',
    ]

    for (const file of embeddedFiles) {
      const source = readFileSync(resolve(process.cwd(), file), 'utf8')
      expect(source).not.toContain('fetch-variant="primary"')
    }
  })

  it('ignores stale HQ translation model-list responses after provider changes', async () => {
    const store = useSettingsStore()
    store.settings.hqTranslation.provider = 'ollama'

    const pendingModels = createDeferred<{ models: Array<{ id: string; name: string }> }>()
    fetchModelsMock.mockReturnValueOnce(pendingModels.promise)

    const wrapper = mount(HqTranslationSettings, globalMountOptions(pinia))
    wrapper.getComponent(UiModelPicker).vm.$emit('fetch')
    expect(fetchModelsMock).toHaveBeenCalledWith('ollama', '', '', 'hq')

    wrapper.findAllComponents(OnlineModelSelect).find(picker => picker.props('role') === 'hq')!.vm.$emit('select', onlineChoice)

    pendingModels.resolve({
      models: [{ id: 'stale-hq-model', name: 'Stale HQ Model' }],
    })
    await flushPromises()

    expect(mountedComboboxOptionValues(wrapper)).not.toContain('stale-hq-model')
  })

  it('ignores stale AI Vision OCR model-list responses after provider changes', async () => {
    const store = useSettingsStore()
    store.settings.ocrEngine = 'ai_vision'
    store.settings.aiVisionOcr.provider = 'ollama'

    const pendingModels = createDeferred<{ models: Array<{ id: string; name: string }> }>()
    fetchModelsMock.mockReturnValueOnce(pendingModels.promise)

    const wrapper = mount(OcrSettings, globalMountOptions(pinia))
    wrapper.getComponent(UiModelPicker).vm.$emit('fetch')
    expect(fetchModelsMock).toHaveBeenCalledWith('ollama', '', '', 'ai_vision_ocr')

    wrapper.getComponent(OnlineModelSelect).vm.$emit('select', onlineChoice)

    pendingModels.resolve({
      models: [{ id: 'stale-vision-model', name: 'Stale Vision Model' }],
    })
    await flushPromises()

    expect(mountedComboboxOptionValues(wrapper)).not.toContain('stale-vision-model')
  })

  it('ignores stale proofreading round model-list responses after round provider changes', async () => {
    const store = useSettingsStore()
    store.setProofreadingEnabled(true)
    store.addProofreadingRound({
      id: '11111111-1111-4111-8111-111111111111',
      name: '第一轮校对',
      provider: 'ollama',
      apiKey: '',
      modelName: '',
      customBaseUrl: '',
      openaiOptions: {
        request: {
          forceJsonOutput: false,
        },
        execution: {
          useStream: true,
          rpmLimit: 0,
          transportRetries: 1,
          businessRetries: 1,
        },
      },
      batchSize: 3,
      prompt: '校对提示词',
    })

    const pendingModels = createDeferred<{ models: Array<{ id: string; name: string }> }>()
    fetchModelsMock.mockReturnValueOnce(pendingModels.promise)

    const wrapper = mount(ProofreadingSettings, globalMountOptions(pinia))
    wrapper.getComponent(UiModelPicker).vm.$emit('fetch')
    expect(fetchModelsMock).toHaveBeenCalledWith(
      'ollama',
      '',
      '',
      'proofreading_11111111-1111-4111-8111-111111111111',
    )

    wrapper.findAllComponents(OnlineModelSelect).find(picker => picker.props('role') === 'proofreading')!.vm.$emit('select', onlineChoice)

    pendingModels.resolve({
      models: [{ id: 'stale-proofreading-model', name: 'Stale Proofreading Model' }],
    })
    await flushPromises()

    expect(mountedComboboxOptionValues(wrapper)).not.toContain('stale-proofreading-model')
  })
})
