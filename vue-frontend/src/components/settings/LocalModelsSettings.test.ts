import { flushPromises, mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import LocalModelsSettings from './LocalModelsSettings.vue'
import ModelPicker from './ModelPicker.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import { createPinia, setActivePinia } from 'pinia'
import { useRuntimeStore } from '@/stores/runtimeStore'
import type { LocalModelCatalog } from '@/api/v2/models'
import { DETECTOR_MODEL_KEYS } from '@/utils/localModelAvailability'

const api = vi.hoisted(() => ({ getLocalModels: vi.fn(), installLocalModels: vi.fn(), cancelLocalModelInstall: vi.fn() }))
vi.mock('@/api/v2/models', () => api)

function catalog(): LocalModelCatalog {
  return {
    directory: 'C:/app/models',
    sources: [{ id: 'auto', label: '自动', configured: true }, { id: 'modelscope', label: '魔搭社区', configured: false }, { id: 'github', label: 'GitHub', configured: true }],
    models: [
      { id: 'detector_default', label: 'Default', description: '文字检测', sizeBytes: 100, installed: true, directory: 'models/default', partialBytes: 0 },
      { id: 'manga_ocr', label: 'MangaOCR', description: '文字识别', sizeBytes: 1000, installed: false, directory: 'models/manga_ocr', partialBytes: 500 },
      { id: 'valen_08b', label: 'Valen-0.8B', description: '字体匹配', sizeBytes: 2000, installed: false, directory: 'models/Valen-0.8B', partialBytes: 0, optional: true },
    ],
    task: { status: 'idle', modelIds: [], results: {} },
  }
}

async function togglePicker(wrapper: ReturnType<typeof mount>, open: boolean) {
  const event = Object.assign(new Event('toggle'), { newState: open ? 'open' : 'closed' })
  wrapper.get('[popover]').element.dispatchEvent(event)
  await flushPromises()
}

describe('model management', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    useRuntimeStore().assumeLocalForTests()
    vi.useFakeTimers()
    vi.clearAllMocks()
    api.getLocalModels.mockImplementation(async () => catalog())
    api.installLocalModels.mockResolvedValue({ status: 'completed', modelIds: [], results: {} })
    api.cancelLocalModelInstall.mockResolvedValue({ status: 'cancelled', modelIds: [], results: {} })
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('never downloads on mount and disables unconfigured sources without idle polling', async () => {
    const wrapper = mount(LocalModelsSettings, { props: { active: true } })
    await flushPromises()
    expect(api.installLocalModels).not.toHaveBeenCalled()
    expect(wrapper.text()).toContain('C:/app/models')
    expect(wrapper.findComponent(UiSelect).props('options')).toContainEqual({ value: 'modelscope', label: '魔搭社区（尚未配置）', disabled: true })
    await vi.advanceTimersByTimeAsync(5000)
    expect(api.getLocalModels).toHaveBeenCalledTimes(1)
    wrapper.unmount()
  })

  it('refreshes an idle visible list after another window changes installations', async () => {
    const wrapper = mount(LocalModelsSettings, { props: { active: true } })
    await flushPromises()
    const installed = catalog()
    installed.models[1]!.installed = true
    api.getLocalModels.mockResolvedValueOnce(installed)
    useRuntimeStore().capabilities!.installedModels = ['detector_default', 'manga_ocr']
    await flushPromises()
    expect(api.getLocalModels).toHaveBeenCalledTimes(2)
    expect(wrapper.get('[data-model-id="manga_ocr"]').text()).toContain('已安装')
    wrapper.unmount()
  })

  it('uses one installer for missing models and verification', async () => {
    const wrapper = mount(LocalModelsSettings, { props: { active: true } })
    await flushPromises()
    const installAll = wrapper.findAll('button').find(button => button.text().startsWith('一键安装翻译模型'))
    expect(installAll).toBeDefined()
    await installAll!.trigger('click')
    await flushPromises()
    expect(api.installLocalModels).toHaveBeenLastCalledWith({ modelIds: ['manga_ocr'], source: 'auto', verify: false })
    await wrapper.get('[aria-label="校验 Default"]').trigger('click')
    await flushPromises()
    expect(api.installLocalModels).toHaveBeenLastCalledWith({ modelIds: ['detector_default'], source: 'auto', verify: true })
    await wrapper.get('[aria-label="下载或修复 Valen-0.8B"]').trigger('click')
    await flushPromises()
    expect(api.installLocalModels).toHaveBeenLastCalledWith({ modelIds: ['valen_08b'], source: 'auto', verify: false })
    wrapper.unmount()
  })

  it('keeps failures readable and enables retry', async () => {
    api.installLocalModels.mockRejectedValueOnce(new Error('磁盘空间不足'))
    const wrapper = mount(LocalModelsSettings, { props: { active: true } })
    await flushPromises()
    await wrapper.get('[aria-label="下载或修复 MangaOCR"]').trigger('click')
    await flushPromises()
    expect(wrapper.get('[role="alert"]').text()).toContain('磁盘空间不足')
    expect(wrapper.get('[aria-label="下载或修复 MangaOCR"]').attributes('disabled')).toBeUndefined()
    wrapper.unmount()
  })

  it('stops polling on hidden tabs and unmount without cancelling backend work', async () => {
    api.getLocalModels.mockImplementation(async () => ({ ...catalog(), task: { status: 'running', modelIds: ['manga_ocr'], results: {}, phase: 'downloading', currentModelId: 'manga_ocr', totalBytes: 1000, downloadedBytes: 500 } }))
    const wrapper = mount(LocalModelsSettings, { props: { active: true } })
    await flushPromises()
    expect(wrapper.get('progress').attributes('value')).toBe('50')
    await vi.advanceTimersByTimeAsync(1000)
    expect(api.getLocalModels).toHaveBeenCalledTimes(2)
    await wrapper.setProps({ active: false })
    await vi.advanceTimersByTimeAsync(4000)
    expect(api.getLocalModels).toHaveBeenCalledTimes(2)
    await wrapper.setProps({ active: true })
    await flushPromises()
    expect(api.getLocalModels).toHaveBeenCalledTimes(3)
    wrapper.unmount()
    await vi.advanceTimersByTimeAsync(4000)
    expect(api.getLocalModels).toHaveBeenCalledTimes(3)
    expect(api.cancelLocalModelInstall).not.toHaveBeenCalled()
  })

  it('cancels only after an explicit click', async () => {
    api.getLocalModels.mockImplementationOnce(async () => ({ ...catalog(), task: { status: 'running', modelIds: ['manga_ocr'], results: {} } }))
    const wrapper = mount(LocalModelsSettings, { props: { active: true } })
    await flushPromises()
    const cancel = wrapper.findAll('button').find(button => button.text() === '取消操作')
    expect(cancel).toBeDefined()
    await cancel!.trigger('click')
    await flushPromises()
    expect(api.cancelLocalModelInstall).toHaveBeenCalledTimes(1)
    wrapper.unmount()
  })

  it('does not resume polling when an install response arrives after the dialog closes', async () => {
    let acceptInstall!: (value: unknown) => void
    api.getLocalModels.mockResolvedValueOnce(catalog()).mockResolvedValue({ ...catalog(), task: { status: 'running', modelIds: ['manga_ocr'], results: {} } })
    api.installLocalModels.mockImplementationOnce(() => new Promise(resolve => { acceptInstall = resolve }))
    const wrapper = mount(LocalModelsSettings, { props: { active: true } })
    await flushPromises()
    await wrapper.get('[aria-label="下载或修复 MangaOCR"]').trigger('click')
    wrapper.unmount()
    acceptInstall({ status: 'running', modelIds: ['manga_ocr'], results: {} })
    await flushPromises()
    await vi.advanceTimersByTimeAsync(4000)
    expect(api.getLocalModels).toHaveBeenCalledTimes(1)
  })

  it('retries failed catalogs in place without changing the selection or installing a model', async () => {
    vi.stubGlobal('IntersectionObserver', class { observe() {} disconnect() {} })
    api.getLocalModels.mockRejectedValueOnce(new Error('无法读取安装状态'))
    const wrapper = mount(ModelPicker, { props: {
      label: 'OCR', role: 'ocr_picker', error: '在线模型读取失败',
      localModelKeys: DETECTOR_MODEL_KEYS,
      localOptions: [{ value: 'default', label: 'Default' }],
    } })
    await togglePicker(wrapper, true)
    const errors = wrapper.findAll('[role="alert"]')
    expect(errors[0]!.text()).toContain('在线模型读取失败')
    expect(errors[1]!.text()).toContain('无法读取安装状态')
    await errors[0]!.get('button').trigger('click')
    expect(wrapper.emitted('retry')).toHaveLength(1)
    await wrapper.setProps({ error: '' })
    await errors[1]!.get('button').trigger('click')
    await flushPromises()
    expect(wrapper.find('[role="alert"]').exists()).toBe(false)
    expect(wrapper.get('.model-picker__local-row button').attributes('disabled')).toBeUndefined()
    expect(wrapper.text()).not.toContain('没有匹配')
    expect(api.installLocalModels).not.toHaveBeenCalled()
    expect(wrapper.emitted('local')).toBeUndefined()
    wrapper.unmount()
  })

  it('downloads selected detector dependencies through the shared task and waits for validation', async () => {
    vi.stubGlobal('IntersectionObserver', class { observe() {} disconnect() {} })
    const state = catalog()
    const defaultModel = state.models.find(model => model.id === 'detector_default')!
    defaultModel.installed = false
    const yolo = { ...defaultModel, id: 'detector_yolo', label: 'YOLO' }
    const refinement = { ...defaultModel, id: 'saber_yolo', label: 'SaberYOLO' }
    state.models.push(yolo, refinement)
    api.getLocalModels.mockImplementation(async () => structuredClone(state))
    api.installLocalModels.mockImplementation(async () => {
      state.task = { status: 'running', phase: 'downloading', currentModelId: yolo.id,
        modelIds: [yolo.id, defaultModel.id, refinement.id], downloadedBytes: 69, totalBytes: 300, results: {} }
      return structuredClone(state.task)
    })
    const wrapper = mount(ModelPicker, { props: {
      label: '检测器类型', localModelKeys: DETECTOR_MODEL_KEYS, localProvider: 'default',
      localOptions: [{ value: 'yolo', label: 'YOLO' }, { value: 'default', label: 'Default' }],
      requiredModels: ['aux_ysg_yolo', 'saber_yolo'],
    } })
    await togglePicker(wrapper, true)
    const row = () => wrapper.findAll('.model-picker__local-row')[0]!
    expect(row().get('button').attributes('disabled')).toBeDefined()
    await row().get('[aria-label="下载 YOLO"]').trigger('click')
    await flushPromises()
    expect(api.installLocalModels).toHaveBeenCalledWith({
      modelIds: ['detector_yolo', 'detector_default', 'saber_yolo'], source: 'auto', verify: false,
    })
    expect(row().text()).toContain('下载中 23%')
    yolo.installed = true
    defaultModel.installed = true
    refinement.installed = true
    state.task.phase = 'verifying'
    await vi.advanceTimersByTimeAsync(1000)
    expect(row().get('button').attributes('disabled')).toBeDefined()
    await togglePicker(wrapper, false)
    const before = api.getLocalModels.mock.calls.length
    await vi.advanceTimersByTimeAsync(2000)
    expect(api.getLocalModels).toHaveBeenCalledTimes(before)
    expect(api.cancelLocalModelInstall).not.toHaveBeenCalled()
    state.task = { ...state.task, status: 'completed' }
    await togglePicker(wrapper, true)
    expect(row().get('button').attributes('disabled')).toBeUndefined()
    expect(wrapper.emitted('local')).toBeUndefined()
    wrapper.unmount()
  })

  it('lists unavailable models for regular public users without calling administration endpoints', async () => {
    vi.stubGlobal('IntersectionObserver', class { observe() {} disconnect() {} })
    const runtime = useRuntimeStore()
    runtime.capabilities!.profile = 'public'
    runtime.capabilities!.installedModels = []
    const wrapper = mount(ModelPicker, { props: {
      label: '检测器类型', localModelKeys: DETECTOR_MODEL_KEYS,
      localOptions: [{ value: 'yolo', label: 'YOLO' }],
    } })
    await togglePicker(wrapper, true)
    expect(wrapper.get('.model-picker__local-row').text()).toContain('需管理员安装')
    expect(wrapper.find('.model-picker__download').exists()).toBe(false)
    expect(api.getLocalModels).not.toHaveBeenCalled()
    wrapper.unmount()
  })
})
