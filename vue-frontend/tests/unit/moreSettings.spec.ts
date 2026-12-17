import { flushPromises, mount } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import ModelPicker from '@/components/settings/ModelPicker.vue'
import MoreSettings from '@/components/settings/MoreSettings.vue'
import UiFileInput from '@/components/ui/UiFileInput.vue'

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(promiseResolve => {
    resolve = promiseResolve
  })
  return { promise, resolve }
}

const mocks = vi.hoisted(() => ({
  cleanTemp: vi.fn(),
  restricted: false,
  listFonts: vi.fn(),
  uploadFont: vi.fn(),
  toast: {
    error: vi.fn(),
    success: vi.fn(),
  },
  settings: {
    exportPreferences: {
      preserveOriginalFilenames: false,
    },
    settings: {
      upscaleModel: 'waifu2x_art_scan',
      removeTextWithOcr: false,
      aiLineBreaks: false,
      compressVisionImages: true,
      lamaDisableResize: false,
    },
    fontCatalog: [] as Array<Record<string, unknown>>,
    promptCatalog: [] as Array<Record<string, unknown>>,
    hydrateResourceCatalogs: vi.fn(),
    upsertFont: vi.fn(),
    setRemoveTextWithOcr: vi.fn(),
    setAiLineBreaks: vi.fn(),
    setCompressVisionImages: vi.fn(),
    setLamaDisableResize: vi.fn(),
  },
}))

vi.mock('@/stores/settings', () => ({
  useSettingsStore: () => mocks.settings,
}))

vi.mock('@/api/v2/settings', () => ({
  cleanV2TempFiles: mocks.cleanTemp,
  listV2Fonts: mocks.listFonts,
  uploadV2Font: mocks.uploadFont,
}))

vi.mock('@/utils/toast', () => ({
  useToast: () => mocks.toast,
}))

vi.mock('@/composables/usePublicUserAccess', () => ({
  usePublicUserAccess: () => ({
    restricted: () => mocks.restricted,
    lamaDisableResizeEditable: () => true,
    lamaDisableResizeValue: () => false,
  }),
}))

function mountSettings() {
  return mount(MoreSettings, {
    global: {
      stubs: {
        ParallelSettings: true,
        LocalModelsSettings: true,
        ModelPicker: true,
      },
    },
  })
}

describe('MoreSettings backend controls', () => {
  it('shows model management to local users and admins, and follows pane activity', async () => {
    const wrapper = mountSettings()
    const models = wrapper.findComponent({ name: 'LocalModelsSettings' })
    expect(models.exists()).toBe(true)
    expect(models.props('active')).toBe(false)
    await wrapper.setProps({ active: true })
    expect(models.props('active')).toBe(true)
    wrapper.unmount()
    mocks.restricted = true
    const restricted = mountSettings()
    expect(restricted.findComponent({ name: 'LocalModelsSettings' }).exists()).toBe(false)
    restricted.unmount()
  })
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.restricted = false
    mocks.settings.fontCatalog = []
    mocks.settings.promptCatalog = []
    mocks.settings.hydrateResourceCatalogs.mockImplementation((fonts, prompts) => {
      mocks.settings.fontCatalog = fonts
      mocks.settings.promptCatalog = prompts
    })
    mocks.settings.upsertFont.mockImplementation((font) => {
      mocks.settings.fontCatalog = [
        ...mocks.settings.fontCatalog.filter(item => item.id !== font.id),
        font,
      ]
    })
    mocks.listFonts.mockResolvedValue([{
      isDefault: false,
      displayName: 'Test Font',
      id: 'font-1',
      scope: 'private',
    }])
    mocks.uploadFont.mockResolvedValue({
      id: 'font-1',
      scope: 'private',
      displayName: 'custom',
      isDefault: false,
    })
    mocks.cleanTemp.mockResolvedValue({ recovered: 2 })
  })

  it('uses the shared model picker for the saved upscale model', () => {
    const wrapper = mountSettings()
    const picker = wrapper.getComponent(ModelPicker)
    expect(picker.props('localProvider')).toBe('waifu2x_art_scan')
    expect(picker.props('localModelKeys')).toEqual({ waifu2x_art_scan: 'waifu2x_art_scan' })
    expect(picker.props('localOptions')).toEqual([
      { value: 'waifu2x_art_scan', label: 'Waifu2x SwinUNet Art/Scan' },
    ])
  })

  it('uploads fonts through the v2 backend asset endpoint', async () => {
    const wrapper = mountSettings()
    const file = new File(['font'], 'custom.ttf', { type: 'font/ttf' })

    wrapper.getComponent(UiFileInput).vm.$emit('files-change', [file])
    await flushPromises()

    expect(mocks.uploadFont).toHaveBeenCalledWith(file)
    expect(mocks.settings.fontCatalog).toContainEqual({
      id: 'font-1',
      scope: 'private',
      displayName: 'custom',
      isDefault: false,
    })
    expect(mocks.listFonts).not.toHaveBeenCalled()
    expect(mocks.toast.success).toHaveBeenCalledWith('字体 "custom.ttf" 上传成功')
  })

  it('rejects unsupported font extensions before upload', async () => {
    const wrapper = mountSettings()

    wrapper.getComponent(UiFileInput).vm.$emit(
      'files-change',
      [new File(['bad'], 'font.exe')],
    )
    await flushPromises()

    expect(mocks.uploadFont).not.toHaveBeenCalled()
    expect(mocks.toast.error).toHaveBeenCalled()
  })

  it('does not start an upload while the shared font catalog is refreshing', async () => {
    const fonts = deferred<Array<Record<string, unknown>>>()
    mocks.listFonts.mockReturnValueOnce(fonts.promise)
    const wrapper = mountSettings()

    const refreshButton = wrapper.findAll('button').find(
      candidate => candidate.text() === '刷新字体列表',
    )
    await refreshButton?.trigger('click')

    const fileInput = wrapper.getComponent(UiFileInput)
    const uploadButton = wrapper.get('[data-testid="font-upload-trigger"]')
    expect(fileInput.props('disabled')).toBe(true)
    expect(uploadButton.attributes('disabled')).toBeDefined()

    fileInput.vm.$emit('files-change', [
      new File(['font'], 'overlap.ttf', { type: 'font/ttf' }),
    ])
    await flushPromises()
    expect(mocks.uploadFont).not.toHaveBeenCalled()

    fonts.resolve([])
    await flushPromises()
  })

  it('runs maintenance through v2 backend endpoints', async () => {
    const wrapper = mountSettings()
    const button = wrapper.findAll('button').find(candidate => candidate.text() === '检查并修复')
    await button?.trigger('click')
    await flushPromises()

    expect(mocks.cleanTemp).toHaveBeenCalled()
    expect(mocks.toast.success).toHaveBeenCalledWith('已处理 2 个临时文件记录')
  })

  it('updates the preserve-filename preference directly', async () => {
    const wrapper = mountSettings()
    const checkbox = wrapper.findAll('input[type="checkbox"]').find(input => (
      input.element.parentElement?.textContent?.includes('保持原文件名')
    ))

    await checkbox?.setValue(true)

    expect(mocks.settings.exportPreferences.preserveOriginalFilenames).toBe(true)
  })

  it('keeps AI line breaks opt-in and changes only that preference', async () => {
    const wrapper = mountSettings()
    const checkbox = wrapper.findAll<HTMLInputElement>('input[type="checkbox"]').find(input =>
      input.element.parentElement?.textContent?.includes('AI 自动断句')
    )!
    expect(checkbox.element.checked).toBe(false)
    await checkbox.setValue(true)
    expect(mocks.settings.setAiLineBreaks).toHaveBeenCalledWith(true)
    expect(mocks.settings.setCompressVisionImages).not.toHaveBeenCalled()
  })

  it('updates vision image compression through the settings store', async () => {
    const wrapper = mountSettings()
    const checkbox = wrapper.findAll('input[type="checkbox"]').find(input => (
      input.element.parentElement?.textContent?.includes('压缩发送给视觉模型的图片')
    ))

    await checkbox?.setValue(false)

    expect(mocks.settings.setCompressVisionImages).toHaveBeenCalledWith(false)
  })

  it('does not expose browser PDF processing or optional auto-save controls', () => {
    const wrapper = mountSettings()

    expect(wrapper.text()).not.toContain('PDF 处理方式')
    expect(wrapper.text()).not.toContain('自动保存')
  })
})
