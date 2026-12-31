import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { defineComponent, h } from 'vue'
import BaseModal from '@/components/common/BaseModal.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductSegmentedTabs from '@/components/product/ProductSegmentedTabs.vue'

const {
  loadFromBackendMock,
  saveToBackendMock,
  settingsStoreState,
  translationSettingsSetupMock,
  runtimeStoreState,
} =
  vi.hoisted(() => ({
    loadFromBackendMock: vi.fn(),
    saveToBackendMock: vi.fn(),
    translationSettingsSetupMock: vi.fn(),
    settingsStoreState: {
      settings: {
        textStyle: {
          fontSize: 16,
        },
      },
      textStyleDefaults: {
        fontSize: 16,
      },
      providerConfigs: {},
      fontMatchingProvider: 'valen',
      fontMatchingOcrEngine: 'none',
      fontMatchingPreferredFontIds: [] as string[],
    },
    runtimeStoreState: {
      capabilities: { profile: 'local', features: { plugins: true } },
    },
  }))

const pluginSaveMock = vi.hoisted(() => vi.fn())
vi.mock('@/components/settings/BrowserExtensionSettings.vue', () => ({
  default: defineComponent({
    setup(_, { expose }) {
      expose({ save: pluginSaveMock })
      return () => h('div', 'Independent plugin configuration')
    },
  }),
}))

vi.mock('@/stores/settings', async () => {
  const { reactive } = await import('vue')
  settingsStoreState.settings = reactive(settingsStoreState.settings)
  settingsStoreState.textStyleDefaults = reactive(settingsStoreState.textStyleDefaults)
  settingsStoreState.providerConfigs = reactive(settingsStoreState.providerConfigs)
  const fontMatchingState = reactive({
    provider: settingsStoreState.fontMatchingProvider,
    ocrEngine: settingsStoreState.fontMatchingOcrEngine,
    preferredFontIds: settingsStoreState.fontMatchingPreferredFontIds,
  })
  Object.defineProperties(settingsStoreState, {
    fontMatchingProvider: {
      get: () => fontMatchingState.provider,
      set: (value: string) => { fontMatchingState.provider = value },
    },
    fontMatchingOcrEngine: {
      get: () => fontMatchingState.ocrEngine,
      set: (value: string) => { fontMatchingState.ocrEngine = value },
    },
    fontMatchingPreferredFontIds: {
      get: () => fontMatchingState.preferredFontIds,
      set: (value: string[]) => { fontMatchingState.preferredFontIds = value },
    },
  })
  return {
    useSettingsStore: () => ({
      backendError: null,
      isBackendReady: true,
      settings: settingsStoreState.settings,
      textStyleDefaults: settingsStoreState.textStyleDefaults,
      providerConfigs: settingsStoreState.providerConfigs,
      get fontMatchingProvider() { return fontMatchingState.provider },
      get fontMatchingOcrEngine() { return fontMatchingState.ocrEngine },
      get fontMatchingPreferredFontIds() { return fontMatchingState.preferredFontIds },
      loadFromBackend: loadFromBackendMock,
      saveToBackend: saveToBackendMock,
    }),
  }
})

vi.mock('@/stores/runtimeStore', () => ({
  useRuntimeStore: () => runtimeStoreState,
}))

vi.mock('@/stores/authStore', () => ({ useAuthStore: () => ({ isAdmin: true }) }))

vi.mock('@/utils/toast', () => ({
  showToast: vi.fn(),
}))

vi.mock('@/components/common/BaseModal.vue', () => ({
  default: defineComponent({
    props: [
      'modelValue',
      'mobilePresentation',
      'headerVariant',
      'showCloseButton',
      'closeOnOverlay',
      'closeOnEsc',
    ],
    emits: ['update:modelValue', 'close'],
    setup(props, { slots }) {
      return () =>
        h(
          'div',
          {
            'data-header-variant': props.headerVariant,
            'data-mobile-presentation': props.mobilePresentation,
            'data-show-close-button': String(props.showCloseButton),
            'data-close-on-overlay': String(props.closeOnOverlay),
            'data-close-on-esc': String(props.closeOnEsc),
          },
          [
            h('div', { class: 'modal-body-stub' }, slots.default ? slots.default() : []),
            h('div', { class: 'modal-footer-stub' }, slots.footer ? slots.footer() : []),
          ]
        )
    },
  }),
}))

vi.mock('@/components/settings/OcrSettings.vue', () => ({
  default: defineComponent({
    name: 'OcrSettings',
    setup: () => () => h('div', 'OcrSettings stub'),
  }),
}))
vi.mock('@/components/settings/TranslationSettings.vue', () => ({
  default: defineComponent({
    name: 'TranslationSettings',
    setup: () => {
      translationSettingsSetupMock()
      return () => h('div', 'TranslationSettings stub')
    },
  }),
}))
vi.mock('@/components/settings/DetectionSettings.vue', () => ({
  default: defineComponent({
    name: 'DetectionSettings',
    setup: () => () => h('div', 'DetectionSettings stub'),
  }),
}))
vi.mock('@/components/settings/HqTranslationSettings.vue', () => ({
  default: defineComponent({
    name: 'HqTranslationSettings',
    setup: () => () => h('div', 'HqTranslationSettings stub'),
  }),
}))
vi.mock('@/components/settings/ProofreadingSettings.vue', () => ({
  default: defineComponent({
    name: 'ProofreadingSettings',
    setup: () => () => h('div', 'ProofreadingSettings stub'),
  }),
}))
vi.mock('@/components/settings/PromptLibrary.vue', () => ({
  default: defineComponent({
    name: 'PromptLibrary',
    setup: () => () => h('div', 'PromptLibrary stub'),
  }),
}))
vi.mock('@/components/settings/PluginManager.vue', () => ({
  default: defineComponent({
    name: 'PluginManager',
    setup: () => () => h('div', 'PluginManager stub'),
  }),
}))
vi.mock('@/components/settings/MoreSettings.vue', () => ({
  default: defineComponent({
    name: 'MoreSettings',
    props: ['active'],
    setup: () => () => h('div', 'MoreSettings stub'),
  }),
}))
vi.mock('@/components/settings/TextStyleDefaultsSettings.vue', () => ({
  default: defineComponent({
    name: 'TextStyleDefaultsSettings',
    setup: () => () => h('div', 'TextStyleDefaultsSettings stub'),
  }),
}))

import SettingsModal from '@/components/settings/SettingsModal.vue'

enableAutoUnmount(afterEach)

describe('SettingsModal', () => {
  it('places model management under More and deactivates it when leaving', async () => {
    const wrapper = mount(SettingsModal, { props: { modelValue: true } })
    await flushPromises()
    const tabs = () => wrapper.findAll('[role="tab"]')
    expect(tabs().map(tab => tab.text())).not.toContain('模型管理')
    await tabs().find(tab => tab.text() === '更多')!.trigger('click')
    const more = wrapper.findComponent({ name: 'MoreSettings' })
    expect(more.props('active')).toBe(true)
    await tabs().find(tab => tab.text() === 'OCR识别')!.trigger('click')
    expect(more.props('active')).toBe(false)
    await tabs().find(tab => tab.text() === '更多')!.trigger('click')
    await wrapper.setProps({ modelValue: false })
    await flushPromises()
    expect(wrapper.findComponent({ name: 'MoreSettings' }).exists()).toBe(false)
  })
  beforeEach(() => {
    loadFromBackendMock.mockReset()
    loadFromBackendMock.mockResolvedValue(true)
    saveToBackendMock.mockReset()
    saveToBackendMock.mockResolvedValue(true)
    translationSettingsSetupMock.mockReset()
    runtimeStoreState.capabilities.profile = 'local'
    settingsStoreState.settings.textStyle.fontSize = 16
    settingsStoreState.textStyleDefaults.fontSize = 16
    settingsStoreState.fontMatchingProvider = 'valen'
    settingsStoreState.fontMatchingOcrEngine = 'none'
    settingsStoreState.fontMatchingPreferredFontIds = []
  })

  it('automatically saves a settings change without a save button', async () => {
    vi.useFakeTimers()
    try {
      const wrapper = mount(SettingsModal, {
        props: {
          modelValue: true,
        },
      })
      await flushPromises()
      settingsStoreState.textStyleDefaults.fontSize = 18
      await wrapper.vm.$nextTick()

      expect(wrapper.findAll('button').some(button => button.text().includes('保存设置'))).toBe(
        false
      )
      expect(wrapper.text()).toContain('等待保存…')

      await vi.advanceTimersByTimeAsync(450)
      await flushPromises()

      expect(saveToBackendMock).toHaveBeenCalledTimes(1)
      expect(wrapper.text()).toContain('已保存')
    } finally {
      vi.useRealTimers()
    }
  })

  it('auto-saves when fontMatchingPreferredFontIds changes', async () => {
    vi.useFakeTimers()
    try {
      const wrapper = mount(SettingsModal, {
        props: { modelValue: true },
      })
      await flushPromises()
      settingsStoreState.fontMatchingPreferredFontIds = ['font-hei-1']
      await wrapper.vm.$nextTick()
      await vi.advanceTimersByTimeAsync(450)
      await flushPromises()
      expect(saveToBackendMock).toHaveBeenCalledTimes(1)
      expect(wrapper.text()).toContain('已保存')
    } finally {
      vi.useRealTimers()
    }
  })

  it('keeps every close path disabled while the save transaction is pending', async () => {
    vi.useFakeTimers()
    let resolveSave!: (value: boolean) => void
    saveToBackendMock.mockReturnValueOnce(
      new Promise<boolean>(resolve => {
        resolveSave = resolve
      })
    )
    const wrapper = mount(SettingsModal, {
      props: { modelValue: true },
    })
    await flushPromises()
    settingsStoreState.settings.textStyle.fontSize = 18
    await wrapper.vm.$nextTick()
    await vi.advanceTimersByTimeAsync(450)
    await wrapper.vm.$nextTick()

    const buttons = wrapper.findAll('button')
    const doneButton = buttons.find(button => button.text() === '完成')
    expect(doneButton).toBeTruthy()

    expect(saveToBackendMock).toHaveBeenCalledOnce()
    expect(doneButton!.attributes('disabled')).toBeDefined()
    const modal = wrapper.get('[data-close-on-overlay]')
    expect(modal.attributes('data-show-close-button')).toBe('false')
    expect(modal.attributes('data-close-on-overlay')).toBe('false')
    expect(modal.attributes('data-close-on-esc')).toBe('false')
    await doneButton!.trigger('click')
    expect(wrapper.emitted('update:modelValue')).toBeUndefined()

    resolveSave(true)
    await flushPromises()
    await doneButton!.trigger('click')
    await flushPromises()
    expect(wrapper.emitted('update:modelValue')).toEqual([[false]])
    vi.useRealTimers()
  })

  it('leaves the modal usable when automatic persistence rejects unexpectedly', async () => {
    vi.useFakeTimers()
    try {
      saveToBackendMock.mockRejectedValueOnce(new Error('写入失败'))
      const wrapper = mount(SettingsModal, {
        props: { modelValue: true },
      })
      await flushPromises()

      settingsStoreState.settings.textStyle.fontSize = 19
      await wrapper.vm.$nextTick()
      await vi.advanceTimersByTimeAsync(450)
      await flushPromises()

      const doneButton = wrapper.findAll('button').find(button => button.text() === '完成')
      expect(doneButton?.attributes('disabled')).toBeUndefined()
      expect(wrapper.text()).toContain('保存失败，修改尚未保存')
    } finally {
      vi.useRealTimers()
    }
  })

  it('keeps editing enabled and submits newer changes after a pending automatic save', async () => {
    vi.useFakeTimers()
    try {
      let finish!: (saved: boolean) => void
      const pending = new Promise<boolean>(resolve => { finish = resolve })
      const submitted: number[] = []
      saveToBackendMock.mockImplementation(() => {
        submitted.push(settingsStoreState.settings.textStyle.fontSize)
        return submitted.length === 1 ? pending : Promise.resolve(true)
      })
      const wrapper = mount(SettingsModal, { props: { modelValue: true } })
      await flushPromises()
      settingsStoreState.settings.textStyle.fontSize = 18
      await vi.advanceTimersByTimeAsync(450)
      expect((wrapper.get('fieldset').element as HTMLFieldSetElement).disabled).toBe(false)
      settingsStoreState.settings.textStyle.fontSize = 19
      finish(true)
      await flushPromises()
      expect(submitted).toEqual([18, 19])
      expect(settingsStoreState.settings.textStyle.fontSize).toBe(19)
    } finally {
      vi.useRealTimers()
    }
  })

  it('keeps the dialog open until chapter work state also saves, including a retry', async () => {
    const beforeClose = vi.fn().mockResolvedValueOnce(false).mockResolvedValueOnce(true)
    const wrapper = mount(SettingsModal, {
      props: { modelValue: true, beforeClose },
    })
    await flushPromises()
    const done = wrapper.findAll('button').find(button => button.text() === '完成')!
    await done.trigger('click')
    await flushPromises()
    expect(wrapper.emitted('update:modelValue')).toBeUndefined()
    expect(wrapper.text()).toContain('保存失败')
    await done.trigger('click')
    await flushPromises()
    expect(beforeClose).toHaveBeenCalledTimes(2)
    expect(wrapper.emitted('update:modelValue')).toEqual([[false]])
  })

  it('disables closing while chapter work state is still being saved', async () => {
    let finish!: (value: boolean) => void
    const beforeClose = vi.fn(() => new Promise<boolean>(resolve => { finish = resolve }))
    const wrapper = mount(SettingsModal, {
      props: { modelValue: true, beforeClose },
    })
    await flushPromises()
    const done = wrapper.findAll('button').find(button => button.text() === '完成')!
    await done.trigger('click')
    await flushPromises()
    expect(done.attributes('disabled')).toBeDefined()
    expect(wrapper.emitted('update:modelValue')).toBeUndefined()
    finish(true)
    await flushPromises()
    expect(wrapper.emitted('update:modelValue')).toEqual([[false]])
  })

  it('does not render glossary and non-translate tabs', () => {
    const wrapper = mount(SettingsModal, {
      props: {
        modelValue: true,
      },
    })

    const tabTexts = wrapper.findAll('[role="tab"]').map(tab => tab.text())
    expect(tabTexts).not.toContain('术语表')
    expect(tabTexts).not.toContain('禁翻表')
    expect(wrapper.find('.settings-tabs').exists()).toBe(false)
    expect(wrapper.find('.product-segmented-tabs').exists()).toBe(true)
  })

  it('only exposes Browser DOM Agent settings in local mode', () => {
    runtimeStoreState.capabilities.profile = 'public'
    const wrapper = mount(SettingsModal, {
      props: { modelValue: true },
    })

    const tabTexts = wrapper.findAll('[role="tab"]').map(tab => tab.text())
    expect(tabTexts).not.toContain('网页漫画')
  })

  it('uses BaseModal mobile presentation instead of a single-use global stylesheet', () => {
    const wrapper = mount(SettingsModal, {
      props: {
        modelValue: true,
      },
    })

    expect(wrapper.get('[data-mobile-presentation]').attributes('data-mobile-presentation')).toBe(
      'fullscreen'
    )

    const source = readFileSync(
      resolve(process.cwd(), 'src/components/settings/SettingsModal.vue'),
      'utf8'
    )
    expect(source).not.toContain('SettingsModal.global.styles.css')
  })

  it('uses a typed BaseModal brand header variant instead of raw header visual props', () => {
    const wrapper = mount(SettingsModal, {
      props: {
        modelValue: true,
      },
    })

    expect(wrapper.get('[data-header-variant]').attributes('data-header-variant')).toBe('brand')

    const source = readFileSync(
      resolve(process.cwd(), 'src/components/settings/SettingsModal.vue'),
      'utf8'
    )
    expect(source).toContain('header-variant="brand"')
    expect(source).not.toMatch(/header-(background|color)=/)
    expect(source).not.toMatch(/title-(color|font-size)=/)
    expect(source).not.toMatch(/close-(color|font-size|hover-color|hover-background)=/)
  })

  it('uses the product underline tab appearance for modal navigation', () => {
    const wrapper = mount(SettingsModal, {
      props: {
        modelValue: true,
      },
    })

    expect(wrapper.getComponent(ProductSegmentedTabs).props('appearance')).toBe('underline')

    const source = readFileSync(
      resolve(process.cwd(), 'src/components/settings/SettingsModal.vue'),
      'utf8'
    )
    expect(source).toContain('appearance="underline"')
  })

  it('does not keep a hard-coded active pane class from the old local tab shell', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/settings/SettingsModal.vue'),
      'utf8'
    )

    expect(source).not.toContain('class="settings-tab-pane active"')
    expect(source).not.toContain('.settings-tab-pane.active')
    expect(source).not.toContain('@keyframes settingsModalFadeIn')
  })

  it('keeps settings modal shell hooks under the modal owner contract', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/settings/SettingsModal.vue'),
      'utf8'
    )

    expect(source).toContain('class="settings-modal__title"')
    expect(source).toContain('class="settings-modal__tabs"')
    expect(source).toContain('class="settings-modal__tab-content"')
    expect(source).toContain('class="settings-modal__tab-pane"')

    expect(source).not.toContain('class="settings-modal-title"')
    expect(source).not.toContain('class="settings-modal-tabs"')
    expect(source).not.toContain('class="settings-tab-content"')
    expect(source).not.toContain('class="settings-tab-pane"')
    expect(source).not.toContain('.settings-modal-title')
    expect(source).not.toContain('.settings-modal-tabs')
    expect(source).not.toContain('.settings-tab-content')
    expect(source).not.toContain('.settings-tab-pane')
  })

  it('keeps global text defaults in their isolated draft and one save transaction', () => {
    const modalSource = readFileSync(
      resolve(process.cwd(), 'src/components/settings/SettingsModal.vue'),
      'utf8'
    )
    const textDefaultsSource = readFileSync(
      resolve(process.cwd(), 'src/components/settings/TextStyleDefaultsSettings.vue'),
      'utf8'
    )

    expect(modalSource).toMatch(/<TextStyleDefaultsSettings\b/)
    expect(modalSource).toContain('settingsStore.saveToBackend()')
    expect(modalSource).not.toContain('save-request-id')
    expect(modalSource).not.toContain('save-complete')
    expect(modalSource).not.toContain('textStyleDefaultsRef')
    expect(modalSource).not.toContain('TextStyleDefaultsSettingsExposed')
    expect(modalSource).not.toContain('saveDefaults()')

    expect(textDefaultsSource).toContain('settingsStore.textStyleDefaults = normalized')
    expect(textDefaultsSource).not.toContain('saveRequestId')
    expect(textDefaultsSource).not.toContain('save-complete')
    expect(textDefaultsSource).not.toContain('defineExpose')
  })

  it('does not keep the old save and cancel snapshot machinery', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/settings/SettingsModal.vue'),
      'utf8'
    )

    expect(source).toContain('useSettingsAutoSave(')
    expect(source).toContain('hasUnsavedChanges')
    expect(source).not.toContain('settingsSnapshot')
    expect(source).not.toContain('providerSnapshot')
    expect(source).not.toContain('保存设置')
  })

  it('mounts setting forms only after the latest backend load completes', async () => {
    let resolveLoad!: (value: boolean) => void
    loadFromBackendMock.mockReturnValueOnce(
      new Promise<boolean>(resolve => {
        resolveLoad = resolve
      })
    )

    const wrapper = mount(SettingsModal, {
      props: {
        initialTab: 'translate',
        modelValue: true,
      },
    })
    await flushPromises()

    expect(translationSettingsSetupMock).not.toHaveBeenCalled()
    expect(wrapper.text()).toContain('正在读取后端设置')

    resolveLoad(true)
    await flushPromises()

    expect(translationSettingsSetupMock).toHaveBeenCalledTimes(1)
    expect(wrapper.text()).toContain('TranslationSettings stub')
  })

  it('disables all settings writes while backend settings are unavailable', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/settings/SettingsModal.vue'),
      'utf8'
    )

    expect(source).toContain('title="设置加载失败"')
    expect(source).toContain(':disabled="!settingsStore.isBackendReady"')
    expect(source).toContain('settingsStore.backendError ||')
  })

  it('uses the product dialog action row for modal footer actions', () => {
    const wrapper = mount(SettingsModal, {
      props: {
        modelValue: true,
      },
    })

    const actionRow = wrapper.getComponent(ProductActionRow)
    expect(actionRow.props('variant')).toBe('dialog')
    expect(actionRow.props('ariaLabel')).toBe('设置状态')
  })
  it('saves the plugin draft on Done and keeps the dialog open on conflict', async () => {
    pluginSaveMock.mockResolvedValueOnce(false).mockResolvedValueOnce(true)
    const wrapper = mount(SettingsModal, {
      props: { modelValue: true, initialTab: 'browser-extension' },
    })
    await flushPromises()
    expect(wrapper.text()).toContain('Independent plugin configuration')
    const done = wrapper.findAll('button').find(button => button.text() === '完成')!
    await done.trigger('click')
    await flushPromises()
    expect(pluginSaveMock).toHaveBeenCalledTimes(1)
    expect(wrapper.emitted('update:modelValue')).toBeUndefined()
    await done.trigger('click')
    await flushPromises()
    expect(wrapper.emitted('update:modelValue')).toContainEqual([false])
  })

  it('retains a failed global draft across closing and retries on reopening', async () => {
    saveToBackendMock.mockResolvedValue(false)
    const wrapper = mount(SettingsModal, { props: { modelValue: true } })
    await flushPromises()
    settingsStoreState.settings.textStyle.fontSize += 1
    await flushPromises()
    await wrapper.findAll('button').find(button => button.text() === '完成')!.trigger('click')
    await flushPromises()
    await wrapper.findAll('button').find(button => button.text() === '仍然关闭')!.trigger('click')
    await wrapper.setProps({ modelValue: false })
    await flushPromises()
    const loadCount = loadFromBackendMock.mock.calls.length
    await wrapper.setProps({ modelValue: true })
    await flushPromises()
    expect(loadFromBackendMock).toHaveBeenCalledTimes(loadCount)
    saveToBackendMock.mockResolvedValue(true)
    const saveCount = saveToBackendMock.mock.calls.length
    await wrapper.findAll('button').find(button => button.text() === '完成')!.trigger('click')
    await flushPromises()
    expect(saveToBackendMock).toHaveBeenCalledTimes(saveCount + 1)
  })

  it('allows an explicit close after warning about a failed save', async () => {
    pluginSaveMock.mockReset().mockResolvedValue(false)
    const wrapper = mount(SettingsModal, { props: { modelValue: true, initialTab: 'browser-extension' } })
    await flushPromises()
    await wrapper.findAll('button').find(button => button.text() === '完成')!.trigger('click')
    await flushPromises()
    expect(wrapper.emitted('update:modelValue')).toBeUndefined()
    expect(wrapper.text()).toContain('可能丢失未保存的修改')
    await wrapper.findAll('button').find(button => button.text() === '仍然关闭')!.trigger('click')
    await flushPromises()
    expect(wrapper.emitted('update:modelValue')).toContainEqual([false])
    expect(pluginSaveMock).toHaveBeenCalledTimes(1)
  })

  it('waits for a successful plugin save before applying a modal dismiss event', async () => {
    pluginSaveMock.mockReset().mockResolvedValueOnce(false).mockResolvedValueOnce(true)
    const wrapper = mount(SettingsModal, {
      props: { modelValue: true, initialTab: 'browser-extension' },
    })
    await flushPromises()
    const modal = wrapper.getComponent(BaseModal)
    modal.vm.$emit('update:modelValue', false)
    modal.vm.$emit('close')
    await flushPromises()
    expect(modal.props('modelValue')).toBe(true)
    expect(wrapper.emitted('update:modelValue')).toBeUndefined()
    modal.vm.$emit('update:modelValue', false)
    modal.vm.$emit('close')
    await flushPromises()
    expect(wrapper.emitted('update:modelValue')).toContainEqual([false])
  })

  it('auto-saves when fontMatchingOcrEngine changes', async () => {
    const wrapper = mount(SettingsModal, { props: { modelValue: true } })
    await flushPromises()
    const before = saveToBackendMock.mock.calls.length
    settingsStoreState.fontMatchingOcrEngine = 'paddleocr_vl'
    await flushPromises()
    await wrapper.findAll('button').find(button => button.text() === '完成')!.trigger('click')
    await flushPromises()
    expect(saveToBackendMock).toHaveBeenCalledTimes(before + 1)
  })

})
