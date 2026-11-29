import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { createPinia, setActivePinia } from 'pinia'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { defineComponent, h } from 'vue'

const {
  checkWebImportSupportMock,
  commitWebImportDraftMock,
  createWebImportDraftMock,
  fetchModelsMock,
  getTranslationBootstrapMock,
  getWebImportDraftMock,
  listWebImportDraftPagesMock,
  updateWebImportSelectionMock,
  testFirecrawlConnectionMock,
  testAgentConnectionMock,
  confirmProductActionMock,
  jobEventsMock,
} = vi.hoisted(() => ({
  checkWebImportSupportMock: vi.fn(),
  commitWebImportDraftMock: vi.fn(),
  createWebImportDraftMock: vi.fn(),
  fetchModelsMock: vi.fn(),
  getTranslationBootstrapMock: vi.fn(),
  getWebImportDraftMock: vi.fn(),
  listWebImportDraftPagesMock: vi.fn(),
  updateWebImportSelectionMock: vi.fn(),
  testFirecrawlConnectionMock: vi.fn(),
  testAgentConnectionMock: vi.fn(),
  confirmProductActionMock: vi.fn(),
  jobEventsMock: vi.fn(),
}))

vi.mock('@/api/v2/webImport', () => ({
  checkWebImportSupport: checkWebImportSupportMock,
  commitWebImportDraft: commitWebImportDraftMock,
  createWebImportDraft: createWebImportDraftMock,
  getWebImportDraft: getWebImportDraftMock,
  listWebImportDraftPages: listWebImportDraftPagesMock,
  testFirecrawlConnection: testFirecrawlConnectionMock,
  testAgentConnection: testAgentConnectionMock,
  updateWebImportSelection: updateWebImportSelectionMock,
}))

vi.mock('@/api/v2/content', () => ({
  getTranslationBootstrap: getTranslationBootstrapMock,
}))

vi.mock('@/api/v2/jobs', async importOriginal => {
  const actual = await importOriginal<typeof import('@/api/v2/jobs')>()
  return {
    ...actual,
    jobsApi: {
      ...actual.jobsApi,
      events: jobEventsMock,
    },
  }
})

vi.mock('vue-router', () => ({
  useRoute: () => ({ query: {} }),
}))

vi.mock('@/api/v2/diagnostics', () => {
  return {
    fetchModels: fetchModelsMock,
  }
})

vi.mock('@/composables/useProductConfirm', () => ({
  confirmProductAction: confirmProductActionMock,
}))

vi.mock('@/components/common/BaseModal.vue', () => ({
  default: defineComponent({
    props: ['modelValue', 'frameVariant', 'dividerVariant'],
    emits: ['close'],
    setup(props, { emit, slots }) {
      return () =>
        h(
          'div',
          {
            'data-frame': props.frameVariant,
            'data-divider': props.dividerVariant,
          },
          [
            h(
              'button',
              { type: 'button', class: 'modal-close', onClick: () => emit('close') },
              '关闭'
            ),
            h('div', { class: 'modal-default-slot' }, slots.default ? slots.default() : []),
            h('div', { class: 'modal-footer-slot' }, slots.footer ? slots.footer() : []),
          ]
        )
    },
  }),
}))

import WebImportModal from '@/components/translate/WebImportModal.vue'
import ProductCollapsibleSection from '@/components/product/ProductCollapsibleSection.vue'
import UiModelPicker from '@/components/ui/UiModelPicker.vue'
import UiCombobox from '@/components/ui/UiCombobox.vue'
import { useWebImportStore } from '@/stores/webImportStore'

function createDeferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(resolver => {
    resolve = resolver
  })
  return { promise, resolve }
}

function mountedComboboxOptionValues(wrapper: ReturnType<typeof mount>) {
  return wrapper
    .findAllComponents(UiCombobox)
    .flatMap(combobox =>
      (combobox.props('options') || []).map((option: { value: string | number }) =>
        String(option.value)
      )
    )
}

async function openWebImportSettings(wrapper: ReturnType<typeof mount>): Promise<void> {
  await wrapper.getComponent(ProductCollapsibleSection).get('button').trigger('click')
}

describe('WebImportModal', () => {
  enableAutoUnmount(afterEach)

  beforeEach(() => {
    setActivePinia(createPinia())
    localStorage.clear()

    checkWebImportSupportMock.mockReset()
    commitWebImportDraftMock.mockReset()
    createWebImportDraftMock.mockReset()
    fetchModelsMock.mockReset()
    getTranslationBootstrapMock.mockReset()
    getWebImportDraftMock.mockReset()
    listWebImportDraftPagesMock.mockReset()
    updateWebImportSelectionMock.mockReset()
    testFirecrawlConnectionMock.mockReset()
    testAgentConnectionMock.mockReset()
    confirmProductActionMock.mockReset()
    jobEventsMock.mockReset()

    checkWebImportSupportMock.mockResolvedValue({
      galleryDlAvailable: true,
      galleryDlSupported: false,
    })
    getTranslationBootstrapMock.mockResolvedValue({
      activeWebImportDraft: null,
      chapter: { id: 'chapter-1' },
    })
    createWebImportDraftMock.mockResolvedValue({
      draftId: 'draft-1',
      status: 'queued',
      batchId: 'batch-1',
      jobIds: ['job-1'],
    })
    getWebImportDraftMock.mockResolvedValue({
      id: 'draft-1',
      sourceUrl: 'https://example.com/chapter-1',
      status: 'ready',
      revision: 1,
      autoImport: false,
      candidateCount: 1,
      selectedCount: 1,
      failedCount: 0,
      requestedEngine: 'auto',
      actualEngine: 'ai-agent',
      jobs: [{ id: 'job-1', kind: 'web_extract', status: 'completed' }],
    })
    listWebImportDraftPagesMock.mockResolvedValue({
      items: [
        {
          id: 'draft-page-1',
          selected: true,
          error: null,
          thumbnailUrl: '/api/v2/assets/thumb-1',
          sourceMediaUrl: '/api/v2/assets/media-1',
        },
      ],
      nextCursor: null,
    })
    updateWebImportSelectionMock.mockResolvedValue({ revision: 2 })
    commitWebImportDraftMock.mockResolvedValue({
      status: 'queued',
      batchId: 'batch-2',
      jobIds: ['job-2'],
    })
    fetchModelsMock.mockResolvedValue({
      models: [
        { id: 'gpt-4o-mini', name: 'gpt-4o-mini' },
        { id: 'gpt-4.1-mini', name: 'gpt-4.1-mini' },
      ],
    })
    confirmProductActionMock.mockResolvedValue(true)
    jobEventsMock.mockResolvedValue({ items: [] })

    vi.spyOn(window, 'alert').mockImplementation(() => undefined)
    vi.spyOn(window, 'confirm').mockImplementation(() => true)
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('does not duplicate an auto-commit already started by the backend', async () => {
    const webImportStore = useWebImportStore()
    webImportStore.modalVisible = true
    webImportStore.settings.ui.autoImport = true
    webImportStore.draftSettings.ui.autoImport = true
    getWebImportDraftMock.mockResolvedValueOnce({
      id: 'draft-1',
      sourceUrl: 'https://example.com/chapter-1',
      status: 'committing',
      revision: 2,
      autoImport: true,
      candidateCount: 1,
      selectedCount: 1,
      failedCount: 0,
      requestedEngine: 'auto',
      actualEngine: 'ai-agent',
      jobs: [
        { id: 'job-1', kind: 'web_extract', status: 'running' },
        { id: 'job-2', kind: 'web_import_commit', status: 'queued' },
      ],
    })

    const wrapper = mount(WebImportModal)

    await wrapper.get('#webImportSourceUrl').setValue('https://example.com/chapter-1')
    await wrapper.get('form[aria-label="网页导入提取"]').trigger('submit')
    await flushPromises()

    expect(updateWebImportSelectionMock).not.toHaveBeenCalled()
    expect(commitWebImportDraftMock).not.toHaveBeenCalled()
    expect(wrapper.emitted('commitAccepted')).toBeUndefined()
    expect(webImportStore.status).toBe('downloading')
  })

  it('fetches available models for the selected agent provider', async () => {
    const webImportStore = useWebImportStore()
    webImportStore.modalVisible = true
    webImportStore.draftSettings.agent.apiKey = 'test-key'
    webImportStore.draftSettings.agent.provider = 'ollama'

    const wrapper = mount(WebImportModal)
    await openWebImportSettings(wrapper)

    const fetchButton = wrapper.findAll('button').find(button => button.text().includes('获取模型'))
    expect(fetchButton).toBeTruthy()

    await fetchButton!.trigger('click')
    await flushPromises()

    expect(fetchModelsMock).toHaveBeenCalledWith('ollama', 'test-key', '', 'web_import_agent')

    const modelCombobox = wrapper.getComponent(UiModelPicker)
    expect(modelCombobox.props('options')).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ label: 'gpt-4o-mini', value: 'gpt-4o-mini' }),
      ])
    )
  })

  it('ignores stale model responses after the agent provider changes', async () => {
    const webImportStore = useWebImportStore()
    webImportStore.modalVisible = true
    webImportStore.draftSettings.agent.apiKey = 'test-key'
    webImportStore.draftSettings.agent.provider = 'ollama'

    const pendingModels = createDeferred<{ models: Array<{ id: string; name: string }> }>()
    fetchModelsMock.mockReset()
    fetchModelsMock.mockReturnValueOnce(pendingModels.promise)

    const wrapper = mount(WebImportModal)
    await openWebImportSettings(wrapper)

    const fetchButton = wrapper.findAll('button').find(button => button.text().includes('获取模型'))
    expect(fetchButton).toBeTruthy()

    await fetchButton!.trigger('click')
    expect(fetchModelsMock).toHaveBeenCalledWith('ollama', 'test-key', '', 'web_import_agent')

    webImportStore.draftSettings.agent.provider = 'deepseek'
    await flushPromises()

    pendingModels.resolve({
      models: [{ id: 'stale-web-import-model', name: 'Stale WebImport Model' }],
    })
    await flushPromises()

    expect(mountedComboboxOptionValues(wrapper)).not.toContain('stale-web-import-model')
  })

  it('uses the product confirmation workflow before closing during processing', async () => {
    const webImportStore = useWebImportStore()
    webImportStore.modalVisible = true
    webImportStore.setStatus('extracting')
    confirmProductActionMock.mockResolvedValueOnce(false)

    const wrapper = mount(WebImportModal)

    await wrapper.get('.modal-close').trigger('click')
    await flushPromises()

    expect(confirmProductActionMock).toHaveBeenCalledWith({
      title: '关闭网页导入',
      message: '后端任务会继续运行。确定关闭此窗口吗？',
      confirmText: '关闭',
      cancelText: '继续查看',
    })
    expect(window.confirm).not.toHaveBeenCalled()
    expect(webImportStore.modalVisible).toBe(true)
    expect(webImportStore.status).toBe('extracting')

    confirmProductActionMock.mockResolvedValueOnce(true)
    await wrapper.get('.modal-close').trigger('click')
    await flushPromises()

    expect(webImportStore.modalVisible).toBe(false)
    expect(webImportStore.status).toBe('idle')
  })

  it('closes immediately after the backend has accepted an extraction task', async () => {
    const webImportStore = useWebImportStore()
    webImportStore.modalVisible = true
    webImportStore.settings.ui.autoImport = false
    webImportStore.draftSettings.ui.autoImport = false
    const pendingDraft = createDeferred<{
      id: string
      sourceUrl: string
      status: string
      revision: number
      autoImport: boolean
      candidateCount: number
      selectedCount: number
      failedCount: number
      requestedEngine: string
      actualEngine: string
      jobs: Array<{ id: string; kind: string; status: string }>
    }>()
    getWebImportDraftMock.mockReset()
    getWebImportDraftMock.mockReturnValueOnce(pendingDraft.promise)

    const wrapper = mount(WebImportModal)
    await wrapper.get('#webImportSourceUrl').setValue('https://example.com/chapter-1')
    await wrapper.get('form[aria-label="网页导入提取"]').trigger('submit')
    await flushPromises()

    expect(createWebImportDraftMock).toHaveBeenCalled()
    expect(webImportStore.status).toBe('extracting')

    await wrapper.get('.modal-close').trigger('click')
    await flushPromises()

    expect(confirmProductActionMock).not.toHaveBeenCalled()
    expect(webImportStore.modalVisible).toBe(false)
    expect(webImportStore.status).toBe('idle')

    pendingDraft.resolve({
      id: 'draft-1',
      sourceUrl: 'https://example.com/chapter-1',
      status: 'ready',
      revision: 1,
      autoImport: false,
      candidateCount: 0,
      selectedCount: 0,
      failedCount: 0,
      requestedEngine: 'auto',
      actualEngine: 'ai-agent',
      jobs: [{ id: 'job-1', kind: 'web_extract', status: 'completed' }],
    })
    await flushPromises()

    expect(webImportStore.modalVisible).toBe(false)
    expect(webImportStore.status).toBe('idle')
    expect(webImportStore.extractResult).toBeNull()
  })

  it('recovers a cancelled backend draft without locking the import form', async () => {
    const webImportStore = useWebImportStore()
    getTranslationBootstrapMock.mockResolvedValueOnce({
      activeWebImportDraft: {
        id: 'cancelled-draft',
        status: 'extracting',
        revision: 1,
        expiresAt: '2030-01-01T00:00:00Z',
      },
      chapter: { id: 'chapter-1' },
    })
    getWebImportDraftMock.mockResolvedValueOnce({
      id: 'cancelled-draft',
      sourceUrl: 'https://example.com/cancelled',
      status: 'cancelled',
      revision: 2,
      autoImport: false,
      candidateCount: 0,
      selectedCount: 0,
      failedCount: 0,
      requestedEngine: 'ai-agent',
      actualEngine: null,
      jobs: [{ id: 'job-1', kind: 'web_extract', status: 'cancelled' }],
    })
    jobEventsMock.mockResolvedValueOnce({
      items: [
        {
          eventId: 12,
          jobId: 'job-1',
          type: 'web_import_agent_log',
          payload: {
            timestamp: '12:00:00',
            type: 'thinking',
            message: 'Agent 正在分析页面',
          },
          createdAt: '2030-01-01T00:00:00Z',
        },
      ],
    })

    const wrapper = mount(WebImportModal)
    webImportStore.modalVisible = true
    await flushPromises()

    expect(webImportStore.status).toBe('error')
    expect(webImportStore.error).toContain('已取消')
    expect(webImportStore.logs).toContainEqual({
      timestamp: '12:00:00',
      type: 'thinking',
      message: 'Agent 正在分析页面',
    })
    const input = wrapper.get('#webImportSourceUrl')
    expect(input.attributes('disabled')).toBeUndefined()
    await input.setValue('https://example.com/new-chapter')
    expect(wrapper.get('.web-import-extract-bar__submit').attributes('disabled')).toBeUndefined()
  })

  it('keeps modal shell visuals on typed BaseModal variants instead of a global style entry', () => {
    const webImportStore = useWebImportStore()
    webImportStore.modalVisible = true

    const wrapper = mount(WebImportModal)
    const modal = wrapper.get('[data-frame]')
    expect(modal.attributes('data-frame')).toBe('floating')
    expect(modal.attributes('data-divider')).toBe('soft')

    const source = readFileSync(
      resolve(process.cwd(), 'src/components/translate/WebImportModal.vue'),
      'utf8'
    )
    expect(source).toContain('class="web-import-modal__body"')
    expect(source).not.toContain('web-import-modal-body')
    expect(source).not.toContain('WebImportModal.global.styles.css')
    expect(source).not.toContain('box-shadow=')
    expect(source).not.toContain('footer-border=')
    expect(source).not.toContain('footer-gap=')
  })
})
