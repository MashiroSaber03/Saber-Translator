import { beforeEach, afterEach, describe, expect, it, vi } from 'vitest'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { useInsightStore } from '@/stores/insightStore'
import { useTaskCenterStore } from '@/stores/taskCenterStore'
import { jobsApi, type V2Job } from '@/api/v2/jobs'

const {
  rebuildEmbeddingsMock,
  getQAStatusMock,
  sendChatMock,
  showToastMock,
  confirmProductActionMock,
} = vi.hoisted(() => ({
  rebuildEmbeddingsMock: vi.fn(),
  getQAStatusMock: vi.fn(),
  sendChatMock: vi.fn(),
  showToastMock: vi.fn(),
  confirmProductActionMock: vi.fn(),
}))

vi.mock('@/api/insight', () => ({
  sendChat: sendChatMock,
  rebuildEmbeddings: rebuildEmbeddingsMock,
  getQAStatus: getQAStatusMock,
}))

vi.mock('@/utils/toast', () => ({
  showToast: showToastMock,
}))

vi.mock('@/composables/useProductConfirm', () => ({
  confirmProductAction: confirmProductActionMock,
}))

import QAPanel from '@/components/insight/QAPanel.vue'

enableAutoUnmount(afterEach)

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(res => {
    resolve = res
  })
  return { promise, resolve }
}

function vectorJob(overrides: Partial<V2Job> = {}): V2Job {
  return {
    jobId: 'vector-job-1',
    kind: 'vector_rebuild',
    retryOfJobId: null,
    retryMode: null,
    status: 'running',
    queueRank: 1,
    bookId: 'book-1',
    progress: {
      executionMode: 'sequential',
      jobStatus: 'running',
      totalItems: 10,
      completedItems: 3,
      failedItems: 0,
      skippedItems: 0,
      cancelledItems: 0,
      pools: [],
    },
    target: {},
    createdAt: '2026-08-23T04:00:00Z',
    ...overrides,
  }
}

describe('QAPanel vector rebuild task projection', () => {
  beforeEach(() => {
    const pinia = createPinia()
    setActivePinia(pinia)

    const insightStore = useInsightStore()
    insightStore.currentBookId = 'book-1'
    insightStore.setLoading(false)

    rebuildEmbeddingsMock.mockReset()
    getQAStatusMock.mockReset()
    getQAStatusMock.mockResolvedValue({
      available: true,
      reason: null,
    })
    sendChatMock.mockReset()
    showToastMock.mockReset()
    confirmProductActionMock.mockReset()
    confirmProductActionMock.mockResolvedValue(true)
    vi.spyOn(jobsApi, 'list').mockResolvedValue({
      items: [],
    })
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('starts once, then projects progress and completion from the global task center', async () => {
    rebuildEmbeddingsMock.mockResolvedValue('vector-job-1')
    const pinia = createPinia()
    setActivePinia(pinia)
    const insightStore = useInsightStore()
    insightStore.currentBookId = 'book-1'
    const taskCenterStore = useTaskCenterStore()
    const refreshSpy = vi.spyOn(taskCenterStore, 'refresh').mockResolvedValue(undefined)

    const wrapper = mount(QAPanel, {
      global: { plugins: [pinia] },
    })

    await wrapper.find('button[title="重建向量索引"]').trigger('click')
    await flushPromises()

    expect(confirmProductActionMock).toHaveBeenCalledWith({
      title: '重建向量索引',
      message: '确定要生成新的向量索引吗？当前索引会保留到新版本构建并发布完成。',
      confirmText: '重建',
      cancelText: '取消',
      tone: 'primary',
    })
    expect(rebuildEmbeddingsMock).toHaveBeenCalledWith('book-1')
    expect(refreshSpy).not.toHaveBeenCalled()

    taskCenterStore.queue = [vectorJob()]
    await flushPromises()
    expect(wrapper.find('button[title="重建向量索引"]').text()).toContain('重建中 (3/10)')
    expect(insightStore.isLoading).toBe(false)

    taskCenterStore.queue = []
    taskCenterStore.history = [
      vectorJob({
        status: 'completed',
        queueRank: null,
        progress: {
          executionMode: 'sequential',
          jobStatus: 'completed',
          totalItems: 10,
          completedItems: 10,
          failedItems: 0,
          skippedItems: 0,
          cancelledItems: 0,
          pools: [],
        },
      }),
    ]
    await flushPromises()

    expect(showToastMock).toHaveBeenCalledWith('向量索引重建完成', 'success', 6000)
    expect(wrapper.find('button[title="重建向量索引"]').text()).toContain('重建向量')
    expect(insightStore.isLoading).toBe(false)
  })

  it('keeps page-specific questions available when semantic search needs an index', async () => {
    getQAStatusMock.mockResolvedValue({
      available: false,
      reason: 'vector_missing',
      repairAction: 'vector_rebuild',
    })
    rebuildEmbeddingsMock.mockResolvedValue('vector-job-1')
    const pinia = createPinia()
    setActivePinia(pinia)
    const insightStore = useInsightStore()
    insightStore.currentBookId = 'book-1'
    const taskCenterStore = useTaskCenterStore()
    vi.spyOn(taskCenterStore, 'refresh').mockResolvedValue(undefined)

    const wrapper = mount(QAPanel, {
      global: { plugins: [pinia] },
    })
    await flushPromises()

    expect(getQAStatusMock).toHaveBeenCalledWith('book-1', 'precise')
    expect(wrapper.get('.qa-panel__status').text()).toContain('指定页码')
    expect(wrapper.get('.qa-panel__status').text()).toContain('重建向量')
    expect(rebuildEmbeddingsMock).not.toHaveBeenCalled()
    const input = wrapper.get('textarea[placeholder="输入你的问题..."]')
    expect(input.attributes('disabled')).toBeUndefined()
    await input.setValue('围巾在哪里？')
    await wrapper.get('.product-composer__submit').trigger('click')
    expect(sendChatMock).not.toHaveBeenCalled()
    expect((input.element as HTMLTextAreaElement).value).toBe('围巾在哪里？')
    sendChatMock.mockResolvedValue({ answer: '在门厅', mode: 'precise', citations: [] })
    await input.setValue('第 2 页的围巾在哪里？')
    await wrapper.get('.product-composer__submit').trigger('click')
    await flushPromises()
    expect(sendChatMock).toHaveBeenCalledWith('book-1', '第 2 页的围巾在哪里？', expect.anything())

    await wrapper.get('.qa-panel__status button').trigger('click')
    await flushPromises()

    expect(rebuildEmbeddingsMock).toHaveBeenCalledWith('book-1')
    expect(sendChatMock).toHaveBeenCalledTimes(1)
  })

  it('resumes an already-running rebuild from the global task snapshot on mount', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    const insightStore = useInsightStore()
    insightStore.currentBookId = 'book-1'
    const taskCenterStore = useTaskCenterStore()
    taskCenterStore.queue = [vectorJob()]

    const wrapper = mount(QAPanel, {
      global: { plugins: [pinia] },
    })
    await flushPromises()

    expect(rebuildEmbeddingsMock).not.toHaveBeenCalled()
    expect(wrapper.find('button[title="重建向量索引"]').text()).toContain('重建中 (3/10)')
    expect(insightStore.isLoading).toBe(false)
  })

  it('projects an interrupted rebuild from history and directs the user to task center', async () => {
    getQAStatusMock.mockResolvedValue({
      available: false,
      reason: 'vector_missing',
      repairAction: 'vector_rebuild',
    })
    const pinia = createPinia()
    setActivePinia(pinia)
    const insightStore = useInsightStore()
    insightStore.currentBookId = 'book-1'
    const taskCenterStore = useTaskCenterStore()
    taskCenterStore.history = [vectorJob({ status: 'interrupted', queueRank: null })]

    const wrapper = mount(QAPanel, {
      global: { plugins: [pinia] },
    })
    await flushPromises()

    expect(wrapper.find('button[title="重建向量索引"]').text()).toContain('已中断')
    await wrapper.get('.qa-panel__status button').trigger('click')
    expect(taskCenterStore.drawerOpen).toBe(true)
    expect(taskCenterStore.focusTarget).toEqual({ jobId: 'vector-job-1' })
    expect(rebuildEmbeddingsMock).not.toHaveBeenCalled()
    expect(insightStore.isLoading).toBe(false)
  })

  it('does not submit a rebuild after its confirmation owner is unmounted', async () => {
    const confirmation = deferred<boolean>()
    confirmProductActionMock.mockReturnValueOnce(confirmation.promise)
    const pinia = createPinia()
    setActivePinia(pinia)
    const insightStore = useInsightStore()
    insightStore.currentBookId = 'book-1'
    const wrapper = mount(QAPanel, {
      global: { plugins: [pinia] },
    })
    await flushPromises()

    await wrapper.find('button[title="重建向量索引"]').trigger('click')
    wrapper.unmount()
    confirmation.resolve(true)
    await flushPromises()

    expect(rebuildEmbeddingsMock).not.toHaveBeenCalled()
  })

  it('uses the available book context without prompting for a story summary', async () => {
    getQAStatusMock.mockResolvedValue({ available: true, reason: null })
    const wrapper = mount(QAPanel)
    await flushPromises()
    await wrapper.get('[role="tablist"]').findAll('[role="tab"]')[1]!.trigger('click')
    await flushPromises()
    expect(wrapper.text()).not.toContain('生成故事概要')
    expect(wrapper.find('.qa-panel__status').exists()).toBe(false)
  })

  it('drops the old rebuild projection when another book is selected', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    const insightStore = useInsightStore()
    insightStore.currentBookId = 'book-1'
    const taskCenterStore = useTaskCenterStore()
    taskCenterStore.queue = [vectorJob()]

    const wrapper = mount(QAPanel, {
      global: { plugins: [pinia] },
    })
    await flushPromises()
    expect(insightStore.isLoading).toBe(false)

    insightStore.currentBookId = 'book-2'
    await flushPromises()

    expect(wrapper.find('button[title="重建向量索引"]').text()).toContain('重建向量')
    expect(insightStore.isLoading).toBe(false)
  })

  it('contains no page-local timer or legacy task-status polling', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/insight/QAPanel.vue'),
      'utf8'
    )

    expect(source).not.toContain('setInterval(')
    expect(source).not.toContain('setTimeout(')
    expect(source).not.toContain('getRebuildEmbeddingsStatus')
    expect(source).not.toContain('taskCenterStore.refresh')
    expect(source).not.toContain('insightStore.setLoading')
    expect(source).toContain('taskCenterStore.queue')
  })
})
