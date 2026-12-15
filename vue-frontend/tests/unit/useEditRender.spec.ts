import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { defineComponent, h } from 'vue'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useBubbleStore } from '@/stores/bubbleStore'
import { useImageStore } from '@/stores/imageStore'
import { createBubbleState } from '@/utils/bubbleFactory'

const {
  registered,
  flushPageDocumentMock,
  getPageRenderStatusMock,
  queuePageDocumentSaveMock,
} = vi.hoisted(() => ({
  registered: vi.fn(() => false),
  flushPageDocumentMock: vi.fn(),
  getPageRenderStatusMock: vi.fn(),
  queuePageDocumentSaveMock: vi.fn(),
}))

vi.mock('@/api/v2/content', () => ({
  getPageRenderStatus: getPageRenderStatusMock,
}))

vi.mock('@/services/pageDocumentPersistence', () => ({
  isPageDocumentRegistered: registered,
  flushPageDocument: flushPageDocumentMock,
  queuePageDocumentSave: queuePageDocumentSaveMock,
}))

function seedEditor(): void {
  const imageStore = useImageStore()
  imageStore.setImages([{
    id: 'page-1',
    chapterId: 'chapter-1',
    documentRevision: 3,
    fileName: 'page-1.png',
    sourceAssetUrl: '/api/v2/assets/source-1',
    translatedAssetUrl: null,
  }])
  useBubbleStore().setBubbles([
    createBubbleState({
      backendBubbleId: 'bubble-1',
      coords: [0, 0, 100, 60],
      translatedText: '译文',
    }),
  ], true)
}

function readyStatus() {
  return {
    pageId: 'page-1',
    documentRevision: 4,
    renderedRevision: 4,
    renderStatus: 'ready',
    cleanUrl: '/api/v2/assets/clean-1',
    translatedUrl: '/api/v2/assets/translated-1',
  }
}

describe('useEditRender backend-first orchestration', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    flushPageDocumentMock.mockReset().mockResolvedValue(undefined)
    queuePageDocumentSaveMock.mockReset().mockResolvedValue(undefined)
    getPageRenderStatusMock.mockReset().mockResolvedValue(readyStatus())
    seedEditor()
  })

  it('persists the page and polls only that page until backend rendering is ready', async () => {
    const { useEditRender } = await import('@/composables/useEditRender')
    const { reRenderFullImage } = useEditRender()

    await expect(reRenderFullImage()).resolves.toBe(true)
    expect(queuePageDocumentSaveMock).toHaveBeenCalledWith(
      'page-1',
      3,
      useBubbleStore().bubbles,
    )
    expect(flushPageDocumentMock).not.toHaveBeenCalled()
    expect(getPageRenderStatusMock).toHaveBeenCalledTimes(1)
    expect(getPageRenderStatusMock).toHaveBeenCalledWith('page-1', expect.any(AbortSignal))
    expect(useImageStore().currentImage).toMatchObject({
      documentRevision: 4,
      renderedRevision: 4,
      cleanAssetUrl: '/api/v2/assets/clean-1',
      translatedAssetUrl: '/api/v2/assets/translated-1',
    })
  })

  it('surfaces backend render failure and stays on the current image', async () => {
    getPageRenderStatusMock.mockResolvedValue({
      ...readyStatus(),
      renderStatus: 'render_failed',
      renderedRevision: null,
      translatedUrl: null,
    })
    const onRenderError = vi.fn()
    const { useEditRender } = await import('@/composables/useEditRender')
    const { reRenderFullImage } = useEditRender({ onRenderError })

    await expect(reRenderFullImage()).resolves.toBe(false)
    expect(onRenderError).toHaveBeenCalledWith('后端渲染失败')
  })

  it('accepts the authoritative no-render result without resaving or guessing from cached text', async () => {
    useImageStore().updateCurrentImage({ bubbleStates: useBubbleStore().bubbles })
    getPageRenderStatusMock.mockResolvedValue({ ...readyStatus(), renderStatus: 'not_rendered',
      renderedRevision: null, translatedUrl: null })
    const { useEditRender } = await import('@/composables/useEditRender')
    await expect(useEditRender().refreshRenderedImage()).resolves.toBe(true)
    expect(queuePageDocumentSaveMock).not.toHaveBeenCalled()
    expect(getPageRenderStatusMock).toHaveBeenCalledTimes(1)
  })

  it('waits for an actual graphic render even when every text box is empty', async () => {
    vi.useFakeTimers()
    try {
      useImageStore().updateCurrentImage({ bubbleStates: [] })
      getPageRenderStatusMock.mockResolvedValueOnce({ ...readyStatus(), renderStatus: 'rendering', renderedRevision: 3 })
        .mockResolvedValueOnce(readyStatus())
      const { waitForPageRender } = await import('@/composables/useEditRender')
      const pending = waitForPageRender('page-1', 4, new AbortController().signal)
      await vi.advanceTimersByTimeAsync(149)
      expect(getPageRenderStatusMock).toHaveBeenCalledTimes(1)
      await vi.advanceTimersByTimeAsync(1)
      await pending
      expect(getPageRenderStatusMock).toHaveBeenCalledTimes(2)
      expect(useImageStore().currentImage?.translatedAssetUrl).toBe('/api/v2/assets/translated-1')
    } finally { vi.useRealTimers() }
  })

  it('observes completed work promptly and cancels the pending poll timer', async () => {
    vi.useFakeTimers()
    try {
      const { waitForPageRender } = await import('@/composables/useEditRender')
      const pendingStatus = { ...readyStatus(), renderStatus: 'stale', renderedRevision: 3 }
      getPageRenderStatusMock.mockResolvedValueOnce(pendingStatus).mockResolvedValueOnce(readyStatus())
      const controller = new AbortController()
      const pending = waitForPageRender('page-1', 4, controller.signal)
      await vi.advanceTimersByTimeAsync(149)
      expect(getPageRenderStatusMock).toHaveBeenCalledTimes(1)
      await vi.advanceTimersByTimeAsync(1)
      await pending
      expect(getPageRenderStatusMock).toHaveBeenCalledTimes(2)
      expect(vi.getTimerCount()).toBe(0)

      getPageRenderStatusMock.mockResolvedValue(pendingStatus)
      const cancelled = waitForPageRender('page-1', 5, controller.signal)
      await vi.advanceTimersByTimeAsync(0)
      controller.abort()
      await cancelled
      await vi.advanceTimersByTimeAsync(1000)
      expect(getPageRenderStatusMock).toHaveBeenCalledTimes(3)
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      vi.useRealTimers()
    }
  })

  it('keeps tracking a slow preview until it is ready without retrying the save', async () => {
    vi.useFakeTimers()
    try {
      const { useEditRender } = await import('@/composables/useEditRender')
      getPageRenderStatusMock.mockResolvedValue({ ...readyStatus(), renderStatus: 'rendering', renderedRevision: 3 })
      const render = useEditRender()
      const pending = render.reRenderFullImage()
      await vi.advanceTimersByTimeAsync(40_400)
      expect(render.slowPreview.value).toBe(true)
      expect(render.renderError.value).toBe('')
      expect(getPageRenderStatusMock.mock.calls.length).toBeLessThan(90)
      getPageRenderStatusMock.mockResolvedValue(readyStatus())
      await vi.advanceTimersByTimeAsync(1500)
      await expect(pending).resolves.toBe(true)
      expect(render.slowPreview.value).toBe(false)
      expect(queuePageDocumentSaveMock).toHaveBeenCalledOnce()
    } finally { vi.useRealTimers() }
  })

  it('rejects a render status response for another page', async () => {
    getPageRenderStatusMock.mockResolvedValue({
      ...readyStatus(),
      pageId: 'other-page',
    })
    const onRenderError = vi.fn()
    const { useEditRender } = await import('@/composables/useEditRender')

    await expect(useEditRender({ onRenderError }).reRenderFullImage()).resolves.toBe(false)

    expect(onRenderError).toHaveBeenCalledWith(
      '页面 page-1 的渲染状态身份不匹配',
    )
  })

  it('ignores a completed poll after the owning component unmounts', async () => {
    let resolveStatus!: (value: ReturnType<typeof readyStatus>) => void
    getPageRenderStatusMock.mockReturnValue(new Promise(resolve => {
      resolveStatus = resolve
    }))
    const { useEditRender } = await import('@/composables/useEditRender')
    const Harness = defineComponent({
      setup() {
        const render = useEditRender()
        return { start: render.reRenderFullImage }
      },
      render: () => h('div'),
    })
    const wrapper = mount(Harness)
    const pending = (wrapper.vm as unknown as { start: () => Promise<boolean> }).start()
    await flushPromises()
    wrapper.unmount()
    resolveStatus(readyStatus())

    await expect(pending).resolves.toBe(false)
    expect(useImageStore().currentImage).toMatchObject({
      documentRevision: 3,
      translatedAssetUrl: null,
    })
    expect(useImageStore().currentImage?.renderedRevision).toBeUndefined()
  })

  it('does not let a superseded render response overwrite the latest render state', async () => {
    let resolveFirst!: (value: ReturnType<typeof readyStatus>) => void
    getPageRenderStatusMock
      .mockImplementationOnce(() => new Promise(resolve => {
        resolveFirst = resolve
      }))
      .mockResolvedValueOnce({
        ...readyStatus(),
        documentRevision: 5,
        renderedRevision: 5,
        cleanUrl: '/api/v2/assets/clean-latest',
        translatedUrl: '/api/v2/assets/translated-latest',
      })
    const { useEditRender } = await import('@/composables/useEditRender')
    const render = useEditRender()

    const first = render.reRenderFullImage()
    await vi.waitFor(() => expect(getPageRenderStatusMock).toHaveBeenCalledTimes(1))
    const second = render.reRenderFullImage()

    await expect(second).resolves.toBe(true)
    resolveFirst({
      ...readyStatus(),
      cleanUrl: '/api/v2/assets/clean-stale',
      translatedUrl: '/api/v2/assets/translated-stale',
    })
    await expect(first).resolves.toBe(false)

    expect(useImageStore().currentImage).toMatchObject({
      documentRevision: 5,
      renderedRevision: 5,
      cleanAssetUrl: '/api/v2/assets/clean-latest',
      translatedAssetUrl: '/api/v2/assets/translated-latest',
    })
  })

  it('does not change a registered draft base from a preview alone', async () => {
    const { applyPageRenderStatus } = await import('@/composables/useEditRender')
    registered.mockReturnValueOnce(true)
    applyPageRenderStatus(readyStatus())
    expect(useImageStore().currentImage?.documentRevision).toBe(3)
  })

  it('keeps newer image state when another editor has already advanced the document', async () => {
    const { applyPageRenderStatus } = await import('@/composables/useEditRender')
    applyPageRenderStatus({ ...readyStatus(), documentRevision: 5, renderedRevision: 5,
      cleanUrl: '/clean-latest', translatedUrl: '/translated-latest' })
    applyPageRenderStatus(readyStatus())
    expect(useImageStore().currentImage).toMatchObject({
      documentRevision: 5, renderedRevision: 5,
      cleanAssetUrl: '/clean-latest', translatedAssetUrl: '/translated-latest',
    })
  })

  it('does not replace a completed render with a late pending status for the same document', async () => {
    const { applyPageRenderStatus } = await import('@/composables/useEditRender')
    applyPageRenderStatus(readyStatus())
    applyPageRenderStatus({ ...readyStatus(), renderStatus: 'stale', renderedRevision: 3,
      cleanUrl: '/clean-old', translatedUrl: '/translated-old' })
    expect(useImageStore().currentImage).toMatchObject({
      documentRevision: 4, renderedRevision: 4,
      cleanAssetUrl: '/api/v2/assets/clean-1', translatedAssetUrl: '/api/v2/assets/translated-1',
    })
  })
})
