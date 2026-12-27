import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { apiClient, ApiClientError } from '@/api/client'
import ReviewView from '@/views/ReviewView.vue'

enableAutoUnmount(afterEach)
afterEach(() => vi.restoreAllMocks())

function chapter(revision = 7) {
  return {
    chapterId: 'c', chapterTitle: '上篇', bookId: 'b', bookTitle: '一本漫画',
    items: [1, 2].map(ordinal => ({
      page: {
        id: `p${ordinal}`, ordinal, width: 800, height: 1200,
        documentRevision: revision, renderedRevision: ordinal === 1 ? revision : 6,
        renderStatus: 'ready', sourceUrl: `/original/${ordinal}`, translatedUrl: `/final/${ordinal}/${revision}`,
      },
      feedback: ordinal === 1 ? { text: '请调整位置', revision: 3, documentRevision: 7 } : null,
    })),
  }
}

async function openReview() {
  const wrapper = mount(ReviewView, { props: { chapterId: 'c' } })
  await flushPromises()
  return wrapper
}

describe('逐页审稿', () => {
  beforeEach(() => {
    vi.spyOn(apiClient, 'get').mockResolvedValue(chapter())
    vi.spyOn(apiClient, 'put').mockImplementation(async (_url, data) => {
      const body = data as { baseRevision: number; text: string; documentRevision: number }
      return { ...body, revision: body.baseRevision + 1 }
    })
  })

  it('只呈现当前版本的译图，返回窗口后沿用原意见并标明页面已更新', async () => {
    const view = await openReview()
    expect(view.get('.labels').text()).toContain('原图精翻图')
    expect(apiClient.get).toHaveBeenCalledWith('/api/v2/chapters/c/review')
    expect(view.findAll('img').map(img => img.attributes('src'))).toEqual(['/original/1', '/final/1/7', '/original/2'])
    expect(view.get('a[href="/final/1/7"]').attributes('target')).toBe('_blank')
    expect(view.get('textarea').element.value).toBe('请调整位置')
    vi.mocked(apiClient.get).mockResolvedValue(chapter(8))
    window.dispatchEvent(new Event('focus'))
    await flushPromises()
    expect(view.get('article').text()).toContain('留言后已更新')
    expect(view.find('img[src="/final/1/8"]').exists()).toBe(true)
    expect(apiClient.put).not.toHaveBeenCalled()
  })

  it('续作审稿根据排字章节关联显示底图和成品，保留原反馈', async () => {
    vi.mocked(apiClient.get).mockResolvedValue({
      ...chapter(), continuation: { sourceBookId: 'source', projectId: 'project', episode: 2 },
    })
    const view = await openReview()
    expect(view.get('.labels').text()).toContain('画稿底图排字成品')
    expect(view.find('img[alt="第 1 页排字成品"]').exists()).toBe(true)
    expect(view.get('textarea').element.value).toBe('请调整位置')
  })

  it('失焦保存清空内容，保存按钮和关闭页面可以提交仍在输入的内容', async () => {
    const view = await openReview()
    const note = view.get('textarea')
    await note.setValue('')
    await note.trigger('blur')
    await flushPromises()
    expect(apiClient.put).toHaveBeenCalledWith('/api/v2/pages/p1/review-feedback',
      { baseRevision: 3, documentRevision: 7, text: '' }, expect.objectContaining({ fetchOptions: { keepalive: true } }))
    await note.setValue('请改第一句')
    await view.get('header button').trigger('click')
    await flushPromises()
    await note.setValue('请改第一句和末句')
    window.dispatchEvent(new Event('pagehide'))
    await flushPromises()
    expect(vi.mocked(apiClient.put).mock.calls.map(call => call[1])).toEqual([
      { baseRevision: 3, documentRevision: 7, text: '' },
      { baseRevision: 4, documentRevision: 7, text: '请改第一句' },
      { baseRevision: 5, documentRevision: 7, text: '请改第一句和末句' },
    ])
  })

  it('等待保存时继续输入，保留新内容并使用更新后的版本', async () => {
    const view = await openReview()
    let finish!: () => void
    vi.mocked(apiClient.put).mockReturnValueOnce(new Promise(resolve => {
      finish = () => resolve({ text: '调整', revision: 4, documentRevision: 7 })
    }))
    const note = view.get('textarea')
    await note.setValue('调整')
    await note.trigger('blur')
    await note.setValue('调整留白')
    await note.trigger('blur')
    expect(apiClient.put).toHaveBeenCalledTimes(1)
    finish()
    await flushPromises()
    expect(note.element.value).toBe('调整留白')
    expect(vi.mocked(apiClient.put).mock.calls[1]?.[1]).toEqual({ baseRevision: 4, documentRevision: 7, text: '调整留白' })
  })

  it('保存冲突时保留意见，不因切换窗口而覆盖输入', async () => {
    const view = await openReview()
    vi.mocked(apiClient.put).mockRejectedValueOnce(new ApiClientError({
      code: 'revision_conflict', status: 409, message: '其他窗口已修改此页意见',
    }))
    const note = view.get('textarea')
    await note.setValue('别盖住图案')
    await note.trigger('blur')
    window.dispatchEvent(new Event('focus'))
    await flushPromises()
    expect(view.get('[role="alert"]').text()).toContain('其他窗口')
    expect(view.get('[role="alert"]').text()).toContain('复制本页意见')
    expect(note.element.value).toBe('别盖住图案')
    expect(view.get('[role="status"]').text()).toBe('有意见未保存')
  })
})
