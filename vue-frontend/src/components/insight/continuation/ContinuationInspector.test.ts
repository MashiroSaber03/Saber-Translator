import { flushPromises, mount } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { AvailableImages, PageContent } from '@/api/continuation'
import type { V2ContinuationProject } from '@/api/v2/continuation'
import { getAvailableImages, getOriginalReferenceImages, loadMoreAvailableCharacterForms } from '@/api/continuation'
import ContinuationReferencePicker from './ContinuationReferencePicker.vue'
import ContinuationReviewPanel from './ContinuationReviewPanel.vue'
import PageDetailsPanel from './PageDetailsPanel.vue'

vi.mock('@/api/continuation', () => ({
  getAvailableImages: vi.fn(),
  getOriginalReferenceImages: vi.fn(),
  loadMoreAvailableCharacterForms: vi.fn(),
}))

const page: PageContent = {
  page_number: 5, continuity_text: '从上一页继续', story_text: '走到窗边',
  dialogue_text: '还会下雨吗', characters: ['二乃'], final_prompt: '窗边的细雨',
  image_url: '', image_versions: [], status: 'pending',
}

const empty: AvailableImages = {
  original_images: [], continuation_images: [], character_forms: [],
  original_cursor: 0, character_forms_cursor: null,
}
const imageFor = (token: string, ordinal: number) => ({
  page_number: ordinal, token, path: '/img.png', has_image: true,
})
const formFor = (id: string) => ({
  token: id, character_name: '主角', form_id: id, form_name: '常服', path: '/form.png', has_image: true,
})

function mountPicker() {
  return mount(ContinuationReferencePicker, {
    props: { bookId: 'book-1', project: { projectId: 'draft' } as V2ContinuationProject, maxCount: 3, modelValue: ['saved-ref'] },
    global: { stubs: { ReferenceImageSelector: {
      props: ['visible', 'initialSelection', 'originalImages', 'characterForms'],
      emits: ['confirm', 'update:visible', 'load-older-originals', 'load-more-character-forms'],
      template: `
        <div v-if="visible" data-test="selector">
          <span>{{ initialSelection.join(',') }}</span>
          <span data-test="originals">{{ originalImages.map(i => i.token).join(',') }}</span>
          <span data-test="forms">{{ characterForms.map(i => i.token).join(',') }}</span>
          <button data-test="older" @click="$emit('load-older-originals')">older</button>
          <button data-test="forms-more" @click="$emit('load-more-character-forms')">more</button>
          <button data-test="confirm" @click="$emit('confirm', ['original-1'])">confirm</button>
          <button data-test="cancel" @click="$emit('update:visible', false)">cancel</button>
        </div>`,
    } } },
  })
}

describe('continuation inspector', () => {
  beforeEach(() => { vi.resetAllMocks() })

  it('saves edits against the selected page and retains the typed character separator', async () => {
    const wrapper = mount(PageDetailsPanel, { props: { page } })
    await wrapper.get('#continuation-page-5-story').setValue('推开窗')
    await wrapper.get('#continuation-page-prompt').setValue('照亮窗前')
    const characters = wrapper.get<HTMLInputElement>('#continuation-page-characters')
    await characters.setValue('二乃、')
    await wrapper.setProps({ page: { ...page, characters: ['二乃'] } })
    expect(characters.element.value).toBe('二乃、')
    await characters.setValue('二乃、三玖, 五月')
    expect(wrapper.emitted('story-change')).toEqual([
      [5, 'story_text', '推开窗'],
      [5, 'characters', ['二乃']],
      [5, 'characters', ['二乃', '三玖', '五月']],
    ])
    expect(wrapper.emitted('prompt-change')).toEqual([[5, '照亮窗前']])
  })

  it('shows saved drawing notes as read-only when the page has a storyboard', () => {
    const wrapper = mount(PageDetailsPanel, {
      props: { page: { ...page, drawing_notes: '', panels: [{ action: '走到窗边', dialogue: [] }] } },
    })
    const notes = wrapper.get<HTMLTextAreaElement>('[aria-label="旧绘制说明"]').element
    expect(notes.value).toBe(page.final_prompt)
    expect(notes.readOnly).toBe(true)
    expect(wrapper.find('#continuation-page-prompt').exists()).toBe(false)
  })

  it('requires a new review before offering repair and keeps artwork location separate from storyboard panels', async () => {
    const issue = { severity: 'blocking' as const, message: '对白放错了', fix: '把对白移回去' }
    const version = { version: 1, assetId: 'image-1', assetUrl: '/image', thumbnailUrl: '/thumbnail', active: true }
    const oldPage: PageContent = {
      ...page,
      review_redraws_remaining: 1,
      image_versions: [{ ...version, review: { issues: [{ ...issue, panel: 4 }] } }],
    }
    const wrapper = mount(ContinuationReviewPanel, { props: { page: oldPage, pages: [oldPage] } })
    expect(wrapper.text()).toContain('画面第 4 格')
    expect(wrapper.text()).toContain('重绘前请重新审片')
    expect(wrapper.text()).not.toContain('按审片意见重绘本页')

    const reviewedPage: PageContent = {
      ...oldPage,
      image_versions: [{
        ...version,
        review: { plannedPanelCount: 3, issues: [{ ...issue, panel: 2, observedLocation: '页面右下' }] },
      }],
    }
    await wrapper.setProps({ page: reviewedPage, pages: [reviewedPage] })
    expect(wrapper.text()).toContain('分镜第 2 格')
    expect(wrapper.text()).toContain('画面位置 页面右下')
    const repair = wrapper.findAll('button').find(button => button.text() === '按审片意见重绘本页')
    await repair?.trigger('click')
    expect(wrapper.emitted('repair')).toEqual([[[5]]])
  })

  it('preserves the shared reference selection while adding older originals and more forms', async () => {
    vi.mocked(getAvailableImages).mockResolvedValue({
      ...empty,
      original_images: [imageFor('original-2', 102)],
      character_forms: [formFor('form-1')],
      original_cursor: 100, character_forms_cursor: 100,
    })
    vi.mocked(getOriginalReferenceImages).mockResolvedValue({
      original_images: [imageFor('original-1', 2)], original_cursor: 0,
    })
    vi.mocked(loadMoreAvailableCharacterForms).mockResolvedValue({
      character_forms: [formFor('form-2')], next_cursor: null,
    })
    const wrapper = mountPicker()
    await wrapper.get('button').trigger('click')
    await flushPromises()
    expect(wrapper.get('[data-test="selector"]').text()).toContain('saved-ref')
    await wrapper.get('[data-test="older"]').trigger('click')
    await wrapper.get('[data-test="forms-more"]').trigger('click')
    await flushPromises()
    expect(wrapper.get('[data-test="originals"]').text()).toBe('original-1,original-2')
    expect(wrapper.get('[data-test="forms"]').text()).toBe('form-1,form-2')
    await wrapper.get('[data-test="confirm"]').trigger('click')
    expect(wrapper.emitted('update:modelValue')).toEqual([[['original-1']]])
    wrapper.unmount()
  })

  it('discards the first reference response after switching books', async () => {
    let finish!: (value: AvailableImages) => void
    vi.mocked(getAvailableImages)
      .mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
      .mockResolvedValueOnce({ ...empty, original_images: [imageFor('new-ref', 1)] })
    const wrapper = mountPicker()
    await wrapper.get('button').trigger('click')
    await wrapper.setProps({ bookId: 'book-2', project: { projectId: 'next' } as V2ContinuationProject })
    await wrapper.get('button').trigger('click')
    finish({ ...empty, original_images: [imageFor('old-ref', 2)] })
    await flushPromises()
    expect(wrapper.get('[data-test="originals"]').text()).toBe('new-ref')
    wrapper.unmount()
  })

  it('can load older originals after closing and reopening the picker during a request', async () => {
    let finish!: (value: Awaited<ReturnType<typeof getOriginalReferenceImages>>) => void
    vi.mocked(getAvailableImages).mockImplementation(async () => ({
      ...empty, original_images: [imageFor('newer', 101)], original_cursor: 100,
    }))
    vi.mocked(getOriginalReferenceImages)
      .mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
      .mockResolvedValueOnce({ original_images: [imageFor('older', 2)], original_cursor: 0 })
    const wrapper = mountPicker()
    await wrapper.get('button').trigger('click')
    await flushPromises()
    await wrapper.get('[data-test="older"]').trigger('click')
    await wrapper.get('[data-test="cancel"]').trigger('click')
    await wrapper.get('button').trigger('click')
    await flushPromises()
    await wrapper.get('[data-test="older"]').trigger('click')
    finish({ original_images: [imageFor('stale', 1)], original_cursor: 0 })
    await flushPromises()
    expect(wrapper.get('[data-test="originals"]').text()).toBe('older,newer')
    wrapper.unmount()
  })
})
