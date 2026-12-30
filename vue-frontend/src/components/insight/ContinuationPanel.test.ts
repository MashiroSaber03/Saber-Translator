import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { reactive, ref, shallowRef } from 'vue'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ChapterScript, PageContent } from '@/api/continuation'
import ContinuationPanel from './ContinuationPanel.vue'

const api = vi.hoisted(() => ({
  saveConfig: vi.fn(),
  savePage: vi.fn(),
  saveScript: vi.fn(),
  getOriginalReferenceImages: vi.fn(),
  generateContinuationScript: vi.fn(),
  generateContinuationChapter: vi.fn(),
  clearContinuationData: vi.fn(),
  activatePageImageVersion: vi.fn(),
  setContinuationReferenceTokens: vi.fn(),
  openContinuationTypesetting: vi.fn(),
  continuationPrerequisiteLabels: { analysis: '漫画分析', timeline: '时间线' },
}))
const waitForJob = vi.fn()
const confirm = vi.hoisted(() => vi.fn())
const imageGeneration = {
  isGenerating: ref(false),
  generationProgress: ref(0),
  batchGenerateImages: vi.fn(),
  regeneratePageImage: vi.fn(),
}
const queue = reactive<Array<{
  bookId: string
  kind: string
  jobId: string
  target: { continuationAction: string; stepCount?: number }
  progress?: { currentStep: { kind: string; stepOrdinal: number } }
}>>([])

let draft: ReturnType<typeof makeDraft>
vi.mock('@/api/continuation', () => api)
vi.mock('@/stores/taskCenterStore', () => ({
  useTaskCenterStore: () => ({ queue, waitForJob }),
}))
vi.mock('@/composables/continuation/useContinuationState', () => ({
  useContinuationState: () => draft,
}))
vi.mock('@/composables/continuation/useCharacterManagement', () => ({
  useCharacterManagement: () => ({}),
}))
vi.mock('@/composables/continuation/useImageGeneration', () => ({
  useImageGeneration: () => imageGeneration,
  imageProgressPercent: vi.fn(),
}))
vi.mock('@/composables/useProductConfirm', () => ({ confirmProductAction: confirm }))

const script: ChapterScript = {
  chapter_title: '续写章节',
  page_count: 10,
  script_text: '角色决定一起出发。',
  generated_at: '',
}

function makePage(pageNumber = 1, imageUrl = ''): PageContent {
  return {
    page_number: pageNumber,
    continuity_text: '接上前文',
    story_text: '人物进入房间',
    dialogue_text: '我们出发吧',
    characters: ['主角'],
    final_prompt: 'A comic scene in a room',
    image_url: imageUrl,
    image_versions: [],
    status: imageUrl ? 'generated' : 'pending',
  }
}

const completed = {
  status: 'completed',
  counts: { total: 1, completed: 1, failed: 0, skipped: 0, cancelled: 0 },
  failedItems: [],
  items: [],
  target: { continuationAction: 'images' },
}

function makeDraft(sourceKind: 'analysis' | 'reading' = 'analysis') {
  const project = { projectId: 'project-a', bookId: 'book-1', revision: 3, sourceKind, canSwitchToAnalysis: false }
  return {
    currentProject: () => project,
    project: shallowRef(project),
    isLoading: ref(false),
    isDataReady: ref(true),
    missingAnalysis: ref<string[]>([]),
    isSyncingAnalysis: ref(false),
    isGeneratingPages: ref(false),
    pageCount: ref(10),
    styleRefPages: ref(3),
    continuationDirection: ref('让他们一起出发'),
    sourcePage: ref<number>(),
    editableDialogue: ref(false),
    episode: ref(1),
    imageSize: ref('1024x1536'),
    characters: ref([{ name: '主角' }]),
    chapterScript: ref<ChapterScript | null>(null),
    scriptAlternatives: ref([]),
    pages: ref<PageContent[]>([]),
    initialReferenceTokens: ref<string[]>([]),
    sceneReferences: ref([]),
    successMessage: ref(''),
    errorMessage: ref(''),
    messageType: ref(''),
    initializeData: vi.fn().mockResolvedValue(undefined),
    syncAnalysisData: vi.fn().mockResolvedValue(undefined),
    resetState: vi.fn(),
    showMessage: vi.fn(),
  }
}

const wrappers: VueWrapper[] = []

async function openDraft(stage?: string, draftStorageKey?: string) {
  const wrapper = mount(ContinuationPanel, {
    props: { bookId: 'book-1', stage, draftStorageKey },
    global: {
      stubs: {
        CharacterManagementPanel: true,
        ExportPanel: true,
      },
    },
  })
  wrappers.push(wrapper)
  await flushPromises()
  return wrapper
}

function button(wrapper: VueWrapper, label: string) {
  const control = wrapper.findAll('button').find(element => element.text().includes(label))
  expect(control, label).toBeDefined()
  return control!
}

describe('continuation workbench draft', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    draft = makeDraft()
    queue.splice(0)
    api.getOriginalReferenceImages.mockResolvedValue({ original_images: [] })
    api.saveConfig.mockResolvedValue(undefined)
    api.savePage.mockImplementation(async (_project, page) => page)
    api.saveScript.mockImplementation(async (_bookId, next) => next)
    api.generateContinuationScript.mockResolvedValue('script-job')
    api.clearContinuationData.mockResolvedValue(undefined)
    waitForJob.mockResolvedValue(completed)
    confirm.mockResolvedValue(true)
  })

  afterEach(() => {
    wrappers.splice(0).forEach(wrapper => wrapper.unmount())
    vi.useRealTimers()
  })

  it('opens a fresh story and shows the actual analysis prerequisite', async () => {
    draft.isDataReady.value = false
    draft.errorMessage.value = '缺少：角色时间线'
    const wrapper = await openDraft()
    expect(wrapper.text()).toContain('缺少：角色时间线')
    expect(button(wrapper, '生成续写方案').attributes('disabled')).toBeDefined()
    expect(button(wrapper, '分镜与出图').attributes('disabled')).toBeDefined()
    expect(button(wrapper, '排字与导出').attributes('disabled')).toBeDefined()
  })

  it('uses reading notes without offering a switch until the source and timeline are usable', async () => {
    draft = makeDraft('reading')
    const wrapper = await openDraft('story')
    expect(wrapper.text()).toContain('使用工程阅读笔记')
    expect(wrapper.text()).not.toContain('改用正式分析')
    draft.project.value = { ...draft.project.value, canSwitchToAnalysis: true }
    await flushPromises()
    expect(button(wrapper, '改用正式分析').attributes('disabled')).toBeUndefined()
    draft.isDataReady.value = false
    draft.missingAnalysis.value = ['originals']
    await flushPromises()
    expect(wrapper.text()).toContain('原稿或页序已变动')
    expect(wrapper.text()).not.toContain('去漫画分析')
    expect(draft.syncAnalysisData).not.toHaveBeenCalled()
  })

  it('keeps an idea locally and lets an unanalyzed book return to analysis', async () => {
    const key = 'test-preliminary-continuation'
    draft.isDataReady.value = false
    draft.missingAnalysis.value = ['analysis', 'timeline']
    const wrapper = await openDraft('story', key)
    await wrapper.get('#continuationDirection').setValue('旅行途中先去看海')
    expect(wrapper.text()).toContain('漫画分析、时间线')
    await button(wrapper, '去漫画分析').trigger('click')
    expect(wrapper.emitted('prepare-analysis')).toEqual([['overview']])
    expect(await (wrapper.vm as unknown as { persistDraft: () => Promise<boolean> }).persistDraft()).toBe(true)
    expect(api.saveConfig).not.toHaveBeenCalled()
    draft = makeDraft()
    const reopened = await openDraft('story', key)
    expect((reopened.get('#continuationDirection').element as HTMLTextAreaElement).value).toBe('旅行途中先去看海')
    localStorage.removeItem(key)
  })

  it('never applies a preliminary idea to a changed or different project', async () => {
    const key = 'test-older-preliminary-idea'
    draft.isDataReady.value = false
    const original = await openDraft('story', key)
    await original.get('#continuationDirection').setValue('旧话的想法')
    draft = makeDraft()
    draft.project.value.revision++
    draft.continuationDirection.value = '服务器上的新设定'
    const changed = await openDraft('story', key)
    expect(changed.get<HTMLTextAreaElement>('#continuationDirection').element.value).toBe('服务器上的新设定')
    draft = makeDraft()
    draft.project.value.projectId = 'episode-two'
    draft.episode.value = 2
    draft.continuationDirection.value = ''
    const next = await openDraft('story', key)
    expect(next.get<HTMLTextAreaElement>('#continuationDirection').element.value).toBe('')
    expect(api.saveConfig).not.toHaveBeenCalled()
    localStorage.removeItem(key)
  })

  it('restores saved progress and supports explicitly reopening the story stage', async () => {
    draft.chapterScript.value = { ...script }
    draft.pages.value = [makePage(1, '/assets/page.png')]
    const wrapper = await openDraft('delivery')
    expect(wrapper.get('#continuation-delivery-dialogue').element).toHaveProperty('value', '我们出发吧')
    await button(wrapper, '分镜与出图').trigger('click')
    await flushPromises()
    expect(wrapper.emitted('stage-change')).toEqual([['storyboard', undefined]])
    expect(wrapper.find('#continuation-delivery-dialogue').exists()).toBe(false)
    await wrapper.setProps({ stage: 'story' })
    expect(wrapper.get('#continuationDirection').element).toHaveProperty('value', '让他们一起出发')
    expect(api.saveConfig).not.toHaveBeenCalled()
  })

  it('saves story settings before moving the draft to another stage', async () => {
    draft.chapterScript.value = { ...script }
    const wrapper = await openDraft('story')
    await wrapper.get('#continuationDirection').setValue('换一条路')
    await button(wrapper, '分镜与出图').trigger('click')
    await flushPromises()
    expect(api.saveConfig).toHaveBeenCalledWith(draft.currentProject(), {
      page_count: 10,
      style_reference_pages: 3,
      continuation_direction: '换一条路',
      editable_dialogue: false,
      source_page: undefined,
    })
    expect(wrapper.emitted('stage-change')).toEqual([['storyboard', undefined]])
  })

  it('keeps the draft editable when a save before navigation fails', async () => {
    draft.chapterScript.value = { ...script }
    api.saveConfig.mockRejectedValueOnce(new Error('版本冲突'))
    const wrapper = await openDraft('story')
    await wrapper.get('#continuationDirection').setValue('换一条路')
    await button(wrapper, '分镜与出图').trigger('click')
    await flushPromises()
    expect(wrapper.emitted('stage-change')).toBeUndefined()
    expect(wrapper.get('#continuationDirection').element).toHaveProperty('value', '换一条路')
    expect(draft.showMessage).toHaveBeenCalledWith('续写草稿保存失败：版本冲突', 'error')
    expect(await wrapper.vm.persistDraft()).toBe(true)
  })

  it('checks with the user before shrinking a draft past saved pages', async () => {
    draft.pageCount.value = 2
    draft.pages.value = [makePage(1, '/1.png'), makePage(2, '/2.png')]
    const wrapper = await openDraft('story')
    const counter = () => wrapper.get('.continuation-pages__count b').text()
    draft.pageCount.value = 1
    confirm.mockResolvedValueOnce(false)
    expect(await wrapper.vm.persistDraft()).toBe(false)
    expect(api.saveConfig).not.toHaveBeenCalled()
    expect(draft.pages.value).toHaveLength(2)
    expect(counter()).toBe('2 / 2')
    expect(await wrapper.vm.persistDraft()).toBe(true)
    expect(draft.pages.value).toHaveLength(1)
    expect(counter()).toBe('1 / 1')
  })

  it('submits the story through the durable task and reports the real failure', async () => {
    let finish!: (job: typeof completed) => void
    waitForJob.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    const wrapper = await openDraft('story')
    await button(wrapper, '生成续写方案').trigger('click')
    await flushPromises()
    expect(button(wrapper, '生成中').attributes('disabled')).toBeDefined()
    expect(api.generateContinuationScript).toHaveBeenCalledWith(draft.currentProject())
    expect(waitForJob).toHaveBeenCalledWith('script-job')
    finish({ ...completed, status: 'failed', counts: { ...completed.counts, completed: 0, failed: 1 } })
    await flushPromises()
    expect(draft.showMessage).toHaveBeenLastCalledWith(expect.stringContaining('脚本生成未完整完成'), 'error')
    expect(wrapper.emitted('stage-change')).toBeUndefined()
  })

  it('refreshes the same book when a task that was already running completes', async () => {
    queue.push({ bookId: 'book-2', kind: 'continuation', jobId: 'other-job', target: { continuationAction: 'script' } })
    queue.push({ bookId: 'book-1', kind: 'continuation', jobId: 'resume-job', target: { continuationAction: 'images' } })
    await openDraft()
    expect(waitForJob).toHaveBeenCalledWith('resume-job', { signal: expect.any(AbortSignal) })
    expect(waitForJob).toHaveBeenCalledTimes(1)
    expect(draft.initializeData).toHaveBeenCalledTimes(2)
  })

  it.each([{ stepCount: 28, stepOrdinal: 19 }, { stepCount: 12, stepOrdinal: 11 }])(
    'shows the correct page during automatic redraw with $stepCount chapter steps',
    async ({ stepCount, stepOrdinal }) => {
      draft.pageCount.value = 2
      queue.push({
        bookId: 'book-1', kind: 'continuation', jobId: 'chapter-job',
        target: { continuationAction: 'chapter', stepCount },
        progress: { currentStep: { kind: 'continuation_repair_image', stepOrdinal } },
      })
      const wrapper = await openDraft('story')
      expect(wrapper.get('.continuation-workbench__job [role="status"]').text()).toBe('正在自动重绘第 2 页')
    },
  )

  it('finishes automatic quality checking with the adopted pages and remaining blockers', async () => {
    const first = makePage(1, '/assets/1')
    first.image_versions = [{
      assetId: 'first', assetUrl: first.image_url, thumbnailUrl: first.image_url, version: 2,
      active: true, automaticRepair: true, review: { issues: [] },
    }]
    const second = makePage(2, '/assets/2')
    second.image_versions = [{
      assetId: 'second', assetUrl: second.image_url, thumbnailUrl: second.image_url, version: 1,
      active: true, review: { issues: [{ severity: 'blocking', message: '漏画一格', fix: '补上这格' }] },
    }]
    draft.pageCount.value = 2
    draft.pages.value = [first, second]
    api.generateContinuationChapter.mockResolvedValue('chapter-job')
    waitForJob.mockResolvedValue({
      ...completed, target: { continuationAction: 'chapter' },
      items: [{ steps: [
        { checkpoint: { qualityError: 'ReadTimeout', ordinal: 1 } },
        { checkpoint: { adopted: true, issues: [], ordinal: 1 } },
        { checkpoint: { adopted: false, issues: second.image_versions[0]!.review!.issues, ordinal: 2 } },
      ] }],
    })
    const wrapper = await openDraft('story')
    await button(wrapper, '审片并修整').trigger('click')
    await flushPromises()
    expect(api.generateContinuationChapter).toHaveBeenCalledWith(draft.currentProject())
    expect(waitForJob).toHaveBeenCalledTimes(1)
    expect(draft.showMessage).toHaveBeenLastCalledWith('第 1 话已出图 2 页，自动采用 1 页重绘，1 页仍待核对', 'info')
  })

  it('keeps a task completion from an unmounted draft from updating the next book', async () => {
    let finish!: (job: typeof completed) => void
    waitForJob.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    const wrapper = await openDraft()
    await button(wrapper, '生成续写方案').trigger('click')
    await flushPromises()
    wrapper.unmount()
    wrappers.pop()
    finish(completed)
    await flushPromises()
    expect(draft.initializeData).toHaveBeenCalledTimes(1)
  })

  it('writes only the edited page and retries a failed autosave before leaving', async () => {
    draft.chapterScript.value = { ...script }
    draft.pages.value = [makePage(), makePage(2)]
    const wrapper = await openDraft('storyboard')
    vi.useFakeTimers()
    api.savePage.mockRejectedValueOnce(new Error('网络中断'))
    await wrapper.get('#continuation-page-1-story').setValue('新分镜')
    expect(wrapper.get('.continuation-workbench__save-state').text()).toContain('待保存')
    await vi.advanceTimersByTimeAsync(650)
    expect(api.savePage).toHaveBeenCalledTimes(1)
    expect(wrapper.get('.continuation-workbench__save-state').text()).toContain('保存失败')
    expect(await wrapper.vm.persistDraft()).toBe(true)
    await wrapper.vm.$nextTick()
    expect(wrapper.get('.continuation-workbench__save-state').text()).toContain('已保存')
    expect(api.savePage).toHaveBeenCalledTimes(2)
    expect(api.savePage).toHaveBeenLastCalledWith(draft.currentProject(), expect.objectContaining({
      page_number: 1,
      story_text: '新分镜',
    }))
  })

  it('coalesces edits during an automatic save and waits for the latest value on navigation', async () => {
    draft.chapterScript.value = { ...script }
    draft.pages.value = [makePage()]
    const wrapper = await openDraft('storyboard')
    const input = wrapper.get('#continuation-page-1-story')
    const status = () => wrapper.get('.continuation-workbench__save-state').text()
    let finish!: () => void
    api.savePage.mockImplementationOnce((_project, page) => new Promise(resolve => {
      finish = () => resolve(page)
    }))
    vi.useFakeTimers()
    await input.setValue('第一次输入')
    await vi.advanceTimersByTimeAsync(650)
    expect(status()).toContain('保存中')
    await input.setValue('第二次输入')
    await input.setValue('完整分镜')
    const leaving = wrapper.vm.persistDraft()
    finish()
    expect(await leaving).toBe(true)
    await vi.advanceTimersByTimeAsync(650)
    expect(api.savePage.mock.calls.map(call => call[1].story_text)).toEqual(['第一次输入', '完整分镜'])
    expect(status()).toContain('已保存')
  })

  it('does not automatically truncate pages or invalidate the storyboard when editing the script', async () => {
    draft.chapterScript.value = { ...script }
    draft.pages.value = [makePage(10)]
    const wrapper = await openDraft('story')
    vi.useFakeTimers()
    await wrapper.get('#continuationDirection').setValue('场景转换')
    draft.initialReferenceTokens.value = ['reference-a']
    await vi.advanceTimersByTimeAsync(650)
    expect(api.saveConfig).toHaveBeenCalledTimes(1)
    expect(api.setContinuationReferenceTokens).toHaveBeenCalledTimes(1)
    await wrapper.get('#continuation-script').setValue('待确认的脚本')
    draft.pageCount.value = 9
    await vi.advanceTimersByTimeAsync(650)
    expect(api.saveConfig).toHaveBeenCalledTimes(1)
    expect(api.saveScript).not.toHaveBeenCalled()
    expect(confirm).not.toHaveBeenCalled()
    expect(wrapper.get('.continuation-workbench__save-state').text()).toContain('待确认')
    expect(await wrapper.vm.persistDraft()).toBe(true)
    expect(confirm).toHaveBeenCalledTimes(1)
    expect(api.saveScript).toHaveBeenCalledTimes(1)
    expect(draft.pages.value).toHaveLength(0)
  })

  it('flushes an edited prompt before starting an image batch', async () => {
    draft.chapterScript.value = { ...script }
    draft.pages.value = [makePage()]
    draft.pageCount.value = 1
    const wrapper = await openDraft('storyboard')
    await wrapper.get('#continuation-page-prompt').setValue('新的提示词')
    draft.initialReferenceTokens.value = ['original-1']
    await button(wrapper, '生成剩余 1 页').trigger('click')
    await flushPromises()
    expect(api.savePage).toHaveBeenCalledWith(draft.currentProject(), expect.objectContaining({
      drawing_notes: '新的提示词',
    }))
    expect(api.savePage.mock.invocationCallOrder[0]).toBeLessThan(
      imageGeneration.batchGenerateImages.mock.invocationCallOrder[0]!,
    )
    expect(api.setContinuationReferenceTokens).toHaveBeenCalledWith(draft.currentProject(), ['original-1'], [])
    expect(api.setContinuationReferenceTokens.mock.invocationCallOrder[0]).toBeLessThan(
      imageGeneration.batchGenerateImages.mock.invocationCallOrder[0]!,
    )
  })

  it('adopts the selected version number and opens the saved typesetting chapter', async () => {
    draft.chapterScript.value = { ...script }
    draft.pages.value = [{
      ...makePage(1, '/assets/page.png'),
      image_versions: [
        { version: 2, assetId: 'v2', assetUrl: '/candidate.png', thumbnailUrl: '/candidate.png', active: false },
        { version: 1, assetId: 'v1', assetUrl: '/assets/page.png', thumbnailUrl: '/assets/page.png', active: true },
      ],
    }]
    api.openContinuationTypesetting.mockResolvedValue({
      bookId: 'draft-book', chapterId: 'draft-chapter', pagesAdded: 1, pagesUpdated: 0, pageId: 'target-page',
    })
    const wrapper = await openDraft('storyboard')
    await button(wrapper, '画面版本（2）').trigger('click')
    await button(wrapper, '第 2 版').trigger('click')
    expect(wrapper.get('img[alt="第 2 版画面"]').attributes('src')).toBe('/candidate.png')
    expect(api.activatePageImageVersion).not.toHaveBeenCalled()
    await button(wrapper, '采用第 2 版').trigger('click')
    await flushPromises()
    expect(api.activatePageImageVersion).toHaveBeenCalledWith(draft.currentProject(), 1, 2)

    await wrapper.setProps({ stage: 'delivery', canTypeset: true })
    await button(wrapper, '打开排字编辑').trigger('click')
    await flushPromises()
    expect(api.openContinuationTypesetting).toHaveBeenCalledWith('book-1', 1, undefined)
    expect(wrapper.emitted('open-typesetting')).toEqual([[
      { bookId: 'draft-book', chapterId: 'draft-chapter', pagesAdded: 1, pagesUpdated: 0, pageId: 'target-page' },
    ]])
  })

  it('filters pages in the left pane and selects another page from the chapter overview', async () => {
    draft.pages.value = [makePage(1, '/first.png'), makePage(2)]
    const wrapper = await openDraft('storyboard')
    const rail = wrapper.get('nav[aria-label="续写页面"]')
    await rail.get('[role="tab"]:nth-child(2)').trigger('click')
    expect(rail.findAll('.continuation-pages__item')).toHaveLength(1)
    expect(rail.get('.continuation-pages__item').text()).toContain('第 2 页')
    await button(wrapper, '整章总览').trigger('click')
    const overview = wrapper.get('.continuation-canvas__overview')
    expect(overview.findAll('button')).toHaveLength(2)
    await overview.findAll('button')[1]!.trigger('click')
    expect(wrapper.emitted('update:selectedPage')).toEqual([[2]])
    expect(wrapper.find('.continuation-canvas__overview').exists()).toBe(false)
  })

  it('keeps delivery navigation and its overview on adopted pages', async () => {
    draft.chapterScript.value = { ...script }
    draft.pages.value = [makePage(1, '/first.png'), makePage(2), makePage(3, '/third.png')]
    const wrapper = await openDraft('delivery')
    const rail = wrapper.get('nav[aria-label="续写页面"]')
    expect(rail.findAll('.continuation-pages__item').map(item => item.text())).toEqual([
      expect.stringContaining('第 1 页'), expect.stringContaining('第 3 页'),
    ])
    await wrapper.get('button[aria-label="下一页"]').trigger('click')
    expect(wrapper.emitted('update:selectedPage')).toEqual([[3]])
    expect(wrapper.emitted('stage-change')).toBeUndefined()
    await button(wrapper, '整章总览').trigger('click')
    expect(wrapper.get('.continuation-canvas__overview').findAll('button')).toHaveLength(2)
  })

  it('keeps synchronization and destructive reset tied to the current draft', async () => {
    draft.chapterScript.value = { ...script }
    const wrapper = await openDraft('story')
    await button(wrapper, '同步分析数据').trigger('click')
    await flushPromises()
    expect(draft.syncAnalysisData).toHaveBeenCalledTimes(1)
    confirm.mockResolvedValueOnce(false)
    await button(wrapper, '清空续写草稿').trigger('click')
    await flushPromises()
    expect(api.clearContinuationData).not.toHaveBeenCalled()
    expect(confirm).toHaveBeenLastCalledWith(expect.objectContaining({ message: expect.stringContaining('连载笔记') }))
    draft.episode.value = 2
    await button(wrapper, '清空续写草稿').trigger('click')
    await flushPromises()
    expect(confirm).toHaveBeenLastCalledWith(expect.objectContaining({ message: expect.stringContaining('上一话') }))
    expect(api.clearContinuationData).toHaveBeenCalledExactlyOnceWith(draft.currentProject())
    expect(draft.initializeData).toHaveBeenCalledTimes(2)
  })

  it('does not clear an episode opened while the confirmation was on screen', async () => {
    draft.chapterScript.value = { ...script }
    draft.currentProject = () => draft.project.value
    const wrapper = await openDraft('story')
    confirm.mockImplementationOnce(async () => {
      draft.project.value = { ...draft.project.value, projectId: 'next-episode' }
      return true
    })
    await button(wrapper, '清空续写草稿').trigger('click')
    await flushPromises()
    expect(api.clearContinuationData).not.toHaveBeenCalled()
  })
})
