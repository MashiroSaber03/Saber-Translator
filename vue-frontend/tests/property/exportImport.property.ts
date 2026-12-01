import { readFileSync } from 'node:fs'

import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useExportImport } from '@/composables/useExportImport'
import { useImageStore } from '@/stores/imageStore'
import { useSettingsStore } from '@/stores/settings'
import { useTaskCenterStore } from '@/stores/taskCenterStore'
import { addTestImage } from '../helpers/imageFixtures'

const mocks = vi.hoisted(() => ({
  commitChapterTextImport: vi.fn(),
  createChapterExportJob: vi.fn(),
  getChapterTextExportUrl: vi.fn(),
  jobGet: vi.fn(),
  jobList: vi.fn(),
  jobSnapshot: vi.fn(),
  previewChapterTextImport: vi.fn(),
  triggerUrlDownload: vi.fn(),
  toast: {
    error: vi.fn(),
    info: vi.fn(),
    removeToast: vi.fn(),
    success: vi.fn(),
    warning: vi.fn(),
  },
}))

vi.mock('@/api/v2/translation', () => ({
  commitChapterTextImport: mocks.commitChapterTextImport,
  createChapterExportJob: mocks.createChapterExportJob,
  getChapterTextExportUrl: mocks.getChapterTextExportUrl,
  previewChapterTextImport: mocks.previewChapterTextImport,
}))

vi.mock('@/api/v2/jobs', async importOriginal => {
  const actual = await importOriginal<typeof import('@/api/v2/jobs')>()
  return {
    ...actual,
    jobsApi: {
      ...actual.jobsApi,
      get: mocks.jobGet,
      list: mocks.jobList,
      snapshot: mocks.jobSnapshot,
    },
  }
})

vi.mock('@/utils/browserDownload', () => ({
  triggerUrlDownload: mocks.triggerUrlDownload,
  withDownloadFileName: (url: string, filename: string) => (
    `${url}?download=1&filename=${encodeURIComponent(filename)}`
  ),
}))

vi.mock('@/utils/toast', () => ({
  useToast: () => mocks.toast,
}))

function seedChapter() {
  const store = useImageStore()
  addTestImage(store, '001.png', '/api/v2/assets/source-1', {
    chapterId: 'chapter-1',
    id: 'page-1',
    sourceAssetUrl: '/api/v2/assets/source-1',
  })
  addTestImage(store, '002.png', '/api/v2/assets/source-2', {
    chapterId: 'chapter-1',
    id: 'page-2',
    sourceAssetUrl: '/api/v2/assets/source-2',
  })
  return store
}

describe('backend-owned export/import contracts', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    mocks.getChapterTextExportUrl.mockImplementation((chapterId, format = 'json') => (
      `/api/v2/chapters/${chapterId}/text-export?format=${format}`
    ))
    mocks.toast.info.mockReturnValue(101)
    mocks.jobList.mockResolvedValue({ items: [], queuePaused: false, eventCursor: 0, workerOnline: true, executorBusy: false, waitingReason: null })
    mocks.jobSnapshot.mockResolvedValue({ items: [], queuePaused: false, workerOnline: true, executorBusy: false, waitingReason: null })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('downloads text from the backend export endpoint', () => {
    seedChapter()

    useExportImport().exportText()

    expect(mocks.getChapterTextExportUrl).toHaveBeenCalledWith('chapter-1', 'json')
    expect(mocks.triggerUrlDownload).toHaveBeenCalledWith(
      '/api/v2/chapters/chapter-1/text-export?format=json',
      'chapter-chapter-1-text.json',
    )
  })

  it('downloads LabelPlus text from the same backend export endpoint', () => {
    seedChapter()

    useExportImport().exportText('labelplus')

    expect(mocks.getChapterTextExportUrl).toHaveBeenCalledWith('chapter-1', 'labelplus')
    expect(mocks.triggerUrlDownload).toHaveBeenCalledWith(
      '/api/v2/chapters/chapter-1/text-export?format=labelplus',
      'chapter-chapter-1-labelplus.txt',
    )
    expect(mocks.toast.success).toHaveBeenCalledWith('LabelPlus 文本导出已开始')
  })

  it('previews text on the backend and commits only matched changed pages', async () => {
    seedChapter()
    const trackJob = vi.spyOn(useTaskCenterStore(), 'trackJob')
    const matchingPage = {
      baseDocumentRevision: 7,
      changes: [{
        bubbleId: 'bubble-1',
        differences: { translatedText: { after: '你好', before: 'hello' } },
        fields: { translatedText: '你好' },
      }],
      issues: [],
      pageId: 'page-1',
      sourceAssetId: 'source-1',
      sourceChecksum: 'sha256:source-1',
      status: 'match' as const,
    }
    mocks.previewChapterTextImport.mockResolvedValue({
      chapterId: 'chapter-1',
      conflictedPages: 1,
      matchedPages: 1,
      pages: [
        matchingPage,
        {
          ...matchingPage,
          baseDocumentRevision: null,
          changes: [],
          issues: ['revision_conflict'],
          pageId: 'page-2',
          status: 'conflict',
        },
      ],
    })
    mocks.commitChapterTextImport.mockResolvedValue({
      batchId: 'batch-1',
      jobIds: ['job-import-1'],
      status: 'queued',
    })

    const file = new File(['{}'], 'translation.json', { type: 'application/json' })
    await useExportImport().importText(file)

    expect(mocks.previewChapterTextImport).toHaveBeenCalledWith('chapter-1', file)
    expect(mocks.commitChapterTextImport).toHaveBeenCalledWith('chapter-1', [matchingPage])
    expect(trackJob).toHaveBeenCalledWith('job-import-1')
    expect(mocks.jobList).not.toHaveBeenCalled()
    expect(mocks.toast.success).toHaveBeenCalledWith(
      '已提交 1 页文本导入，可安全关闭页面；跳过 1 页冲突',
    )
  })

  it.each(['jpeg', 'png'] as const)('keeps the original basename for %s when the export preference is enabled', imageFormat => {
    const imageStore = seedChapter()
    const settingsStore = useSettingsStore()
    settingsStore.exportPreferences.preserveOriginalFilenames = true
    settingsStore.exportPreferences.imageFormat = imageFormat
    imageStore.updateCurrentImage({
      fileName: 'folder/001.jpg',
      translatedAssetUrl: '/api/v2/assets/translated-1',
    })

    useExportImport().downloadCurrentImage()

    expect(mocks.triggerUrlDownload).toHaveBeenCalledWith(
      `/api/v2/assets/translated-1?download=1&filename=001.${imageFormat === 'jpeg' ? 'jpg' : 'png'}&imageFormat=${imageFormat}`,
    )
  })

  it('does not report a committed import as failed when its targeted snapshot is unavailable', async () => {
    vi.useFakeTimers()
    seedChapter()
    mocks.previewChapterTextImport.mockResolvedValue({
      chapterId: 'chapter-1',
      conflictedPages: 0,
      matchedPages: 1,
      pages: [{
        baseDocumentRevision: 1,
        changes: [{ fields: { translatedText: '译文' } }],
        issues: [],
        pageId: 'page-1',
        sourceAssetId: 'source-1',
        sourceChecksum: 'sha256:source-1',
        status: 'match',
      }],
    })
    mocks.commitChapterTextImport.mockResolvedValue({
      batchId: 'batch-1',
      jobIds: ['job-import-1'],
      status: 'queued',
    })
    mocks.jobSnapshot.mockRejectedValue(new Error('snapshot unavailable'))

    await useExportImport().importText(new File(['{}'], 'translation.json'))
    await vi.runAllTimersAsync()

    expect(mocks.toast.success).toHaveBeenCalledWith(
      '已提交 1 页文本导入，可安全关闭页面',
    )
    expect(mocks.toast.error).not.toHaveBeenCalled()
  })

  it('serializes text import selection while preview is in flight', async () => {
    seedChapter()
    let resolvePreview!: (value: {
      chapterId: string
      conflictedPages: number
      matchedPages: number
      pages: never[]
    }) => void
    mocks.previewChapterTextImport.mockReturnValueOnce(new Promise(resolve => {
      resolvePreview = resolve
    }))
    const exportImport = useExportImport()
    const first = exportImport.importText(new File(['{}'], 'first.json'))
    await Promise.resolve()

    await exportImport.importText(new File(['{}'], 'second.json'))
    expect(mocks.previewChapterTextImport).toHaveBeenCalledTimes(1)
    expect(mocks.toast.info).toHaveBeenCalledWith('已有文本导入正在处理')

    resolvePreview({
      chapterId: 'chapter-1',
      conflictedPages: 0,
      matchedPages: 0,
      pages: [],
    })
    await first
  })

  it('creates a durable backend export and downloads its artifact', async () => {
    seedChapter()
    mocks.createChapterExportJob.mockResolvedValue({
      batchId: 'batch-export',
      jobIds: ['job-export-1'],
      status: 'queued',
    })
    mocks.jobGet.mockResolvedValue({
      artifacts: [{
        assetId: 'asset-export',
        expiresAt: null,
        kind: 'chapter_export',
        url: '/api/v2/assets/asset-export',
      }],
      id: 'job-export-1',
      progress: { completedItems: 2, failedItems: 0, totalItems: 2 },
      status: 'completed',
    })
    mocks.jobList.mockResolvedValue({
      items: [{
            jobId: 'job-export-1',
            progress: { completedItems: 2, failedItems: 0, totalItems: 2 },
            status: 'completed',
          }],
    })

    await useExportImport().downloadAllImages('cbz')

    expect(mocks.createChapterExportJob).toHaveBeenCalledWith('chapter-1', {
      format: 'cbz',
      preserveOriginalFilenames: false,
      pageIds: ['page-1', 'page-2'],
      imageFormat: 'jpeg',
    })
    expect(mocks.jobGet).toHaveBeenCalledWith('job-export-1')
    expect(mocks.triggerUrlDownload).toHaveBeenCalledWith(
      '/api/v2/assets/asset-export?download=1&filename=chapter-export.cbz',
    )
    expect(mocks.toast.removeToast).toHaveBeenCalledWith(101)
  })

  it('contains no browser-side payload generation or legacy download sessions', () => {
    const source = readFileSync('src/composables/useExportImport.ts', 'utf8')

    expect(source).not.toContain('executeRender')
    expect(source).not.toContain('FileReader')
    expect(source).not.toContain('readAsDataURL')
    expect(source).not.toContain('downloadStartSession')
    expect(source).not.toContain('exportTextToJson')
    expect(source).not.toContain('WatchStopHandle')
    expect(source).not.toContain('30 * 60')
    expect(source).not.toContain('Math.round(complete / total')
    expect(source).toContain('complete / total * 90 + 5')
    expect(source).toContain('createChapterExportJob')
    expect(source).toContain('previewChapterTextImport')
    expect(source).toContain('taskCenterStore.waitForJob')
  })
})
