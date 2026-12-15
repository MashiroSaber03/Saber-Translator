import { mount, flushPromises } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { reactive } from 'vue'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import EditWorkspace from '@/components/edit/EditWorkspace.vue'
import FineEditor from '@/components/edit/FineEditor.vue'
import type { LayerStyleRecipe } from '@/api/v2/content'
import { useImageStore } from '@/stores/imageStore'
import { useSettingsStore } from '@/stores/settings'
import { useProductConfirmState } from '@/composables/useProductConfirm'
import { addTestImage } from '../helpers/imageFixtures'

const mocks = vi.hoisted(() => ({
  get: vi.fn(), document: vi.fn(), register: vi.fn(), queue: vi.fn(), flush: vi.fn(),
  save: vi.fn(), queueOrdinary: vi.fn(), discard: vi.fn(),
  render: vi.fn(), repair: vi.fn(), wait: vi.fn(), port: vi.fn(), download: vi.fn(),
}))
vi.mock('vue-router', async importOriginal => ({
  ...await importOriginal<typeof import('vue-router')>(),
  onBeforeRouteLeave: vi.fn(), onBeforeRouteUpdate: vi.fn(),
}))
vi.mock('@/api/client', () => ({ apiClient: { get: mocks.get } }))
vi.mock('@/api/v2/content', async importOriginal => ({
  ...await importOriginal<typeof import('@/api/v2/content')>(),
  getPageDocument: mocks.document,
}))
vi.mock('@/api/v2/operations', () => ({ createMaskRepair: mocks.repair, waitForOperation: mocks.wait }))
vi.mock('@/utils/browserDownload', () => ({ triggerBlobDownload: mocks.download }))
vi.mock('@/composables/useEditRender', async () => {
  const { ref } = await import('vue')
  return { useEditRender: () => {
    const renderError = ref('')
    return {
      renderError, isRendering: ref(false), slowPreview: ref(false),
      refreshRenderedImage: async () => {
        renderError.value = ''
        const result = await mocks.render()
        if (result === false) renderError.value = '后端渲染失败'
        return result
      },
    }
  } }
})
vi.mock('@/services/pageDocumentPersistence', () => ({
  discardPageDocument: mocks.discard,
  flushPageDocument: mocks.flush, hasPendingPageDocument: () => false,
  queueEditorDocumentSave: mocks.queue, registerPageDocument: mocks.register,
  registerPageEditor: mocks.port, saveEditorDocument: mocks.save, queuePageDocumentSave: mocks.queueOrdinary,
}))

let wrappers: ReturnType<typeof mount>[] = []
beforeEach(() => {
  vi.resetAllMocks()
  setActivePinia(createPinia())
  addTestImage(useImageStore(), 'manga.png', '/source', {
    id: 'page', chapterId: 'chapter', documentRevision: 4, bubbleStates: [], width: 200, height: 200,
  })
  mocks.get.mockResolvedValue({ items: [] })
  mocks.document.mockResolvedValue({ pageId: 'page', chapterId: 'chapter', documentRevision: 4 })
  mocks.register.mockImplementation(document => {
    useImageStore().updateCurrentImage({ documentRevision: document.documentRevision })
    return []
  })
  mocks.port.mockReturnValue(vi.fn())
  mocks.queue.mockResolvedValue(undefined)
  mocks.flush.mockResolvedValue(undefined)
  mocks.discard.mockReturnValue(true)
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
    ok: true, headers: new Headers({ 'X-Document-Revision': '4' }),
    arrayBuffer: async () => new ArrayBuffer(1),
  }))
})

afterEach(() => {
  for (const wrapper of wrappers) wrapper.unmount()
  wrappers = []
  vi.unstubAllGlobals()
})

async function editor(ready = true) {
  const wrapper = mount(FineEditor, {
    props: { pageId: 'page', active: true, inpaintMethod: 'solid', fillColor: '#ffffff' },
    attachTo: document.body,
  })
  wrappers.push(wrapper)
  const frame = wrapper.get('iframe').element as HTMLIFrameElement
  return { wrapper, frame, ...await connectCanvas(frame, ready) }
}

async function connectCanvas(frame: HTMLIFrameElement, ready = true) {
  let revision = 4
  let selectionError: string | undefined
  let replaceError: string | undefined
  const beforeSaved = vi.fn()
  const send = vi.spyOn(frame.contentWindow!, 'postMessage').mockImplementation(message => {
    const request = message.payload
    queueMicrotask(() => {
      if (request.op === 'saved') beforeSaved()
      window.dispatchEvent(new MessageEvent('message', {
        origin: location.origin, source: frame.contentWindow,
        data: { saberEditor: true, requestId: request.requestId, revision,
          ...(request.op === 'catalog' ? { fontIds: [request.defaultFontId] } : {}),
          ...(request.op === 'snapshot' ? { bytes: new Uint8Array([1]) } : {}),
          ...(request.op === 'font' ? { font: { family: 'Inter', fontStyle: 'SemiBold', postscriptName: 'Inter-SemiBold', weight: 600, italic: false } } : {}),
          ...(request.op === 'selection' ? { error: selectionError, bytes: new Uint8Array([1]) } : {}),
          ...(request.op === 'replace' ? { error: replaceError } : {}),
        },
      }))
    })
  })
  if (ready) window.dispatchEvent(new MessageEvent('message', {
    origin: location.origin, source: frame.contentWindow, data: { saberEditor: true, event: 'ready' },
  }))
  await flushPromises()
  return { send, beforeSaved, revise: (value: number) => { revision = value },
    failReplace: (error?: string) => { replaceError = error },
    failSelection: (error?: string) => { selectionError = error } }
}

describe('ordinary and fine editor handoff', () => {
  async function workspace() {
    let revision = 5
    const documentAtHead = () => ({ pageId: 'page', chapterId: 'chapter', documentRevision: revision, bubbles: [] })
    const images = useImageStore()
    images.updateCurrentImage({ documentRevision: revision })
    mocks.document.mockImplementation(async () => documentAtHead())
    vi.mocked(fetch).mockImplementation(async () => new Response(new ArrayBuffer(revision), {
      headers: { 'X-Document-Revision': String(revision) },
    }))
    mocks.queue.mockImplementation(async () => images.updateCurrentImage({ documentRevision: ++revision }))
    mocks.save.mockImplementation(async () => {
      revision++
      return { document: documentAtHead() }
    })
    const wrapper = mount(EditWorkspace, {
      attachTo: document.body,
      global: { stubs: {
        EditToolbar: { template: '<div><slot name="workspace-tools" /></div>' },
        EditThumbnailPanel: true, EditImageComparison: true,
      } },
    })
    wrappers.push(wrapper)
    await flushPromises()
    async function switchMode(fine: boolean) {
      const toolbar = fine ? wrapper : wrapper.get('.fine-editor')
      const label = fine ? '精细编辑' : '普通编辑'
      await toolbar.findAll('.edit-workspace__modes button').find(button => button.text() === label)!.trigger('click')
      await flushPromises()
    }
    const enter = async () => {
      await switchMode(true)
      return connectCanvas(wrapper.get('iframe').element as HTMLIFrameElement)
    }
    const undo = wrapper.get('[aria-label="撤销页面操作"]')
    const redo = wrapper.get('[aria-label="重做页面操作"]')
    return { wrapper, enter, switchMode, undo, redo, remoteEdit: () => { revision++ } }
  }

  it('never writes the old page over a newer CLI document loaded in fine editing', async () => {
    const { enter, switchMode, undo, redo, remoteEdit } = await workspace()
    remoteEdit()
    await enter()
    expect(useImageStore().currentImage?.documentRevision).toBe(6)
    expect(mocks.render).toHaveBeenCalledOnce()
    await switchMode(false)
    expect(fetch).toHaveBeenCalledTimes(2)
    expect(mocks.queue).not.toHaveBeenCalled()
    await undo.trigger('click')
    await flushPromises()
    expect(mocks.save).not.toHaveBeenCalled()
    expect(undo.attributes('disabled')).toBeDefined()
    expect(redo.attributes('disabled')).toBeDefined()
  })

  it('waits for matching native bytes before adopting a remote revision on retry', async () => {
    const { wrapper, enter, switchMode, remoteEdit, undo } = await workspace()
    remoteEdit()
    vi.mocked(fetch).mockResolvedValueOnce(new Response('stale', { headers: { 'X-Document-Revision': '5' } }))
    await enter()
    const fine = wrapper.getComponent(FineEditor)
    expect(fine.emitted('remote-base')).toBeUndefined()
    expect(useImageStore().currentImage?.documentRevision).toBe(5)
    expect(mocks.render).not.toHaveBeenCalled()
    await fine.findAll('button').find(button => button.text() === '重试')!.trigger('click')
    await flushPromises()
    expect(fine.emitted('remote-base')).toHaveLength(1)
    expect(useImageStore().currentImage?.documentRevision).toBe(6)
    await switchMode(false)
    expect(undo.attributes('disabled')).toBeDefined()
    expect(mocks.save).not.toHaveBeenCalled()
  })

  it('rechecks a cached canvas and keeps the CLI document as the undo base for subsequent fine edits', async () => {
    const { enter, switchMode, undo, redo, remoteEdit } = await workspace()
    const { send, revise } = await enter()
    await switchMode(false)
    remoteEdit()
    await switchMode(true)
    expect(useImageStore().currentImage?.documentRevision).toBe(6)
    expect(send.mock.calls.filter(([message]) => message.payload.op === 'open')).toHaveLength(2)
    revise(5)
    await switchMode(false)
    await undo.trigger('click')
    await flushPromises()
    expect(mocks.save).toHaveBeenCalledWith('page', 7, expect.objectContaining({ size: 6 }), expect.objectContaining({ documentRevision: 6 }))
    expect(undo.attributes('disabled')).toBeDefined()
    await redo.trigger('click')
    await flushPromises()
    expect(mocks.save.mock.calls[1]![3].documentRevision).toBe(7)
  })

  it('retires a hidden canvas when the ordinary conflict handler already adopted the remote base', async () => {
    const { wrapper, enter, switchMode, remoteEdit, undo } = await workspace()
    await enter()
    await switchMode(false)
    const previous = wrapper.get('iframe').element
    const historyPort = mocks.port.mock.calls.at(-1)![1]
    remoteEdit()
    const latest = await mocks.document('page')
    await historyPort.captureBase(latest)
    mocks.register(latest)
    const { send } = await enter()
    expect(wrapper.get('iframe').element).not.toBe(previous)
    expect(send.mock.calls.some(([message]) => message.payload.op === 'open')).toBe(true)
    await switchMode(false)
    expect(undo.attributes('disabled')).toBeDefined()
    expect(mocks.save).not.toHaveBeenCalled()
  })

  it('does not load over a draft that is still dirty at handoff', async () => {
    const { wrapper, enter, remoteEdit } = await workspace()
    remoteEdit()
    useImageStore().updateCurrentImage({ hasUnsavedChanges: true })
    const { send } = await enter()
    expect(wrapper.get('iframe').attributes()).toHaveProperty('inert')
    expect(send.mock.calls.some(([message]) => message.payload.op === 'open')).toBe(false)
    expect(useImageStore().currentImage).toMatchObject({ documentRevision: 5, hasUnsavedChanges: true })
    expect(mocks.register).toHaveBeenCalledOnce()
    expect(mocks.save).not.toHaveBeenCalled()
  })

  it('keeps a draft that arrives while the canvas acknowledges a remote document', async () => {
    const { wrapper, enter, switchMode, remoteEdit } = await workspace()
    const { beforeSaved } = await enter()
    await switchMode(false)
    remoteEdit()
    beforeSaved.mockImplementationOnce(() => useImageStore().updateCurrentImage({ hasUnsavedChanges: true }))
    await switchMode(true)
    expect(useImageStore().currentImage).toMatchObject({ documentRevision: 5, hasUnsavedChanges: true })
    expect(wrapper.get('iframe').attributes()).toHaveProperty('inert')
    expect(wrapper.getComponent(FineEditor).emitted('remote-base')).toBeUndefined()
  })

  it('preserves local undo and redo across mode switches without a remote edit', async () => {
    const { enter, switchMode, undo, redo } = await workspace()
    const { send, revise } = await enter()
    revise(5)
    await switchMode(false)
    await undo.trigger('click')
    await flushPromises()
    expect(mocks.save.mock.calls[0]![3].documentRevision).toBe(5)
    await switchMode(true)
    expect(send.mock.calls.some(([message]) => message.payload.op === 'replace')).toBe(true)
    await switchMode(false)
    await redo.trigger('click')
    await flushPromises()
    expect(mocks.save.mock.calls[1]![3].documentRevision).toBe(6)
  })
})

describe('fine editor page lifecycle', () => {
  it('sends reactive reference-style favorites as plain data to the canvas and saves the edit', async () => {
    const { wrapper, send, revise } = await editor()
    const recipe: LayerStyleRecipe = reactive({ fillOpacity: 0, effects: [{ kind: 'stroke',
      params: { color: '#112233', size: 5, position: 'outside', opacity: 100 } }] })
    revise(5)
    expect(await wrapper.vm.applyLayerStyle(recipe)).toBe(true)
    const [message] = send.mock.calls.find(([entry]) => entry.payload.command === 'style.presets.apply')!
    expect(structuredClone(message.payload.params)).toEqual({ recipe })
    expect(mocks.queue).toHaveBeenCalledWith('page', 5)
  })

  it('keeps a render failure visible after a manual save and retries output without saving twice', async () => {
    const { wrapper, revise } = await editor()
    revise(5)
    mocks.render.mockResolvedValueOnce(false).mockResolvedValueOnce(true)
    await (wrapper.vm as unknown as { saveNow: () => Promise<void> }).saveNow()
    expect(wrapper.get('[role="status"]').text()).toContain('后端渲染失败')
    // The engine normally acknowledges the new revision through its saved reply.
    revise(4)
    await (wrapper.vm as unknown as { saveNow: () => Promise<void> }).saveNow()
    expect(mocks.queue).toHaveBeenCalledOnce()
    expect(mocks.render).toHaveBeenCalledTimes(2)
    expect(wrapper.get('[role="status"]').text()).not.toContain('后端渲染失败')
  })
  it('shows a canvas startup failure and reloads the canvas when retried', async () => {
    const { wrapper, frame } = await editor(false)
    window.dispatchEvent(new MessageEvent('message', {
      origin: location.origin, source: frame.contentWindow,
      data: { saberEditor: true, event: 'error', error: 'WebGL2 unavailable' },
    }))
    await flushPromises()
    expect(wrapper.text()).toContain('WebGL2 unavailable')
    expect(wrapper.text()).not.toContain('正在准备精细编辑')
    expect(wrapper.emitted('busy')?.at(-1)).toEqual([false])
    expect(frame.hasAttribute('inert')).toBe(true)
    const reload = vi.spyOn(frame, 'src', 'set').mockImplementation(() => {})
    await wrapper.findAll('button').find(button => button.text() === '重试')!.trigger('click')
    expect(reload).toHaveBeenCalledWith('/photocraft/index.html')
    window.dispatchEvent(new MessageEvent('message', {
      origin: location.origin, source: frame.contentWindow,
      data: { saberEditor: true, event: 'ready' },
    }))
    await flushPromises()
    expect(wrapper.text()).not.toContain('WebGL2 unavailable')
    expect(frame.hasAttribute('inert')).toBe(false)
    expect(wrapper.emitted('document-loaded')).toEqual([['page']])
    expect(mocks.queue).not.toHaveBeenCalled()
  })

  it('uses the project downloader only for exports from its own canvas', async () => {
    const { frame } = await editor()
    const exported = { saberEditor: true, event: 'download', filename: 'page.png', bytes: new Uint8Array([1,2,3]) }
    for (const [origin, source] of [['https://example.invalid', frame.contentWindow], [location.origin, window], [location.origin, frame.contentWindow]] as const) {
      window.dispatchEvent(new MessageEvent('message', { origin, source, data: exported }))
    }
    expect(mocks.download).toHaveBeenCalledOnce()
    const [blob, name] = mocks.download.mock.calls[0]!
    expect(name).toBe('page.png')
    expect(blob.size).toBe(3)
    expect(mocks.queue).not.toHaveBeenCalled()
  })

  it('fetches a new family once on demand and waits for it before snapshotting', async () => {
    const fonts = ['Used', 'Other'].map(id => ({ id, url: '/' + id, isDefault: false, style: { font_family: id } }))
    mocks.get.mockImplementation(async (url: string) => url === '/api/v2/editor/fonts' ? { items: fonts } : new ArrayBuffer(1))
    mocks.document.mockResolvedValue({ pageId: 'page', documentRevision: 4, defaultFontId: 'Used' })
    const { frame, send } = await editor()
    expect(mocks.get.mock.calls.map(([url]) => url)).toEqual(['/api/v2/editor/fonts', '/Used'])
    const catalog = send.mock.calls.find(([m]) => m.payload.op === 'catalog')![0].payload
    expect(catalog.fonts.map((f: { style: unknown }) => f.style)).toEqual(fonts.map(f => f.style))
    let deliver!: (value: ArrayBuffer) => void
    mocks.get.mockReturnValueOnce(new Promise<ArrayBuffer>(resolve => { deliver = resolve }))
    const message = { saberEditor: true, event: 'fonts', families: ['Other'] }
    for (let i = 0; i < 2; i++) {
      window.dispatchEvent(new MessageEvent('message', { origin: location.origin, source: frame.contentWindow, data: message }))
    }
    const saving = mocks.port.mock.calls[0]![1].save(4)
    await flushPromises()
    expect(send.mock.calls.some(([m]) => m.payload.op === 'snapshot')).toBe(false)
    deliver(new ArrayBuffer(1))
    await saving
    expect(mocks.get.mock.calls.filter(([url]) => url === '/Other')).toHaveLength(1)
    expect(send.mock.calls.filter(([m]) => m.payload.family === 'Other')).toHaveLength(1)
    expect(send.mock.calls.slice(-3).map(([m]) => m.payload.op)).toEqual(['font', 'snapshot', 'saved'])
  })

  it('retries only failed preview fonts without reopening the page or replaying an edit', async () => {
    const fonts = ['Regular', 'Bold'].map(id => ({ id, url: '/' + id, style: { font_family: 'Family' } }))
    let offline = true
    mocks.get.mockImplementation(async (url: string) => {
      if (url === '/api/v2/editor/fonts') return { items: fonts }
      if (offline && url === '/Bold') throw new Error('503')
      return new ArrayBuffer(1)
    })
    const { wrapper, frame, send } = await editor()
    const requestFont = () => window.dispatchEvent(new MessageEvent('message', {
      origin: location.origin, source: frame.contentWindow,
      data: { saberEditor: true, event: 'fonts', families: ['Family'] },
    }))
    requestFont()
    await flushPromises()
    expect(wrapper.text()).toContain('字体预览加载失败')
    requestFont()
    await flushPromises()
    offline = false
    await wrapper.findAll('button').find(button => button.text() === '重试')!.trigger('click')
    await flushPromises()
    expect(mocks.get.mock.calls.map(([url]) => url)).toEqual(['/api/v2/editor/fonts', '/Regular', '/Bold', '/Bold'])
    expect(send.mock.calls.filter(([m]) => m.payload.op === 'font')).toHaveLength(2)
    expect(wrapper.text()).not.toContain('重试')
    expect(wrapper.emitted('document-loaded')).toEqual([['page']])
    expect(mocks.queue).not.toHaveBeenCalled()
  })

  it('refreshes added fonts on loading another page and reuses previously registered files', async () => {
    let added = false
    mocks.get.mockImplementation(async (url: string) => url === '/api/v2/editor/fonts'
      ? { items: [{ id: 'font-bold', url: '/font-bold', isDefault: true, style: { font_family: 'Inter' } },
          ...(added ? [{ id: 'font-new', url: '/font-new', isDefault: false, style: { font_family: 'New' } }] : [])] } : new ArrayBuffer(1))
    mocks.document.mockResolvedValue({ pageId: 'page', chapterId: 'chapter', documentRevision: 4, defaultFontId: 'font-bold' })
    const { wrapper, send } = await editor()
    added = true
    mocks.document.mockResolvedValue({ pageId: 'next-page', chapterId: 'chapter', documentRevision: 4, defaultFontId: 'font-new' })
    await wrapper.setProps({ pageId: 'next-page' })
    await flushPromises()
    expect(mocks.get.mock.calls.filter(([url]) => url === '/font-bold')).toHaveLength(1)
    expect(mocks.get.mock.calls.filter(([url]) => url === '/font-new')).toHaveLength(1)
    expect(send.mock.calls.filter(([message]) => message.payload.op === 'font')).toHaveLength(2)
    expect(send.mock.calls.some(([message]) => message.payload.op === 'bubbles')).toBe(false)
  })

  it('uses one fixed dark palette and ignores site theme changes without saving or reopening', async () => {
    const root = document.documentElement
    const before = root.style.cssText
    root.style.setProperty('--color-surface-inverse', '#1a1a2e')
    root.style.setProperty('--color-surface-inverse-canvas', '#0d1b2a')
    root.style.setProperty('--color-surface-inverse-depth', '#0f0f23')
    root.style.setProperty('--color-surface-inverse-raised', '#2d2d44')
    root.style.setProperty('--color-text-inverse', '#fff')
    root.style.setProperty('--color-surface-brand', '#6366f1')
    root.style.setProperty('--color-status-error-bright', '#ff6b6b')
    root.style.setProperty('--color-status-warning-bright', '#ffc800')
    root.style.setProperty('--radius-md', '8px')
    root.style.setProperty('--radius-lg', '12px')
    try {
      const { wrapper, send } = await editor()
      expect(wrapper.emitted('document-loaded')).toEqual([['page']])
      const themes = () => send.mock.calls.map(([message]) => message.payload).filter(payload => payload.op === 'theme')
      expect(themes()).toHaveLength(1)
      expect(themes()[0]).toMatchObject({ colors: {
        surface: '#1a1a2e', canvas: '#0d1b2a', background: '#0f0f23', field: '#2d2d44',
        text: '#ffffff', accent: '#6366f1', danger: '#ff6b6b', warning: '#ffc800',
      }, radius: 8, radiusLarge: 12 })
      expect(themes()[0]).not.toHaveProperty('dark')
      useSettingsStore().setTheme('dark')
      await flushPromises()
      expect(themes()).toHaveLength(1)
      await wrapper.setProps({ active: false })
      useSettingsStore().setTheme('light')
      await flushPromises()
      expect(themes()).toHaveLength(1)
      await wrapper.setProps({ active: true })
      await flushPromises()
      expect(themes()).toHaveLength(1)
      expect(send.mock.calls.filter(([message]) => message.payload.op === 'open')).toHaveLength(1)
      expect(mocks.queue).not.toHaveBeenCalled()
    } finally {
      root.style.cssText = before
      useSettingsStore().setTheme('light')
    }
  })

  it('locks the previous canvas after a failed load and retries loading instead of saving it', async () => {
    vi.mocked(fetch).mockRejectedValueOnce(new Error('load offline'))
    const { wrapper, frame, send } = await editor()
    expect(wrapper.text()).toContain('load offline')
    expect(frame.hasAttribute('inert')).toBe(true)
    await wrapper.findAll('button').find(button => button.text() === '重试')!.trigger('click')
    await flushPromises()
    expect(frame.hasAttribute('inert')).toBe(false)
    expect(send.mock.calls.some(([message]) => message.payload.op === 'open')).toBe(true)
    expect(mocks.port).toHaveBeenCalledWith('page', expect.any(Object))
    expect(mocks.queue).not.toHaveBeenCalled()
  })

  it('does not write a new page revision for a save with no edits', async () => {
    const { wrapper } = await editor()
    await wrapper.findAll('button').find(button => button.text() === '保存')!.trigger('click')
    await flushPromises()
    expect(mocks.queue).not.toHaveBeenCalled()
    expect(mocks.flush).toHaveBeenCalledWith('page')
  })

  it('ignores a failed obsolete load after another page is ready', async () => {
    let fail!: (reason: Error) => void
    mocks.document.mockImplementationOnce(() => new Promise((_resolve, reject) => { fail = reject }))
    const { wrapper, frame } = await editor()
    mocks.document.mockResolvedValue({ pageId: 'next-page', chapterId: 'chapter', documentRevision: 4 })
    await wrapper.setProps({ pageId: 'next-page' })
    await flushPromises()
    expect(frame.hasAttribute('inert')).toBe(false)
    fail(new Error('obsolete page failed'))
    await flushPromises()
    expect(frame.hasAttribute('inert')).toBe(false)
    expect(wrapper.text()).not.toContain('obsolete page failed')
    expect(wrapper.emitted('document-loaded')).toEqual([['next-page']])
  })

  it.each(['button', 'shortcut'])('keeps a failed %s save in the canvas and retries the same editor state', async source => {
    const { wrapper, frame, send, revise } = await editor()
    revise(5)
    mocks.queue.mockRejectedValueOnce(new Error('disk full'))
    mocks.flush.mockRejectedValueOnce(new Error('disk full'))
    if (source === 'button') {
      await wrapper.findAll('button').find(button => button.text() === '保存')!.trigger('click')
    } else {
      window.dispatchEvent(new MessageEvent('message', {
        origin: location.origin, source: frame.contentWindow,
        data: { saberEditor: true, event: 'save' },
      }))
    }
    await flushPromises()
    expect(wrapper.text()).toContain('disk full')
    await wrapper.findAll('button').find(button => button.text() === '重试')!.trigger('click')
    await flushPromises()
    expect(mocks.queue).toHaveBeenCalledTimes(2)
    expect(send.mock.calls.filter(([message]) => message.payload.op === 'open')).toHaveLength(1)
    expect(wrapper.text()).not.toContain('disk full')
  })

  it('keeps a conflicted canvas until a matching new project is available and explicitly accepted', async () => {
    const { wrapper, revise, send } = await editor()
    const dialog = useProductConfirmState()
    const click = async (label: string) => {
      await wrapper.findAll('button').find(button => button.text() === label)!.trigger('click')
      await flushPromises()
    }
    const conflict = Object.assign(new Error('revision changed'), { code: 'revision_conflict' })
    revise(5)
    mocks.queue.mockRejectedValueOnce(conflict)
    mocks.flush.mockRejectedValue(conflict)
    await click('保存')
    expect(wrapper.text()).toContain('保存冲突')
    await click('下载草稿')
    expect(mocks.download).toHaveBeenCalledWith(expect.objectContaining({ size: 1 }), 'page.pcraft')
    const latest = { pageId: 'page', chapterId: 'chapter', documentRevision: 6 }
    mocks.document.mockResolvedValue(latest)
    await click('处理冲突')
    expect(dialog.activeConfirm.value?.message).toContain('草稿')
    dialog.cancelActive()
    await flushPromises()
    expect(mocks.discard).not.toHaveBeenCalled()
    await click('处理冲突')
    dialog.confirmActive()
    await flushPromises()
    // GET document returned revision 6, the file is still for revision 4.
    expect(mocks.discard).not.toHaveBeenCalled()
    expect(wrapper.text()).toContain('下载草稿')
    expect(wrapper.get('iframe').attributes('inert')).toBeUndefined()
    vi.mocked(fetch).mockResolvedValue(new Response(new ArrayBuffer(7), { headers: { 'X-Document-Revision': '6' } }))
    await click('处理冲突')
    dialog.confirmActive()
    await flushPromises()
    expect(mocks.discard).toHaveBeenCalledExactlyOnceWith('page')
    expect(mocks.register).toHaveBeenLastCalledWith(latest)
    expect(mocks.queue).toHaveBeenCalledTimes(1)
    expect(send.mock.calls.filter(([message]) => message.payload.op === 'open')).toHaveLength(2)
    expect(wrapper.emitted('remote-base')?.[0]).toEqual([latest, expect.objectContaining({ size: 7 })])
    expect(wrapper.text()).not.toContain('处理冲突')
  })

  it('retries a temporary page lock on the original base without discarding the canvas', async () => {
    const { wrapper, revise } = await editor()
    revise(5)
    mocks.queue.mockRejectedValueOnce(Object.assign(new Error('busy'), { code: 'revision_conflict' }))
    for (const label of ['保存', '处理冲突']) {
      await wrapper.findAll('button').find(button => button.text() === label)!.trigger('click')
      await flushPromises()
    }
    expect(mocks.queue).toHaveBeenCalledTimes(2)
    expect(mocks.discard).not.toHaveBeenCalled()
    expect(wrapper.text()).not.toContain('处理冲突')
  })

  it('allows repair during autosave but waits for the existing save queue before executing', async () => {
    const { wrapper, frame, revise } = await editor()
    revise(5)
    let completeSave!: () => void
    mocks.queue.mockReturnValue(new Promise<void>(resolve => { completeSave = resolve }))
    mocks.repair.mockResolvedValue({ operationId: 'repair' })
    mocks.get.mockResolvedValue(new ArrayBuffer(1))
    window.dispatchEvent(new MessageEvent('message', {
      origin: location.origin, source: frame.contentWindow,
      data: { saberEditor: true, event: 'changed', pageId: 'page', revision: 5 },
    }))
    await flushPromises()
    expect(wrapper.text()).toContain('正在保存')
    const repair = wrapper.findAll('button').find(button => button.text() === '修复选区')!
    expect(repair.attributes('disabled')).toBeUndefined()
    await repair.trigger('click')
    await flushPromises()
    expect(mocks.repair).not.toHaveBeenCalled()
    completeSave()
    await flushPromises()
    expect(mocks.flush).toHaveBeenCalledWith('page')
    expect(mocks.repair).toHaveBeenCalledOnce()
  })

  it('adopts the repaired revision before the existing render path runs', async () => {
    const { wrapper } = await editor()
    mocks.repair.mockResolvedValue({ operationId: 'repair' })
    mocks.get.mockResolvedValue(new ArrayBuffer(1))
    mocks.document.mockResolvedValue({ pageId: 'page', chapterId: 'chapter', documentRevision: 5 })
    mocks.render.mockImplementation(async () => {
      expect(useImageStore().currentImage?.documentRevision).toBe(5)
    })
    await wrapper.findAll('button').find(button => button.text() === '修复选区')!.trigger('click')
    await flushPromises()
    expect(mocks.render).toHaveBeenCalledOnce()
    expect(mocks.repair).toHaveBeenCalledWith('page', expect.any(Blob), { method: 'solid', fillColor: '#ffffff', baseRevision: 4 })
    expect(wrapper.get('iframe').attributes()).not.toHaveProperty('inert')
  })

  it('clears the previous render failure when the selection repair renders successfully', async () => {
    const { wrapper, revise } = await editor()
    revise(5)
    mocks.render.mockResolvedValueOnce(false).mockResolvedValueOnce(true)
    mocks.repair.mockResolvedValue({ operationId: 'repair' })
    mocks.get.mockResolvedValue(new ArrayBuffer(1))
    mocks.document.mockResolvedValue({ pageId: 'page', chapterId: 'chapter', documentRevision: 6 })

    await wrapper.findAll('button').find(button => button.text() === '修复选区')!.trigger('click')
    await flushPromises()

    expect(mocks.render).toHaveBeenCalledTimes(2)
    expect(wrapper.get('[role="status"]').text()).toBe('已自动保存')
  })

  it('does not autosave canvas notifications while a repair owns the document', async () => {
    const { wrapper, frame, revise } = await editor()
    let complete!: () => void
    mocks.repair.mockResolvedValue({ operationId: 'repair' })
    mocks.wait.mockReturnValue(new Promise<void>(resolve => { complete = resolve }))
    mocks.get.mockResolvedValue(new ArrayBuffer(1))
    const changed = (revision: number) => window.dispatchEvent(new MessageEvent('message', {
      origin: location.origin, source: frame.contentWindow,
      data: { saberEditor: true, event: 'changed', pageId: 'page', revision },
    }))
    await wrapper.findAll('button').find(button => button.text() === '修复选区')!.trigger('click')
    await flushPromises()
    expect(frame.hasAttribute('inert')).toBe(true)
    changed(5)
    window.dispatchEvent(new MessageEvent('message', {
      origin: location.origin, source: frame.contentWindow,
      data: { saberEditor: true, event: 'save' },
    }))
    await flushPromises()
    expect(mocks.queue).not.toHaveBeenCalled()
    mocks.document.mockResolvedValue({ pageId: 'page', chapterId: 'chapter', documentRevision: 5 })
    revise(5)
    complete()
    await flushPromises()
    expect(wrapper.text()).not.toContain('正在修复')
    expect(useImageStore().currentImage?.documentRevision).toBe(5)
    changed(6)
    await flushPromises()
    expect(mocks.queue).toHaveBeenCalledExactlyOnceWith('page', 6)
  })

  it('keeps a committed repair and reloads instead of saving a stale canvas after replacement fails', async () => {
    const { wrapper, frame, failReplace } = await editor()
    mocks.repair.mockResolvedValue({ operationId: 'repair' })
    mocks.get.mockImplementation(async (url: string) => url === '/api/v2/editor/fonts'
      ? { items: [] } : new ArrayBuffer(1))
    mocks.document.mockResolvedValue({ pageId: 'page', chapterId: 'chapter', documentRevision: 5 })
    failReplace('canvas response timed out')
    await wrapper.findAll('button').find(button => button.text() === '修复选区')!.trigger('click')
    await flushPromises()
    expect(wrapper.text()).toContain('canvas response timed out')
    expect(frame.hasAttribute('inert')).toBe(true)
    expect(useImageStore().currentImage?.documentRevision).toBe(5)
    expect(mocks.render).toHaveBeenCalledOnce()
    window.dispatchEvent(new MessageEvent('message', {
      origin: location.origin, source: frame.contentWindow,
      data: { saberEditor: true, event: 'changed', pageId: 'page', revision: 6 },
    }))
    await flushPromises()
    expect(mocks.queue).not.toHaveBeenCalled()
    failReplace()
    vi.mocked(fetch).mockResolvedValue({
      ok: true, headers: new Headers({ 'X-Document-Revision': '5' }),
      arrayBuffer: async () => new ArrayBuffer(1),
    } as Response)
    await wrapper.findAll('button').find(button => button.text() === '重试')!.trigger('click')
    await flushPromises()
    expect(frame.hasAttribute('inert')).toBe(false)
    expect(wrapper.text()).not.toContain('canvas response timed out')
    expect(mocks.queue).not.toHaveBeenCalled()
  })
})
