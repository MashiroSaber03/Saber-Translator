import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { nextTick } from 'vue'
import { useImageStore } from '@/stores/imageStore'
import { useBubbleStore } from '@/stores/bubbleStore'
import { createBubbleState } from '@/utils/bubbleFactory'
import FontMatchButton from '@/components/font-matching/FontMatchButton.vue'
import ReferenceImageInput from '@/components/common/ReferenceImageInput.vue'

const api = vi.hoisted(() => ({
  getFontMatchConfiguration: vi.fn(), buildFontProfiles: vi.fn(), startFontMatch: vi.fn(),
  getFontMatch: vi.fn(), previewMatchedFonts: vi.fn(), clearFontProfiles: vi.fn(),
}))
const controls = vi.hoisted(() => ({
  cancel: vi.fn(), automaticReference: vi.fn(), confirm: vi.fn(), restore: vi.fn(), apply: vi.fn(),
}))
vi.mock('@/api/v2/fontMatching', () => api)
vi.mock('@/api/v2/jobs', async original => ({
  ...(await original<typeof import('@/api/v2/jobs')>()), jobsApi: { cancel: controls.cancel },
}))
vi.mock('@/components/font-matching/sourceRegion', () => ({ automaticReference: controls.automaticReference }))
vi.mock('@/composables/useProductConfirm', () => ({
  confirmProductAction: controls.confirm, useProductConfirmState: () => ({ activeConfirm: { value: false } }),
}))
vi.mock('@/utils/toast', () => ({ showToast: vi.fn() }))

const profiles = {
  catalogToken: 'model-1', revision: 'r1', ready: 6, pending: 0, failed: 0, unsupported: 0,
  total: 6, estimatedRequests: 0, issues: [], active: null,
}
const online = { ready: true, model: 'gpt-6-luna', provider: 'openai', serviceHost: 'api.example.com', profiles }
const crop = { index: 0, region: { x: 0, y: 0.2, w: 0.2, h: 0.4 }, blob: new Blob(['cropped']) }
const items = [
  { fontId: 'serif', name: '明体', png: 'a' }, { fontId: 'kai', name: '楷体', png: 'b' },
  { fontId: 'unsupported', name: '圆体', problem: '缺少字形：译' },
]
const source = '/api/v2/assets/original'
let wrapper: ReturnType<typeof mount>
function trigger(name: string) {
  const button = Array.from(document.querySelectorAll('button'))
    .find(el => el.textContent!.trim() === name || el.getAttribute('aria-label') === name)
  expect(button, name).toBeDefined()
  button!.click()
  return flushPromises()
}
const dialog = () => document.querySelector('[aria-label="以图匹配字体"]')!

function create(props = {}) {
  wrapper = mount(FontMatchButton, {
    attachTo: document.body,
    props: { fontId: 'original', target: 'bubble', scope: 'page-a:one', targetLabel: '当前文本框', selectFont: controls.apply, ...props },
  })
}

beforeEach(() => {
  setActivePinia(createPinia())
  vi.resetAllMocks()
  vi.stubGlobal('ResizeObserver', class { observe() {} disconnect() {} })
  vi.stubGlobal('URL', class extends URL { static createObjectURL = () => 'blob:test'; static revokeObjectURL = vi.fn() })
  useImageStore().setImages([{
    id: 'page-a', sourceAssetUrl: source, translatedAssetUrl: '/api/v2/assets/translation',
    bubbleStates: ['上路吧', '好啊'].map((translatedText, i) => createBubbleState({ translatedText, backendBubbleId: 'id' + i })),
  }])
  useBubbleStore().selectBubble(0)
  controls.automaticReference.mockResolvedValue(crop)
  controls.apply.mockReturnValue(controls.restore)
  controls.cancel.mockResolvedValue({})
  api.getFontMatchConfiguration.mockResolvedValue(online)
  api.startFontMatch.mockResolvedValue({ jobIds: ['match'] })
  api.getFontMatch.mockResolvedValue({ status: 'completed', result: {
    revision: 'r1', candidateIds: items.map(i => i.fontId), validCandidateCount: 6,
  } })
  api.previewMatchedFonts.mockResolvedValue({ items })
})

afterEach(() => {
  wrapper?.unmount()
  document.body.replaceChildren()
  vi.unstubAllGlobals()
})

describe('user-triggered match panel', () => {
  it('previews only the selected translation and applies the confirmed choice once with undo', async () => {
    create({ selectedText: '上路', targetLabel: '已选 2 个字' })
    expect(api.getFontMatchConfiguration).not.toHaveBeenCalled()
    expect(api.startFontMatch).not.toHaveBeenCalled()
    await trigger('匹配')
    expect(controls.automaticReference).toHaveBeenCalledWith(source, useBubbleStore().bubbles, 0)
    expect(api.startFontMatch).toHaveBeenCalledWith(crop.blob, expect.any(String), 'r1', false)
    expect(api.previewMatchedFonts).toHaveBeenCalledWith('match', '上路', expect.any(AbortSignal))
    expect(dialog().textContent).toContain('已选 2 个字')
    expect(dialog().textContent).toContain('api.example.com')
    const rows = dialog().querySelectorAll<HTMLButtonElement>('[aria-pressed]')
    expect(rows).toHaveLength(3)
    expect(rows[0]!.getAttribute('aria-pressed')).toBe('true')
    expect(rows[2]!.disabled).toBe(true)
    expect(rows[2]!.textContent).toContain('缺少字形')
    await trigger('楷体')
    await trigger('修改')
    await trigger('取消')
    expect(controls.apply).not.toHaveBeenCalled()
    expect(api.startFontMatch).toHaveBeenCalledTimes(1)
    await trigger('应用字体')
    expect(controls.apply).toHaveBeenCalledWith('kai')
    expect(dialog()).toBeNull()
    await wrapper.setProps({ fontId: 'kai' })
    await trigger('撤销本次选择')
    expect(controls.restore).toHaveBeenCalledTimes(1)
  })

  it('uses the primary box but never changes the target when the user picks another reference', async () => {
    useBubbleStore().toggleMultiSelect(1)
    controls.automaticReference.mockResolvedValueOnce({ ...crop, index: 1 })
    create({ targetLabel: '已选 2 个框' })
    await trigger('匹配')
    expect(controls.automaticReference.mock.calls[0]![2]).toBe(1)
    expect(api.previewMatchedFonts.mock.calls[0]![1]).toBe('好啊\n上路吧')
    await trigger('换一个框')
    expect(controls.automaticReference.mock.calls[1]![2]).toBe(0)
    expect(api.startFontMatch).toHaveBeenCalledTimes(1)
    await trigger('重新匹配')
    expect(dialog().textContent).toContain('已选 2 个框')
    expect(useBubbleStore().selectedIndices).toEqual([0, 1])
    expect(useBubbleStore().selectedIndex).toBe(1)
    await trigger('关闭匹配')
    expect(controls.apply).not.toHaveBeenCalled()
  })

  it('lets the user review the model, crop and cost before a first online build, then continues once', async () => {
    const empty = { ...profiles, ready: 0, pending: 6, estimatedRequests: 24, revision: 'none' }
    api.getFontMatchConfiguration.mockResolvedValueOnce({ ...online, profiles: empty })
    api.buildFontProfiles.mockResolvedValue({ jobId: 'profile' })
    api.getFontMatch.mockResolvedValueOnce({ status: 'completed' })
    controls.confirm.mockResolvedValueOnce(false).mockResolvedValueOnce(true)
    create()
    await trigger('匹配')
    expect(api.startFontMatch).not.toHaveBeenCalled()
    await trigger('建立档案并匹配')
    expect(controls.confirm.mock.calls[0]![0].message).toMatch(/OpenAI.*gpt-6-luna.*api.example.com[\s\S]*6 款.*24 次请求.*账单/)
    expect(api.buildFontProfiles).not.toHaveBeenCalled()
    await trigger('建立档案并匹配')
    expect(api.buildFontProfiles).toHaveBeenCalledWith('update', 'none')
    expect(api.startFontMatch).toHaveBeenCalledTimes(1)
  })

  it('does not match a partial library without explicit permission', async () => {
    api.getFontMatchConfiguration.mockResolvedValueOnce({ ...online, profiles: { ...profiles, pending: 2, ready: 4 } })
    create()
    await trigger('匹配')
    expect(api.startFontMatch).not.toHaveBeenCalled()
    await trigger('仅使用已建档的 4 款')
    expect(api.startFontMatch).toHaveBeenCalledWith(crop.blob, expect.any(String), 'r1', true)
    expect(api.buildFontProfiles).not.toHaveBeenCalled()
  })

  it('cancels late match admission after a scope change but leaves a background profile build alone', async () => {
    let admit!: (value: unknown) => void
    api.startFontMatch.mockReturnValueOnce(new Promise(resolve => { admit = resolve }))
    create()
    await trigger('匹配')
    await wrapper.setProps({ scope: 'page-a:two' })
    admit({ jobIds: ['late'] })
    await flushPromises()
    expect(controls.cancel).toHaveBeenCalledWith('late')
    expect(api.previewMatchedFonts).not.toHaveBeenCalled()
    api.getFontMatchConfiguration.mockResolvedValueOnce({ ...online, profiles: {
      ...profiles, active: { jobId: 'profiles', status: 'running' },
    } })
    api.getFontMatch.mockReturnValueOnce(new Promise(resolve => { admit = resolve }))
    await trigger('匹配')
    await trigger('关闭匹配')
    admit({ status: 'completed' })
    await flushPromises()
    expect(api.startFontMatch).toHaveBeenCalledTimes(1)
    expect(controls.cancel).toHaveBeenCalledTimes(1)
  })

  it('never reuses the idempotency key of an explicitly cancelled match', async () => {
    api.getFontMatch.mockReturnValueOnce(new Promise(() => {}))
    create()
    await trigger('匹配')
    await trigger('修改')
    expect(controls.cancel).toHaveBeenCalledWith('match')
    await trigger('取消')
    await trigger('开始匹配')
    const calls = api.startFontMatch.mock.calls
    expect(calls).toHaveLength(2)
    expect(calls[1]![1]).not.toBe(calls[0]![1])
  })

  it('does not repeat inference when only the preview image needs to be retried', async () => {
    api.previewMatchedFonts.mockRejectedValueOnce(new Error('预览图读取失败'))
    create()
    await trigger('匹配')
    expect(dialog().textContent).toContain('预览图读取失败')
    await trigger('重试')
    expect(api.previewMatchedFonts).toHaveBeenCalledTimes(2)
    expect(api.startFontMatch).toHaveBeenCalledTimes(1)
    expect(dialog().querySelectorAll('[aria-pressed]')).toHaveLength(3)
  })

  it('retries a partial-library preview without re-submitting or requesting a build', async () => {
    api.getFontMatchConfiguration.mockResolvedValue({ ...online, profiles: { ...profiles, pending: 2, ready: 4 } })
    api.previewMatchedFonts.mockRejectedValueOnce(new Error('预览图读取失败'))
    create()
    await trigger('匹配')
    await trigger('仅使用已建档的 4 款')
    await trigger('重试')
    expect(api.startFontMatch).toHaveBeenCalledTimes(1)
    expect(api.previewMatchedFonts).toHaveBeenCalledTimes(2)
    expect(api.buildFontProfiles).not.toHaveBeenCalled()
    expect(dialog().querySelectorAll('[aria-pressed]')).toHaveLength(3)
  })

  it('refuses to apply when the archived font or current model changed after preview', async () => {
    create({ target: 'page' })
    await trigger('匹配')
    api.getFontMatchConfiguration.mockResolvedValue({ ...online, profiles: { ...profiles, revision: 'r2' } })
    await trigger('应用字体')
    expect(controls.apply).not.toHaveBeenCalled()
    expect(dialog().textContent).toContain('重新匹配')
    expect(dialog().querySelectorAll('[aria-pressed]')).toHaveLength(0)
    await trigger('重试')
    expect(api.startFontMatch).toHaveBeenCalledTimes(1)
    await trigger('开始匹配')
    expect(api.startFontMatch).toHaveBeenLastCalledWith(crop.blob, expect.any(String), 'r2', false)
  })

  it('shows the manual input with no page and a settings link with no model', async () => {
    controls.automaticReference.mockResolvedValue(undefined)
    useImageStore().setImages([])
    create({ target: 'defaults' })
    await trigger('匹配')
    expect(dialog().textContent).toContain('上传图片')
    expect(dialog().textContent).toContain('截图')
    expect(dialog().textContent).toContain('api.example.com')
    await trigger('取消')
    api.getFontMatchConfiguration.mockResolvedValueOnce({ ready: false, message: '未选择' })
    await trigger('匹配')
    await trigger('前往设置')
    expect(wrapper.emitted('openSettings')).toHaveLength(1)
    expect(api.startFontMatch).not.toHaveBeenCalled()
  })

  it('shows compact model + OCR subtitle and renders 5 candidate choices', async () => {
    const fiveItems = [
      { fontId: 'f1', name: '黑体-Medium', png: '1' },
      { fontId: 'f2', name: '黑体-DemiBold', png: '2' },
      { fontId: 'f3', name: 'msgothic', png: '3' },
      { fontId: 'f4', name: '思源黑体', png: '4' },
      { fontId: 'f5', name: '汉仪旗黑', png: '5' },
    ]
    api.getFontMatchConfiguration.mockResolvedValue({
      ready: true,
      provider: 'valen',
      model: 'Valen-0.8B',
      ocrEngine: 'paddleocr_vl',
      serviceHost: null,
      profiles,
    })
    api.getFontMatch.mockResolvedValue({
      status: 'completed',
      result: { revision: 'r1', candidateIds: fiveItems.map(i => i.fontId), validCandidateCount: 257 },
    })
    api.previewMatchedFonts.mockResolvedValue({ items: fiveItems })
    create()
    await trigger('匹配')
    expect(dialog().textContent).toContain('Valen 0.8B + PaddleOCR-VL · 本地')
    const rows = dialog().querySelectorAll<HTMLButtonElement>('[aria-pressed]')
    expect(rows).toHaveLength(5)
    expect(rows[0]!.getAttribute('aria-pressed')).toBe('true')
    await trigger('汉仪旗黑')
    await trigger('应用字体')
    expect(controls.apply).toHaveBeenCalledWith('f5')
  })

  it('requires an explicit screen region and releases the capture immediately', async () => {
    const stop = vi.fn()
    const capture = vi.fn().mockResolvedValue({ getTracks: () => [{ stop }] })
    vi.stubGlobal('navigator', { mediaDevices: { getDisplayMedia: capture } })
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue()
    vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
    vi.spyOn(HTMLVideoElement.prototype, 'videoWidth', 'get').mockReturnValue(480)
    vi.spyOn(HTMLVideoElement.prototype, 'videoHeight', 'get').mockReturnValue(720)
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as CanvasRenderingContext2D)
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation(cb => cb(new Blob(['screenshot'])))
    try {
      wrapper = mount(ReferenceImageInput, { attachTo: document.body, props: { adjustable: true } })
      await trigger('截图')
      await nextTick()
      expect(stop).toHaveBeenCalledOnce()
      expect(wrapper.emitted('change')?.at(-1)).toEqual([false])
      expect(wrapper.text()).toContain('请拖动框选参考文字')
    } finally {
      vi.restoreAllMocks()
    }
  })
})
