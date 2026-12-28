import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'

import EditToolbar from '@/components/edit/EditToolbar.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import UiColorInput from '@/components/ui/UiColorInput.vue'

function createToolbarProps() {
  return {
    currentImageIndex: 0,
    imageCount: 3,
    canGoPrevious: false,
    canGoNext: true,
    showThumbnails: false,
    hasBubbles: true,
    selectedBubbleIndex: 0,
    bubbleCount: 2,
    layoutMode: 'horizontal' as const,
    syncEnabled: false,
    scale: 1,
    isDrawingMode: false,
    hasSelection: true,
    brushMode: null,
    brushSize: 24,
    isBusy: false,
    isRepairLoading: false,
  }
}

describe('EditToolbar accessibility', () => {
  it('moves only the mounted round brush cursor and stops tracking when inactive', async () => {
    const wrapper = mount(EditToolbar, { props: createToolbarProps() })
    const selector = '.edit-toolbar__brush-cursor'
    const move = (x: number) => document.dispatchEvent(new MouseEvent('mousemove', { clientX: x, clientY: 37 }))
    expect(wrapper.find(selector).exists()).toBe(false)
    await wrapper.setProps({ brushMode: 'repair' })
    const cursor = wrapper.get<HTMLElement>(selector).element
    move(42)
    expect(cursor.style.transform).toContain('42px, 37px')
    await wrapper.setProps({ brushSize: 48, brushMode: 'restore' })
    expect(cursor.style.width).toBe('48px')
    expect(cursor.style.transform).toContain('42px, 37px')
    await wrapper.setProps({ brushShape: 'rectangle' })
    move(75)
    expect(wrapper.find(selector).exists()).toBe(false)
    expect(cursor.style.transform).toContain('42px, 37px')
    await wrapper.setProps({ brushShape: 'brush', brushMode: 'clone' })
    const clone = wrapper.get<HTMLElement>(selector).element
    move(52)
    wrapper.unmount()
    move(63)
    expect(clone.style.transform).toContain('52px, 37px')
  })

  it.each([false, true])('offers the shared opacity slider in either editing mode (range=%s)', async (maskMode) => {
    const wrapper = mount(EditToolbar, {
      props: { ...createToolbarProps(), maskMode, canOverlaySource: true, originalTextOpacity: 0 },
    })
    const slider = wrapper.get('input[aria-label="原文透明度"]')
    expect(slider.attributes('min')).toBe('0')
    expect(slider.attributes('max')).toBe('100')
    await slider.setValue('50')
    expect(wrapper.emitted('update-original-text-opacity')).toEqual([[50]])
    await wrapper.setProps({ originalTextOpacity: 50 })
    expect(slider.attributes('aria-valuetext')).toBe('50% 原文透明度')
    expect(wrapper.get('.edit-toolbar__source-opacity-value').text()).toBe('50%')
    await slider.trigger('pointerup')
    expect(wrapper.emitted('pointer-action-complete')).toBeUndefined()
    await wrapper.setProps({ canOverlaySource: false })
    expect(slider.attributes('disabled')).toBeDefined()
  })

  it.each([false, true])('offers the clean image toggle in either editing mode (range=%s)', async (maskMode) => {
    const wrapper = mount(EditToolbar, {
      props: { ...createToolbarProps(), maskMode, canPreviewClean: true, showCleanPreview: false },
    })
    const toggle = wrapper.get('button[title="查看不含译文的修复图"]')
    expect(toggle.text()).toBe('仅看修复')
    expect(toggle.attributes('aria-pressed')).toBe('false')
    await toggle.trigger('click')
    expect(wrapper.emitted('toggle-clean-preview')).toHaveLength(1)
    await wrapper.setProps({ showCleanPreview: true })
    expect(toggle.attributes('aria-pressed')).toBe('true')
    expect(toggle.attributes('title')).toBe('返回查看译图')
  })

  it.each([false, true])('offers independent translated opacity in either editing mode (range=%s)', async maskMode => {
    const wrapper = mount(EditToolbar, {
      props: { ...createToolbarProps(), maskMode, canFadeTranslated: true, translatedTextOpacity: 100 },
    })
    const slider = wrapper.get('input[aria-label="译文透明度"]')
    expect(slider.element).toHaveProperty('value', '100')
    await slider.setValue('25')
    expect(wrapper.emitted('update-translated-text-opacity')).toEqual([[25]])
    expect(wrapper.emitted('update-original-text-opacity')).toBeUndefined()
    await slider.trigger('pointerup')
    expect(wrapper.emitted('pointer-action-complete')).toBeUndefined()
    await wrapper.setProps({ canFadeTranslated: false })
    expect(slider.attributes('disabled')).toBeDefined()
  })

  it('disables clean preview when the page has no repaired image', async () => {
    const wrapper = mount(EditToolbar, { props: createToolbarProps() })
    const toggle = wrapper.get('button[title="尚未生成修复图，请先进行背景修复"]')
    expect(toggle.attributes('disabled')).toBeDefined()
    await toggle.trigger('click')
    expect(wrapper.emitted('toggle-clean-preview')).toBeUndefined()
  })

  it('replaces only the secondary tools while keeping navigation and the exit control', () => {
    const wrapper = mount(EditToolbar, {
      props: { ...createToolbarProps(), maskMode: true },
      slots: { 'mask-tools': '<div aria-label="掩膜工具">掩膜工具</div>' },
    })
    expect(wrapper.find('[aria-label="掩膜工具"]').exists()).toBe(true)
    expect(wrapper.find('button[title="自动检测当前图片的文本框"]').exists()).toBe(false)
    expect(wrapper.get('button[title="下一张图片 (D)"]').attributes('disabled')).toBeUndefined()
    expect(wrapper.findAll('button').find(button => button.text() === '退出编辑')?.attributes('disabled')).toBeUndefined()
  })
  it('uses an explicit button for the image indicator thumbnail toggle', async () => {
    const wrapper = mount(EditToolbar, {
      props: createToolbarProps(),
    })

    const indicator = wrapper.get('.edit-toolbar__image-indicator')
    expect(indicator.element.tagName).toBe('BUTTON')
    expect(indicator.attributes('aria-label')).toBe('显示或隐藏缩略图')
    expect(wrapper.findAll('[aria-label="显示或隐藏缩略图"]')).toHaveLength(1)

    await indicator.trigger('click')
    expect(wrapper.emitted('toggle-thumbnails')).toHaveLength(1)
  })

  it('returns keyboard focus ownership after a pointer toolbar action', async () => {
    const wrapper = mount(EditToolbar, {
      props: createToolbarProps(),
    })

    await wrapper.get('button[title="下一张图片 (D)"]').trigger('pointerup')

    expect(wrapper.emitted('pointer-action-complete')).toHaveLength(1)
  })

  it('keeps keyboard focus inside toolbar dropdowns and color inputs', async () => {
    const wrapper = mount(EditToolbar, {
      props: { ...createToolbarProps(), maskMode: true },
      slots: { 'mask-tools': '<button role="combobox">修复方式</button><UiColorInput model-value="#ffffff" /><div role="listbox"><div role="option">选项</div></div>' },
      global: { components: { UiColorInput } },
    })
    for (const selector of ['[role="combobox"]', 'input:not([type="range"])', '[role="option"]'])
      await wrapper.get(selector).trigger('pointerup')
    expect(wrapper.emitted('pointer-action-complete')).toBeUndefined()
  })

  it('disables navigation and backend mutations while an edit operation is running', () => {
    const wrapper = mount(EditToolbar, {
      props: {
        ...createToolbarProps(),
        canGoPrevious: true,
        isBusy: true,
      },
    })

    for (const title of [
      '上一张图片 (A)',
      '下一张图片 (D)',
      '上一个气泡 (Alt+↑)',
      '下一个气泡 (Alt+↓)',
      '自动检测当前图片的文本框',
      '批量检测所有图片',
      '使用当前文本框翻译此图片',
      '删除选中气泡框 (Delete)',
      '修复选中气泡背景',
      '应用更改并跳转下一张 (Ctrl+Enter)',
    ]) {
      expect(wrapper.get(`button[title="${title}"]`).attributes('disabled')).toBeDefined()
    }
    const exitButton = wrapper.findAll('button').find(button => button.text() === '退出编辑')
    expect(exitButton?.attributes('disabled')).toBeDefined()
    expect(wrapper.find('[role="progressbar"]').exists()).toBe(false)
  })

  it('renders zoom controls through shared icons instead of text symbols', () => {
    const wrapper = mount(EditToolbar, {
      props: createToolbarProps(),
    })

    const zoomIn = wrapper.get('button[title="放大 (+)"]')
    const zoomOut = wrapper.get('button[title="缩小 (-)"]')

    expect(zoomIn.getComponent(UiIcon).props('name')).toBe('plus')
    expect(zoomOut.getComponent(UiIcon).props('name')).toBe('minus')
    expect(zoomIn.text()).not.toContain('+')
    expect(zoomOut.text()).not.toContain('−')
  })

  it('gives icon-only toolbar buttons explicit accessible names', () => {
    const wrapper = mount(EditToolbar, {
      props: createToolbarProps(),
    })

    const unlabeledIconButtons = wrapper
      .findAll('button')
      .filter((button) => button.text().trim() === '')
      .filter((button) => !button.attributes('aria-label'))
      .map((button) => button.attributes('title') || button.classes().join('.'))

    expect(unlabeledIconButtons).toEqual([])
    expect(wrapper.get('button[title="上一张图片 (A)"]').attributes('aria-label')).toBe('上一张图片')
    expect(wrapper.get('button[title="适应屏幕 (双击)"]').attributes('aria-label')).toBe('适应屏幕')
  })

  it('renders navigation and view icon-only tools through UiIconButton', () => {
    const wrapper = mount(EditToolbar, {
      props: createToolbarProps(),
    })
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )

    expect(source).toContain("import UiIconButton from '@/components/ui/UiIconButton.vue'")
    expect(wrapper.findAllComponents(UiIconButton).map(button => button.props('label'))).toEqual([
      '上一张图片',
      '下一张图片',
      '上一个气泡',
      '下一个气泡',
      '切换视图模式',
      '切换布局',
      '同步缩放和拖动',
      '适应屏幕',
      '放大',
      '缩小',
      '原始大小',
      '复制文字框',
      '修复笔刷',
      '还原笔刷',
      '仿制图章',
    ])
    expect(wrapper.get('button[title="上一张图片 (A)"]').attributes('aria-label')).toBe('上一张图片')
    expect(wrapper.get('button[title="放大 (+)"]').attributes('aria-label')).toBe('放大')
    expect(source).not.toMatch(/<UiButton[\s\S]{0,180}class="nav-btn"/)
    expect(source).not.toMatch(/<UiButton[\s\S]{0,180}class="view-control-btn/)
  })

  it('lets UiIconButton own icon-only toolbar chrome', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )

    expect(source).toContain('--ui-icon-button-active-background: var(--edit-toolbar-chip-active-background)')
    expect(source).not.toMatch(/\.(thumb-toggle-btn|view-control-btn)(?:[:.\s,{])/)
    expect(source).not.toMatch(/\.image-navigator \.nav-btn/)
    expect(source).not.toMatch(/\.bubble-navigator \.nav-btn/)
  })

  it('exposes pressed state for toggle-style toolbar controls', () => {
    const wrapper = mount(EditToolbar, {
      props: {
        ...createToolbarProps(),
        showThumbnails: true,
        syncEnabled: true,
        isDrawingMode: true,
        brushMode: 'repair',
      },
    })

    expect(wrapper.get('.edit-toolbar__image-indicator').attributes('aria-pressed')).toBe('true')
    expect(wrapper.get('button[title="同步缩放/拖动"]').attributes('aria-pressed')).toBe('true')
    expect(wrapper.get('button[title="添加气泡框（或中键拖拽绘制）"]').attributes('aria-pressed')).toBe('true')
    expect(wrapper.get('button[title="修复笔刷 (按住R+左键拖拽)"]').attributes('aria-pressed')).toBe('true')
    expect(wrapper.get('button[title="还原笔刷 (按住U+左键拖拽)"]').attributes('aria-pressed')).toBe('false')
    expect(wrapper.get('[aria-label="修复笔刷"]').text()).toBe('')
    expect(wrapper.get('[aria-label="还原笔刷"]').text()).toBe('')
  })

  it('does not keep legacy DOM id hooks for edit toolbar counters', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )

    for (const legacyId of [
      'id="prevBubbleBtn"',
      'id="currentBubbleNum"',
      'id="totalBubbleNum"',
      'id="nextBubbleBtn"',
      'id="zoomLevel"',
    ]) {
      expect(source).not.toContain(legacyId)
    }
  })

  it('connects the keyboard help trigger to its tooltip content', () => {
    const wrapper = mount(EditToolbar, {
      props: createToolbarProps(),
    })

    const trigger = wrapper.get('button[title="快捷键操作帮助"]')
    const tooltipId = trigger.attributes('aria-describedby')
    expect(tooltipId).toBe('edit-toolbar-help-tooltip')

    const tooltip = wrapper.get(`#${tooltipId}`)
    expect(tooltip.attributes('role')).toBe('tooltip')
    expect(tooltip.text()).toContain('鼠标操作')
    expect(tooltip.text()).toContain('快捷键')
  })

  it('delegates keyboard help tooltip markup to its own toolbar help owner', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )

    expect(source).toContain("import EditToolbarHelp from './EditToolbarHelp.vue'")
    expect(source).toContain('<EditToolbarHelp />')
    expect(source).not.toContain('help-tooltip-container')
    expect(source).not.toContain('help-tooltip-popup')
    expect(source).not.toContain('--edit-toolbar-help-trigger')
  })

  it('renders workflow actions with standard button variants', () => {
    const wrapper = mount(EditToolbar, {
      props: createToolbarProps(),
    })

    const buttons = wrapper.findAllComponents(UiButton)
    const exitButton = buttons.find((button) => button.text() === '退出编辑')
    const applyButton = buttons.find((button) => button.text() === '应用并下一张')

    expect(exitButton?.props()).toMatchObject({
      variant: 'inverse',
    })
    expect(exitButton?.classes()).not.toContain('action-secondary')
    expect(applyButton?.props()).toMatchObject({
      variant: 'primary',
      tone: 'success',
    })
    expect(applyButton?.classes()).not.toContain('action-primary')

    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )
    expect(source).not.toContain('--ui-button-')
  })

  it('lets toolbar rows and control groups wrap inside narrow edit workspaces', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )

    expect(source).toMatch(/\.edit-toolbar__row\s*\{[\s\S]*flex-wrap:\s*wrap/)
    expect(source).toMatch(/\.edit-toolbar__spacer\s*\{[\s\S]*min-width:\s*0/)
    expect(source).toMatch(/\.edit-toolbar__annotation-tools\s*\{[\s\S]*flex-wrap:\s*wrap/)
    expect(source).toMatch(/\.edit-toolbar__view-controls\s*\{[\s\S]*flex-wrap:\s*wrap/)
  })

  it('uses edit-toolbar owner hooks instead of generic local toolbar classes', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )

    expect(source).toContain('class="edit-toolbar"')
    expect(source).toContain('edit-toolbar__row')
    expect(source).toContain('edit-toolbar__image-navigator')
    expect(source).toContain('edit-toolbar__bubble-navigator')
    expect(source).toContain('edit-toolbar__view-controls')
    expect(source).toContain('edit-toolbar__annotation-tools')
    expect(source).toContain('edit-toolbar__quick-actions')
    expect(source).not.toContain('edit-toolbar-wrapper')
    expect(source).not.toMatch(/class="[^"]*\b(?:toolbar-row-1|toolbar-row-2|image-navigator|nav-btn|thumb-toggle-btn|toolbar-divider|bubble-navigator|bubble-indicator|view-controls|view-control-btn|layout-toggle-btn|view-mode-btn|sync-toggle-btn|zoom-level|toolbar-spacer|annotation-tools|annotation-btn|detect-btn|primary-action-btn|brush-btn|brush-size-indicator|brush-cursor|brush-mode-hint-layer|brush-mode-hint|edit-progress-container|edit-progress-info|edit-progress-text|edit-progress-count|edit-progress-bar|quick-actions)\b/)
    expect(source).not.toMatch(/\.(?:toolbar-row-1|toolbar-row-2|image-navigator|image-indicator|nav-btn|thumb-toggle-btn|toolbar-divider|bubble-navigator|bubble-indicator|view-controls|view-control-btn|layout-toggle-btn|view-mode-btn|sync-toggle-btn|zoom-level|toolbar-spacer|annotation-tools|annotation-btn|detect-btn|primary-action-btn|brush-btn|brush-size-indicator|brush-cursor|brush-mode-hint-layer|brush-mode-hint|edit-progress-container|edit-progress-info|edit-progress-text|edit-progress-count|edit-progress-bar|quick-actions)\b/)
  })

  it('uses explicit edit-toolbar hooks for counter values and action labels', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )

    expect(source).toContain('edit-toolbar__image-indicator-value')
    expect(source).toContain('edit-toolbar__bubble-indicator-value')
    expect(source).toContain('edit-toolbar__annotation-icon')
    expect(source).toContain('edit-toolbar__annotation-label')
    expect(source).not.toContain('.edit-toolbar__image-indicator span')
    expect(source).not.toContain('.edit-toolbar__bubble-indicator span')
    expect(source).not.toContain('.edit-toolbar__annotation-action svg')
    expect(source).not.toContain('.edit-toolbar__annotation-action span')
  })

  it('maps toolbar owner colors through semantic tokens', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )

    expect(source).not.toMatch(/#[0-9A-Fa-f]{3,8}\b|rgba?\(/)
    expect(source).not.toMatch(/<svg[\s>]/)
    expect(source).toContain('--edit-toolbar-shell-start: var(--color-surface-inverse-panel)')
    expect(source).toContain('--edit-toolbar-status-accent: var(--color-action-success-bright)')
  })

  it('uses numeric font weights for toolbar counters', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/components/edit/EditToolbar.vue'),
      'utf8',
    )
    const styleBlock = source.match(/<style scoped>([\s\S]*)<\/style>/)?.[1] ?? ''

    expect(styleBlock).not.toMatch(/font-weight:\s*(bold|normal)\b/)
  })
})
