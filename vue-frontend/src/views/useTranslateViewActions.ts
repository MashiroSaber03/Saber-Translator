import type { Ref } from 'vue'
import { showToast } from '@/utils/toast'
import { useImageStore } from '@/stores/imageStore'
import { useSettingsStore } from '@/stores/settings'
import { useBubbleStore } from '@/stores/bubbleStore'
import { useTranslation } from '@/composables/useTranslationPipeline'
import { useTranslateInit } from '@/composables/useTranslateInit'
import { confirmProductAction, type ProductConfirmAction } from '@/composables/useProductConfirm'
import type { WorkflowRunRequest } from '@/types/workflow'
import { clearChapterPages, deletePage, resetQuickWorkspace } from '@/api/v2/content'
import {
  discardPageDocument,
  flushPageDocument,
} from '@/services/pageDocumentPersistence'

type TranslateValidationMode = 'normal' | 'hq' | 'image' | 'proofread'

interface UseTranslateViewActionsOptions {
  imageStore: ReturnType<typeof useImageStore>
  bubbleStore: ReturnType<typeof useBubbleStore>
  settingsStore: ReturnType<typeof useSettingsStore>
  translation: ReturnType<typeof useTranslation>
  translateInit: ReturnType<typeof useTranslateInit>
  validateBeforeTranslation: (mode: TranslateValidationMode) => boolean
  isEditMode: Ref<boolean>
  canUseEditMode?: Readonly<Ref<boolean>>
  confirmAction?: ProductConfirmAction
}

export function useTranslateViewActions(options: UseTranslateViewActionsOptions) {
  const {
    imageStore,
    bubbleStore,
    settingsStore,
    translation,
    translateInit,
    validateBeforeTranslation,
    isEditMode,
    canUseEditMode = { value: true },
    confirmAction = confirmProductAction,
  } = options

  async function loadChapterSession(): Promise<boolean> {
    try {
      return await translateInit.initializeBookChapterContext()
    } catch (error) {
      showToast(
        `刷新后端章节失败：${error instanceof Error ? error.message : '未知错误'}`,
        'error',
      )
      return false
    }
  }

  async function handleUploadComplete() {
    await loadChapterSession()
  }

  async function translateCurrentImage(upscale2x?: boolean) {
    if (!imageStore.currentImage) return
    if (!validateBeforeTranslation('normal')) return
    await translation.translateCurrentImage(upscale2x)
  }

  async function translateAllImages(upscale2x?: boolean) {
    if (!imageStore.hasImages) return
    if (!validateBeforeTranslation('normal')) return
    await translation.translateAllImages(upscale2x)
  }

  async function startHqTranslation(upscale2x?: boolean) {
    if (!imageStore.hasImages) return
    if (!validateBeforeTranslation('hq')) return
    await translation.executeHqTranslation(undefined, upscale2x)
  }

  async function startProofreading() {
    if (!imageStore.hasImages) return
    if (!validateBeforeTranslation('proofread')) return
    await translation.executeProofreading()
  }

  async function removeTextOnly() {
    if (!imageStore.currentImage) return
    await translation.removeTextOnly()
  }

  async function removeAllText() {
    if (!imageStore.hasImages) return
    await translation.removeAllTexts()
  }

  async function translateSelectedImages(pages: number[], upscale2x?: boolean) {
    if (!imageStore.hasImages) return
    if (!validateBeforeTranslation('normal')) return
    await translation.translateSelectedImages({ pages }, upscale2x)
  }

  async function startHqTranslationSelection(pages: number[], upscale2x?: boolean) {
    if (!imageStore.hasImages) return
    if (!validateBeforeTranslation('hq')) return
    await translation.executeHqTranslation({ pages }, upscale2x)
  }

  async function startProofreadingSelection(pages: number[]) {
    if (!imageStore.hasImages) return
    if (!validateBeforeTranslation('proofread')) return
    await translation.executeProofreading({ pages })
  }

  async function removeTextSelection(pages: number[]) {
    if (!imageStore.hasImages) return
    await translation.removeTextSelection({ pages })
  }

  async function handleRunWorkflow(payload: WorkflowRunRequest) {
    const selectedPages = payload.pageSelection?.pages

    switch (payload.mode) {
      case 'translate-current':
        await translateCurrentImage(payload.upscale2x)
        return
      case 'translate-batch':
        if (selectedPages?.length) await translateSelectedImages(selectedPages, payload.upscale2x)
        else await translateAllImages(payload.upscale2x)
        return
      case 'hq-batch':
        if (selectedPages?.length) await startHqTranslationSelection(selectedPages, payload.upscale2x)
        else await startHqTranslation(payload.upscale2x)
        return
      case 'image-translate-batch':
        if (imageStore.hasImages && validateBeforeTranslation('image')) {
          await translation.executeImageTranslation(payload.pageSelection)
        }
        return
      case 'proofread-batch':
        if (selectedPages?.length) await startProofreadingSelection(selectedPages)
        else await startProofreading()
        return
      case 'remove-current':
        await removeTextOnly()
        return
      case 'remove-batch':
        if (selectedPages?.length) await removeTextSelection(selectedPages)
        else await removeAllText()
        return
      case 'upscale-batch':
        await translation.upscalePages(payload.pageSelection)
        return
      case 'retry-failed':
        await handleRetryFailed()
        return
      case 'delete-current':
        await deleteCurrentImage()
        return
      case 'clear-all':
        await clearAllImages()
        return
    }
    const exhaustive: never = payload.mode
    return exhaustive
  }

  async function deleteCurrentImage() {
    const target = imageStore.currentImage
    if (!target) return
    const pageId = target.id
    const fileName = target.fileName
    const confirmed = await confirmAction({
      title: '删除当前图片',
      message: `确定要删除当前图片 (${fileName}) 吗？`,
      confirmText: '删除',
      tone: 'danger',
    })
    if (!confirmed) return
    if (imageStore.currentImage?.id !== pageId) {
      showToast('当前图片已切换，未执行删除', 'warning')
      return
    }
    await flushPageDocument(pageId).catch(() => undefined)
    try {
      await deletePage(pageId)
    } catch (error) {
      showToast(
        `删除图片失败：${error instanceof Error ? error.message : '未知错误'}`,
        'error',
      )
      return
    }
    discardPageDocument(pageId)
    imageStore.clearImages()
    bubbleStore.clearSelection()
    showToast('图片已删除', 'success')
    await loadChapterSession()
  }

  async function clearAllImages() {
    if (!imageStore.hasImages) return
    const bookshelfMode = translateInit.isBookshelfMode.value
    const chapterId = imageStore.currentImage?.chapterId ?? imageStore.images[0]?.chapterId
    if (!chapterId) {
      showToast('当前图片不属于后端章节', 'error')
      return
    }
    const confirmed = await confirmAction({
      title: '清空图片',
      message: '确定要从后端章节中删除所有图片和翻译结果吗？',
      confirmText: '清空',
      tone: 'danger',
    })
    if (!confirmed) return
    const currentChapterId = imageStore.currentImage?.chapterId
      ?? imageStore.images[0]?.chapterId
    if (
      translateInit.isBookshelfMode.value !== bookshelfMode
      || currentChapterId !== chapterId
    ) {
      showToast('当前章节已切换，未执行清空', 'warning')
      return
    }
    const pageIds = imageStore.images.map(image => image.id)
    if (!bookshelfMode && !(await translateInit.flushChapterWorkState())) {
      showToast('章节工作态设置尚未写入后端，无法新建快速工作区', 'error')
      return
    }
    await Promise.allSettled(pageIds.map(pageId => flushPageDocument(pageId)))
    try {
      if (bookshelfMode) await clearChapterPages(chapterId)
      else {
        await resetQuickWorkspace()
        translateInit.forgetReplacedChapter(chapterId)
      }
    } catch (error) {
      showToast(
        `清空图片失败：${error instanceof Error ? error.message : '未知错误'}`,
        'error',
      )
      return
    }
    for (const pageId of pageIds) discardPageDocument(pageId)
    imageStore.clearImages()
    bubbleStore.clearSelection()
    showToast('所有图片已清除', 'success')
    await loadChapterSession()
  }

  async function goToPrevious() {
    await translateInit.goToPrevious()
  }

  async function goToNext() {
    await translateInit.goToNext()
  }

  async function toggleEditMode() {
    if (isEditMode.value) {
      isEditMode.value = false
      return
    }
    if (!canUseEditMode.value) {
      showToast('管理员已关闭编辑模式', 'info')
      return
    }
    if (imageStore.currentImage?.isImageTranslation) {
      showToast('生图结果是整页图片。需要编辑文字时，请用普通或高质量翻译处理该页。', 'info')
      return
    }
    const pageId = imageStore.currentImage?.id
    if (!pageId) return
    if (!(await translateInit.flushChapterWorkState())) {
      showToast('章节工作态设置尚未写入后端，无法进入编辑模式', 'error')
      return
    }
    if (imageStore.currentImage?.id !== pageId) return
    try {
      await flushPageDocument(pageId)
    } catch (error) {
      showToast(
        `当前页写入后端失败：${error instanceof Error ? error.message : '未知错误'}`,
        'error',
      )
      return
    }
    if (imageStore.currentImage?.id !== pageId) return
    isEditMode.value = true
  }

  async function handleRetryFailed() {
    await translation.retryFailedImages()
  }

  function handleKeydown(event: KeyboardEvent) {
    const target = event.target instanceof Element ? event.target : null
    const isInTextInput = Boolean(target?.closest(
      'input, textarea, select, button, [contenteditable]:not([contenteditable="false"]), #bubbleTextEditor',
    ))

    if (isInTextInput || isEditMode.value) return

    if (event.altKey) {
      switch (event.key) {
        case 'ArrowLeft':
          event.preventDefault()
          void goToPrevious()
          break
        case 'ArrowRight':
          event.preventDefault()
          void goToNext()
          break
        case 'ArrowUp':
          event.preventDefault()
          if (!settingsStore.settings.textStyle.autoFontSize) {
            settingsStore.updateTextStyle({ fontSize: settingsStore.settings.textStyle.fontSize + 1 })
          }
          break
        case 'ArrowDown':
          event.preventDefault()
          if (!settingsStore.settings.textStyle.autoFontSize) {
            settingsStore.updateTextStyle({
              fontSize: Math.max(1, settingsStore.settings.textStyle.fontSize - 1),
            })
          }
          break
      }
    }
  }

  async function selectImage(index: number) {
    await translateInit.switchImage(index)
  }

  return {
    clearAllImages,
    deleteCurrentImage,
    goToNext,
    goToPrevious,
    handleKeydown,
    handleRetryFailed,
    handleRunWorkflow,
    handleUploadComplete,
    loadChapterSession,
    selectImage,
    toggleEditMode,
  }
}
