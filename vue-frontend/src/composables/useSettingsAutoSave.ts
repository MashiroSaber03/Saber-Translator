import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { deepClone } from '@/utils/deepClone'
import { sameSettingValue } from '@/utils/providerSettings'

export function useSettingsAutoSave(options: {
  source: () => unknown
  ready: () => boolean
  save: () => Promise<void>
  onError: (error: unknown) => void
}) {
  const isSaving = ref(false)
  const hasUnsavedChanges = ref(false)
  const saved = ref<boolean | null>(null)
  const saveStatus = computed(() => {
    if (isSaving.value) return '正在保存…'
    if (saved.value === false) return '保存失败，修改尚未保存'
    if (hasUnsavedChanges.value) return '等待保存…'
    return saved.value ? '已保存' : '修改后自动保存'
  })
  let timer: ReturnType<typeof setTimeout> | null = null
  let savePromise: Promise<boolean> | null = null
  let previous: unknown = null

  function clearTimer(): void {
    if (timer !== null) clearTimeout(timer)
    timer = null
  }

  watch(
    () => options.ready() ? options.source() : null,
    value => {
      if (value === null) {
        previous = null
        if (!hasUnsavedChanges.value) saved.value = null
        clearTimer()
        return
      }
      const changed = previous !== null && !sameSettingValue(value, previous)
      previous = deepClone(value)
      if (!changed) return
      hasUnsavedChanges.value = true
      saved.value = null
      clearTimer()
      timer = setTimeout(() => void persistChanges(), 450)
    },
    { deep: true, flush: 'sync' },
  )

  async function persistChanges(): Promise<boolean> {
    clearTimer()
    if (savePromise) {
      return await savePromise ? persistChanges() : false
    }
    if (!options.ready() || !hasUnsavedChanges.value) return true

    hasUnsavedChanges.value = false
    isSaving.value = true
    savePromise = (async () => {
      try {
        await options.save()
        await nextTick()
        saved.value = true
        return true
      } catch (error) {
        hasUnsavedChanges.value = true
        saved.value = false
        options.onError(error)
        return false
      } finally {
        isSaving.value = false
      }
    })()
    let success: boolean
    try {
      success = await savePromise
    } finally {
      savePromise = null
    }
    return success && hasUnsavedChanges.value ? persistChanges() : success
  }

  onBeforeUnmount(() => void persistChanges())

  return { isSaving, saveStatus, hasUnsavedChanges, persistChanges }
}
