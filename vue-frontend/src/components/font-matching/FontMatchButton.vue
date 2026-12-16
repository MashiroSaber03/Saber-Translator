<script setup lang="ts">
import { nextTick, onBeforeUnmount, ref, watch, type CSSProperties } from 'vue'
import OverlayLayer from '@/components/ui/OverlayLayer.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import { useProductConfirmState } from '@/composables/useProductConfirm'
import { showToast } from '@/utils/toast'
import FontMatchPanel from './FontMatchPanel.vue'

const props = defineProps<{
  fontId: string
  scope: string
  target: 'bubble' | 'page' | 'defaults'
  targetLabel: string
  selectedText?: string
  disabled?: boolean
  selectFont: (fontId: string) => (() => void | Promise<void>) | null
}>()
const emit = defineEmits<{ openSettings: [] }>()
const { activeConfirm } = useProductConfirmState()
const anchor = ref<HTMLElement>()
const popup = ref<HTMLElement>()
const opened = ref(false)
const position = ref<CSSProperties>()
const undo = ref<{ fontId: string; restore: () => void | Promise<void> }>()
let observer: ResizeObserver | undefined

function close(restoreFocus = false): void {
  opened.value = false
  observer?.disconnect()
  document.removeEventListener('pointerdown', outside, true)
  window.removeEventListener('scroll', reposition, true)
  window.removeEventListener('resize', reposition)
  if (restoreFocus) anchor.value?.querySelector('button')?.focus({ preventScroll: true })
}

function outside(event: PointerEvent): void {
  const target = event.target
  if (!activeConfirm.value && target instanceof Node && !popup.value?.contains(target) && !anchor.value?.contains(target)) close()
}

function reposition(): void {
  const rect = anchor.value?.getBoundingClientRect()
  if (!rect?.width || !popup.value) return
  const gap = 8
  const width = Math.min(354, window.innerWidth - gap * 2)
  const available = window.innerHeight - gap
  const height = Math.min(popup.value.scrollHeight + 2, available - gap)
  const above = rect.bottom + gap + height > available && rect.top > window.innerHeight - rect.bottom
  const top = above ? rect.top - gap - height : rect.bottom + gap
  position.value = {
    left: Math.max(gap, Math.min(rect.right - width, window.innerWidth - width - gap)) + 'px',
    top: Math.max(gap, Math.min(top, available - height)) + 'px',
    width: width + 'px', maxHeight: available - gap + 'px',
  }
}

async function open(): Promise<void> {
  if (opened.value) { close(true); return }
  if (props.disabled) return
  position.value = { visibility: 'hidden' }
  opened.value = true
  await nextTick()
  if (!opened.value || !popup.value) return
  reposition()
  popup.value.focus({ preventScroll: true })
  observer = new ResizeObserver(reposition)
  observer.observe(popup.value)
  document.addEventListener('pointerdown', outside, true)
  window.addEventListener('scroll', reposition, true)
  window.addEventListener('resize', reposition)
}

function apply(fontId: string): void {
  if (!opened.value || props.disabled) return
  close(true)
  const restore = props.selectFont(fontId)
  if (!restore) {
    showToast('匹配字体已不可用，请刷新字库后重试', 'warning')
    return
  }
  undo.value = { fontId, restore }
  showToast('已应用匹配字体', 'success')
}

function goToSettings(): void {
  close()
  emit('openSettings')
}

function restoreFont(): void {
  const action = undo.value
  undo.value = undefined
  if (action && action.fontId === props.fontId && !props.disabled) {
    close()
    void action.restore()
  }
}

watch(() => [props.scope, props.disabled] as const, () => { undo.value = undefined; close() }, { flush: 'sync' })
watch(() => props.fontId, fontId => {
  if (undo.value?.fontId !== fontId) undo.value = undefined
  if (opened.value) close()
}, { flush: 'sync' })
onBeforeUnmount(() => close())
</script>

<template>
  <span ref="anchor" class="font-match-button">
    <UiButton
      class="font-match-button__trigger"
      size="xs"
      variant="secondary"
      :disabled="disabled"
      aria-haspopup="dialog"
      :aria-expanded="opened"
      @click="open"
    >匹配</UiButton>
    <UiIconButton
      v-if="undo?.fontId === fontId"
      size="xs" variant="plain" label="撤销本次选择" title="撤销本次选择"
      :disabled="disabled" @click="restoreFont"
    ><UiIcon name="rotate-ccw" size="14" /></UiIconButton>
  </span>
  <Teleport v-if="opened" to="body">
    <OverlayLayer level="popover" passthrough>
      <div
        ref="popup" class="font-match-popup" role="dialog" aria-label="以图匹配字体" tabindex="-1"
        :style="position" @keydown.esc.prevent.stop="close(true)"
      >
        <FontMatchPanel
          :font-id="fontId" :target="target" :target-label="targetLabel" :selected-text="selectedText"
          @close="close(true)" @apply="apply" @open-settings="goToSettings"
        />
      </div>
    </OverlayLayer>
  </Teleport>
</template>

<style scoped>
.font-match-button {
  display: inline-flex;
  align-items: center;
  flex: none;
  gap: 2px;
  white-space: nowrap;
}

.font-match-button__trigger {
  --ui-button-xs-padding: 2px 8px;

  min-height: 24px;
}

.font-match-popup {
  position: absolute;
  box-sizing: border-box;
  overflow: auto;
  display: flex;
  flex-direction: column;
  gap: 9px;
  padding: 12px;
  border: 1px solid var(--color-border-muted);
  border-radius: 12px;
  background: var(--color-surface-base);
  box-shadow: var(--shadow-lg);
  color: var(--color-text-default);
}
</style>
