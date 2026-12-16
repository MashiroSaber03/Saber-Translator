<script setup lang="ts">
import { computed } from 'vue'
import type { FontMatchStatus } from '@/api/v2/fontMatching'
import UiButton from '@/components/ui/UiButton.vue'
import UiProgressBar from '@/components/ui/UiProgressBar.vue'

const props = defineProps<{ task: FontMatchStatus; disabled: boolean }>()
const emit = defineEmits<{ control: [action: 'resume' | 'pause' | 'cancel'] }>()
const progress = computed(() => props.task.progress)
const stopped = computed(() => ['paused', 'interrupted'].includes(props.task.status))
const title = computed(() => {
  if (stopped.value) return props.task.status === 'paused' ? '建档已暂停' : '建档已中断'
  if (progress.value?.phase === 'loading_model') return '正在加载本地模型'
  if (!progress.value) return '等待建立档案'
  return '正在建档'
})
</script>

<template>
  <div class="font-build" role="status">
    <div class="font-build__line">
      <span>{{ title }}<template v-if="progress"> · {{ progress.done }} / {{ progress.total }}</template></span>
      <UiButton v-if="stopped" size="xs" :disabled="disabled" @click="emit('control', 'resume')">继续建立</UiButton>
      <UiButton v-else-if="task.status === 'running'" size="xs" :disabled="disabled" @click="emit('control', 'pause')">暂停</UiButton>
      <UiButton variant="ghost" size="xs" :disabled="disabled" @click="emit('control', 'cancel')">取消建档</UiButton>
    </div>
    <UiProgressBar v-if="progress" :value="progress.done" :max="progress.total" label="字体建档进度" />
    <span v-if="progress?.current" class="font-build__current">{{ progress.current }} · {{ progress.stage }}/4</span>
  </div>
</template>

<style scoped>
.font-build { display: grid; min-width: 0; gap: 7px; font-size: 12px; }
.font-build__line { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }
.font-build__line > span { margin-right: auto; }
.font-build__current { color: var(--color-text-supporting); overflow-wrap: anywhere; }
</style>
