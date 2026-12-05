<script setup lang="ts">
import UiField from '@/components/ui/UiField.vue'
import UiFormGrid from '@/components/ui/UiFormGrid.vue'
import ProductFormSection from '@/components/product/ProductFormSection.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import UiSwitch from '@/components/ui/UiSwitch.vue'
import { useSettingsStore } from '@/stores/settings'
import { computed } from 'vue'
import { usePublicUserAccess } from '@/composables/usePublicUserAccess'
import { MAX_DEEP_LEARNING_CONCURRENCY, MAX_STAGE_CONCURRENCY, PARALLEL_STAGE_KINDS, type ParallelStageKind } from '@/constants'
import { stepKindLabel } from '@/utils/taskDisplay'

const settingsStore = useSettingsStore()
const publicAccess = usePublicUserAccess()
const parallelAllowed = computed(() => publicAccess.parallelAllowed())
const maxConcurrency = computed(() => Math.min(
  MAX_DEEP_LEARNING_CONCURRENCY,
  publicAccess.maxDeepLearningConcurrency() ?? MAX_DEEP_LEARNING_CONCURRENCY,
))
const parallelEnabled = computed(() => (
  parallelAllowed.value && settingsStore.settings.parallel.enabled
))
const deepLearningConcurrency = computed(() => Math.min(
  settingsStore.settings.parallel.deepLearningLockSize,
  maxConcurrency.value,
))
const stages = PARALLEL_STAGE_KINDS.map(kind => ({
  kind,
  label: `${stepKindLabel(kind)}（${kind === 'hq_translate' || kind === 'proofread' ? '批' : '页'}）`,
}))

function updateParallelEnabled(value: boolean): void {
  if (!parallelAllowed.value) return
  settingsStore.updateParallel({ enabled: value })
}

function updateLockSize(value: number | null): void {
  if (value === null || !Number.isInteger(value) || value < 1) return
  settingsStore.updateParallel({
    deepLearningLockSize: Math.min(value, maxConcurrency.value),
  })
}

function updateActiveStages(value: number | null): void {
  if (value === null || !Number.isInteger(value)) return
  settingsStore.updateParallel({ maxActiveStages: value })
}

function updateStageConcurrency(kind: ParallelStageKind, value: number | null): void {
  if (value === null || !Number.isInteger(value)) return
  settingsStore.updateParallel({
    stageConcurrency: { ...settingsStore.settings.parallel.stageConcurrency, [kind]: value },
  })
}
</script>

<template>
  <div class="parallel-settings">
    <ProductFormSection>
      <template #title>并行翻译</template>

      <UiField
        variant="settings"
        label="启用并行模式"
        control="checkbox"
        hint="使用流水线并行处理，可能提升批量翻译速度"
      >
        <UiSwitch
          :model-value="parallelEnabled"
          accessibility-label="启用并行模式"
          :disabled="!parallelAllowed"
          @change="updateParallelEnabled"
        />
      </UiField>

      <UiField
        variant="settings"
        label="同时运行的阶段数"
        control-id="parallelMaxActiveStages"
        hint="限制同时占用并行名额的阶段数。0 沿用默认调度。"
        :class="{ 'parallel-settings__field--disabled': !parallelEnabled }"
      >
        <UiNumberField
          :model-value="settingsStore.settings.parallel.maxActiveStages"
          input-id="parallelMaxActiveStages"
          aria-label="同时运行的阶段数"
          :min="0"
          :max="PARALLEL_STAGE_KINDS.length"
          controls
          :disabled="!parallelEnabled"
          @update:model-value="updateActiveStages"
        />
      </UiField>

      <UiField
        variant="settings"
        label="深度学习并发数"
        control-id="parallelDeepLearningLockSize"
        hint="检测、OCR、颜色提取、修复和超分共享的并发总数，建议 1–2。"
        :class="{ 'parallel-settings__field--disabled': !parallelEnabled }"
      >
        <UiNumberField
          :model-value="deepLearningConcurrency"
          input-id="parallelDeepLearningLockSize"
          aria-label="深度学习并发数"
          :min="1"
          :max="maxConcurrency"
          controls
          :disabled="!parallelAllowed || !parallelEnabled"
          @update:model-value="updateLockSize"
        />
      </UiField>

      <details v-if="parallelEnabled" class="parallel-settings__stages">
        <summary>各阶段并行数</summary>
        <p>高质量翻译和 AI 校对按批计，每批页数在翻译服务里设置。需要独占推理的本地模型一次处理一页。</p>
        <UiFormGrid>
          <UiField
            v-for="stage in stages"
            :key="stage.kind"
            variant="settings"
            :label="stage.label"
            :control-id="`parallelStage-${stage.kind}`"
          >
            <UiNumberField
              :model-value="settingsStore.settings.parallel.stageConcurrency[stage.kind]"
              :input-id="`parallelStage-${stage.kind}`"
              :aria-label="stage.label"
              :min="1"
              :max="MAX_STAGE_CONCURRENCY"
              controls
              @update:model-value="updateStageConcurrency(stage.kind, $event)"
            />
          </UiField>
        </UiFormGrid>
      </details>

      <div class="parallel-settings__note" v-if="parallelEnabled">
        <div class="parallel-settings__note-title">
          <UiIcon name="alert-triangle" />
          <span>注意事项</span>
        </div>
        <ul class="parallel-settings__note-list">
          <li class="parallel-settings__note-item">深度学习共享并发设为 1 时，每次运行一个深度学习步骤，翻译等其他阶段仍可并行</li>
          <li class="parallel-settings__note-item">增大并发数可能加速处理，但会占用更多GPU/CPU资源</li>
          <li class="parallel-settings__note-item">如果遇到显存不足，请将并发数设为1</li>
        </ul>
      </div>
      <p v-if="!parallelAllowed" class="parallel-settings__policy-note">
        管理员已关闭普通用户的并行模式，任务将按顺序执行。
      </p>
    </ProductFormSection>
  </div>
</template>

<style scoped>
.parallel-settings {
  --parallel-settings-note-background: var(--color-status-warning-surface-soft);
  --parallel-settings-note-border: color-mix(in srgb, var(--color-status-warning) 30%, transparent);
  --parallel-settings-note-title: var(--color-status-warning);
}

.parallel-settings__field--disabled {
  opacity: 0.5;
  pointer-events: none;
}

.parallel-settings__stages {
  margin-top: 12px;
}

.parallel-settings__stages summary {
  font-weight: 600;
  cursor: pointer;
}

.parallel-settings__stages p {
  margin: 8px 0 12px;
  color: var(--color-text-supporting);
  font-size: 12px;
}

.parallel-settings__note {
  margin-top: 12px;
  padding: 10px 12px;
  background: var(--parallel-settings-note-background);
  border: 1px solid var(--parallel-settings-note-border);
  border-radius: 6px;
  font-size: 12px;
}

.parallel-settings__policy-note {
  margin: 10px 0 0;
  color: var(--color-text-supporting);
  font-size: 12px;
}

.parallel-settings__note-title {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--parallel-settings-note-title);
  font-weight: 500;
  margin-bottom: 6px;
}

.parallel-settings__note-list {
  margin: 0;
  padding-left: 18px;
  color: var(--color-text-supporting);
}

.parallel-settings__note-item {
  margin: 3px 0;
}
</style>
