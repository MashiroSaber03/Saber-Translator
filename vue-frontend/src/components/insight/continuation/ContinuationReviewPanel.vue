<script setup lang="ts">
import { computed } from 'vue'
import type { PageContent } from '@/api/continuation'
import UiButton from '@/components/ui/UiButton.vue'
import { adoptedVersion, type ContinuationImageVersion } from './pagePresentation'

const props = defineProps<{
  pages: PageContent[]
  page: PageContent
  candidate?: ContinuationImageVersion
  disabled?: boolean
}>()
const emit = defineEmits<{
  select: [ordinal: number]
  review: [ordinals?: number[], version?: number]
  repair: [ordinals: number[]]
}>()

const severityLabels = { blocking: '明显问题', review: '待确认', minor: '细节' }
const checked = computed(() => props.pages.filter(page => adoptedVersion(page)?.review))
const flagged = computed(() => checked.value.filter(page => adoptedVersion(page)?.review?.issues.length))
const blocked = computed(() => flagged.value.filter(page => adoptedVersion(page)?.review?.issues.some(issue => issue.severity === 'blocking')))
const repairs = computed(() => blocked.value.filter(page =>
  (page.review_redraws_remaining ?? 0) > 0 && adoptedVersion(page)?.review?.plannedPanelCount !== undefined,
))
const displayed = computed(() => props.candidate ?? adoptedVersion(props.page))
const repairCurrent = computed(() => !props.candidate && repairs.value.includes(props.page))
</script>

<template>
  <section class="continuation-review" aria-label="整话审片">
    <div class="continuation-review__actions">
      <UiButton variant="secondary" size="sm" :disabled="disabled" @click="emit('review')">审片整话</UiButton>
      <UiButton
        v-if="repairs.length > 1"
        variant="secondary"
        size="sm"
        :disabled="disabled"
        @click="emit('repair', repairs.map(page => page.page_number))"
      >
        重绘待修 {{ repairs.length }} 页
      </UiButton>
    </div>
    <p class="continuation-review__summary">已审 {{ checked.length }} 页 · {{ blocked.length }} 页有明显问题</p>
    <div v-if="flagged.length" class="continuation-review__actions" aria-label="有审片意见的页面">
      <UiButton
        v-for="flag in flagged"
        :key="flag.page_number"
        variant="toolbar"
        size="xs"
        :aria-current="flag.page_number === page.page_number ? 'page' : undefined"
        :disabled="disabled"
        @click="emit('select', flag.page_number)"
      >
        第 {{ flag.page_number }} 页
      </UiButton>
    </div>
    <div v-if="displayed" class="continuation-review__page">
      <div class="continuation-review__actions">
        <strong>第 {{ displayed.version }} 版</strong>
        <UiButton
          variant="link"
          size="sm"
          :disabled="disabled"
          @click="emit('review', [page.page_number], candidate?.version)"
        >
          {{ candidate ? '审片候选版' : '审片本页' }}
        </UiButton>
      </div>
      <ul v-if="displayed.review?.issues.length" class="continuation-review__findings">
        <li v-for="(issue, index) in displayed.review.issues" :key="index">
          <strong :data-severity="issue.severity">
            {{ severityLabels[issue.severity] }}<template v-if="issue.panel"> · {{ displayed.review.plannedPanelCount === undefined ? '画面' : '分镜' }}第 {{ issue.panel }} 格</template>
          </strong>
          <small v-if="issue.observedLocation">画面位置 {{ issue.observedLocation }}</small>
          <p>{{ issue.message }}</p>
          <small>{{ issue.fix }}</small>
        </li>
      </ul>
      <p v-else class="continuation-review__summary">{{ displayed.review ? '本次审片未发现明确问题。' : '此版本待审片。' }}</p>
      <UiButton v-if="repairCurrent" variant="secondary" size="sm" :disabled="disabled" @click="emit('repair', [page.page_number])">
        按审片意见重绘本页
      </UiButton>
      <p
        v-else-if="!candidate && !page.review_redraws_remaining && displayed.review?.issues.some(issue => issue.severity === 'blocking')"
        class="continuation-review__summary"
      >
        本页已用完按审片重绘次数，可在画面里手动调整。
      </p>
      <p
        v-else-if="!candidate && displayed.review?.plannedPanelCount === undefined && displayed.review?.issues.some(issue => issue.severity === 'blocking')"
        class="continuation-review__summary"
      >
        这版保留了旧审片意见。重绘前请重新审片。
      </p>
    </div>
  </section>
</template>

<style scoped>
.continuation-review,
.continuation-review__page,
.continuation-review__findings {
  display: grid;
  gap: 9px;
}

.continuation-review__actions {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}

.continuation-review__page {
  border-top: 1px solid var(--color-border-muted);
  padding-top: 10px;
}

.continuation-review__findings {
  margin: 0;
  padding: 0;
  list-style: none;
}

.continuation-review__findings li {
  display: grid;
  gap: 4px;
  padding: 8px 10px;
  border-radius: 6px;
  background: var(--color-surface-quiet);
}

.continuation-review__findings strong {
  font-size: .78rem;
}

.continuation-review__findings strong[data-severity="blocking"] {
  color: var(--color-text-danger);
}

.continuation-review__findings p,
.continuation-review__summary {
  margin: 0;
  font-size: .86rem;
}

.continuation-review__findings small,
.continuation-review__summary {
  color: var(--color-text-secondary);
}
</style>
