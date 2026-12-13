<script setup lang="ts">
import { ref } from 'vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductRecordCard from '@/components/product/ProductRecordCard.vue'
import ProductSegmentedTabs from '@/components/product/ProductSegmentedTabs.vue'
import UiButton from '@/components/ui/UiButton.vue'
import CardWritingOptions from './CardWritingOptions.vue'
import UiField from '@/components/ui/UiField.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiInput from '@/components/ui/UiInput.vue'
import { coreFacets } from '@/config/studioPersonality'
import type { CharacterStudioCandidate, StudioCandidateCreation, StudioCardDesign } from '@/types/characterStudio'

const props = defineProps<{ candidate: CharacterStudioCandidate; busy: boolean }>()
const emit = defineEmits<{
  create: [request: StudioCandidateCreation]
  cancel: []
}>()
const modes = [
  { id: 'story', icon: 'book-open', name: '剧情角色卡', detail: '进入原作世界，用你的选择改变故事。' },
  { id: 'personality', icon: 'message', name: '人格角色卡', detail: '选择要保留的特征，自由设定新角色。' },
] as const
const names = [
  { id: 'original', label: '保留原名' },
  { id: 'custom', label: '自定义名字' },
  { id: 'unbound', label: '不绑定名字' },
]
const customName = ref('')
const defaults = { setting: '', playerRole: '', direction: '', usePages: true }
const options: Record<StudioCardDesign['kind'], StudioCardDesign> = {
  story: { ...defaults, kind: 'story', nameMode: 'original' },
  personality: { ...defaults, kind: 'personality', nameMode: 'unbound', facets: [...coreFacets] },
}
const design = ref<StudioCardDesign>(options.story)

function choose(kind: StudioCardDesign['kind']) {
  options[kind].usePages = design.value.usePages
  design.value = options[kind]
}

function create() {
  const { kind, nameMode } = design.value
  emit('create', {
    candidateId: props.candidate.id,
    title: kind === 'personality' && nameMode === 'custom' ? customName.value.trim() : undefined,
    design: { ...design.value },
  })
}
</script>

<template>
  <section class="card-creation" aria-label="生成角色卡">
    <div class="card-creation__body">
      <div class="card-creation__header">
        <div>
          <h3 class="card-creation__title">{{ candidate.name }}</h3>
          <p class="card-creation__source">{{ candidate.key_moment_count }} 个关键时刻 · {{ candidate.related_page_count }} 张关联原页</p>
        </div>
        <UiButton variant="secondary" size="sm" :disabled="busy" @click="emit('cancel')">返回列表</UiButton>
      </div>
      <p v-if="candidate.profile" class="card-creation__profile" :title="candidate.profile">{{ candidate.profile }}</p>
      <div class="card-creation__modes">
        <ProductRecordCard
          v-for="item in modes"
          :key="item.id"
          as="button"
          class="card-creation__mode"
          :aria-pressed="design.kind === item.id"
          :disabled="busy"
          @click="choose(item.id)"
        >
          <span class="card-creation__label">
            <UiIcon :name="item.icon" :size="18" />
            {{ item.name }}
            <UiIcon v-if="design.kind === item.id" class="card-creation__check" name="check" :size="17" />
          </span>
          <span class="card-creation__detail">{{ item.detail }}</span>
        </ProductRecordCard>
      </div>
      <CardWritingOptions v-model="design" source>
        <div class="card-creation__naming">
          <strong>角色命名</strong>
          <ProductSegmentedTabs
            :tabs="names" :active-tab="design.nameMode" aria-label="角色命名方式" appearance="radio"
            @update:active-tab="design.nameMode = $event as StudioCardDesign['nameMode']"
          />
        </div>
        <UiField v-if="design.nameMode === 'custom'" label="角色名字" control-id="new-card-name" variant="settings">
          <UiInput id="new-card-name" v-model="customName" placeholder="输入你想使用的名字" variant="studio" />
        </UiField>
        <p v-else-if="design.nameMode === 'unbound'" class="card-creation__hint">
          在对话中取名，或导出后将「未命名角色」改为你取的名字。
        </p>
      </CardWritingOptions>
    </div>
    <div class="card-creation__footer">
      <p class="card-creation__usage">
        制卡通常调用模型 {{ design.kind === 'personality' ? '2' : design.usePages ? '1–3' : '1–2' }} 次。长对话会额外调用模型整理记忆。
      </p>
      <ProductActionRow justify="end" aria-label="生成操作">
        <UiButton
          variant="primary"
          :disabled="busy || (design.kind === 'personality' && design.nameMode === 'custom' && !customName.trim())"
          @click="create"
        >
          <UiIcon name="sparkles" :size="16" />
          {{ busy ? '创建中...' : design.kind === 'story' ? '生成剧情卡' : '生成人格卡' }}
        </UiButton>
      </ProductActionRow>
    </div>
  </section>
</template>

<style scoped>
.card-creation {
  display: grid;
  grid-template-rows: minmax(0, 1fr) auto;
  min-width: 0;
  min-height: 0;
  height: 100%;
}

.card-creation__body {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  grid-auto-rows: max-content;
  align-content: start;
  overflow: auto;
  padding: 20px 22px;
  gap: 14px;
}

.card-creation__header,
.card-creation__naming,
.card-creation__label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.card-creation__naming {
  flex-wrap: wrap;
  justify-content: flex-start;
  gap: 8px 18px;

  --product-segmented-tabs-tab-font-size: 14px;
  --product-segmented-tabs-gap: 16px;
  --product-segmented-tabs-padding: 0;
  --product-segmented-tabs-border: transparent;
  --product-segmented-tabs-background: transparent;
}

.card-creation__naming + .card-creation__hint {
  margin-top: -8px;
}

.card-creation__title {
  font-size: 21px;
  color: var(--color-text-heading);
  margin: 0;
}

.card-creation__source,
.card-creation__detail,
.card-creation__hint {
  font-size: 13px;
  line-height: 1.65;
  color: var(--color-text-supporting);
  font-weight: 400;
  margin: 4px 0 0;
}

.card-creation__profile {
  display: -webkit-box;
  overflow: hidden;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  margin: -6px 0 0;
  font-size: 14px;
  line-height: 1.7;
  overflow-wrap: anywhere;
}

.card-creation__modes {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}

.card-creation__mode {
  --product-record-card-padding: 18px;
  --product-record-card-radius: 10px;
  --product-record-card-border: var(--color-border-default);

  text-align: left;
}

.card-creation__mode[aria-pressed="true"] {
  --product-record-card-background: color-mix(in srgb, var(--color-action-brand) 6%, var(--color-surface-card));
  --product-record-card-border: var(--color-action-brand);

  color: var(--color-text-link-strong);
}

.card-creation__label {
  font-size: 15px;
  font-weight: 600;
  justify-content: flex-start;
}

.card-creation__check {
  margin-left: auto;
}

.card-creation__detail {
  display: block;
  margin-top: 9px;
}

.card-creation__footer {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  gap: 14px;
  padding: 14px 22px;
  border-top: 1px solid var(--color-border-default);
}

.card-creation__usage {
  font-size: 13px;
  line-height: 1.6;
  margin: 0;
  color: var(--color-text-supporting);
}

@media (--breakpoint-sm-down) {
  .card-creation__body,
  .card-creation__footer {
    gap: 12px;
    padding: 12px 16px;
  }

  .card-creation__usage {
    font-size: 12px;
  }

  .card-creation__modes {
    grid-template-columns: 1fr;
    gap: 8px;
  }

  .card-creation__mode {
    --product-record-card-padding: 12px;
  }
}
</style>
