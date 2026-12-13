<script setup lang="ts">
import { computed, ref } from 'vue'
import ProductSegmentedTabs from '@/components/product/ProductSegmentedTabs.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiCheckbox from '@/components/ui/UiCheckbox.vue'
import { allFacets, coreFacets, facetGroups, facetLabels, personalityPresets } from '@/config/studioPersonality'
import type { StudioPersonalityFacet } from '@/types/characterStudio'

const selected = defineModel<StudioPersonalityFacet[]>({ default: () => [...coreFacets] })
const expanded = ref(false)
const preset = computed(() => personalityPresets.find(({ items }) =>
  items.length === selected.value.length && items.every(key => selected.value.includes(key))
))
const summary = computed(() => {
  if (preset.value) return preset.value.hint
  if (expanded.value) return '自定义范围 · 只提取勾选的内容，缺少依据的特征会留空。'
  const hasCore = coreFacets.every(key => selected.value.includes(key))
  const others = selected.value.filter(key => !hasCore || !coreFacets.includes(key))
  return (hasCore ? '纯粹人格 + ' : '自定义范围 · ') + others.map(key => facetLabels[key]).join('、')
})

function apply(id: string) {
  const next = personalityPresets.find(item => item.id === id)
  if (next) selected.value = [...next.items]
}

function toggle(key: StudioPersonalityFacet, checked: boolean) {
  selected.value = allFacets.filter(item => item === key ? checked : selected.value.includes(item))
}
</script>

<template>
  <section class="personality-scope" aria-label="人格提取范围">
    <div class="personality-scope__heading">
      <strong>提取范围</strong>
      <UiButton variant="link" size="sm" :aria-expanded="expanded" @click="expanded = !expanded">
        {{ expanded ? '收起选项' : '自选内容' }} · {{ selected.length }}/{{ allFacets.length }}
      </UiButton>
    </div>
    <ProductSegmentedTabs
      :tabs="personalityPresets" :active-tab="preset?.id ?? ''" aria-label="提取预设"
      @update:active-tab="apply"
    />
    <p class="personality-scope__hint" aria-live="polite">{{ summary }}</p>
    <div v-if="expanded" class="personality-scope__fields">
      <div v-for="group in facetGroups" :key="group.title" class="personality-scope__group">
        <span>{{ group.title }}</span>
        <div class="personality-scope__grid">
          <UiCheckbox
            v-for="key in group.items" :key="key" :label="facetLabels[key]"
            :model-value="selected.includes(key)" :disabled="selected.length === 1 && selected[0] === key"
            @change="toggle(key, $event)"
          />
        </div>
      </div>
      <span v-if="selected.length === 1" class="personality-scope__hint">至少保留一项。要替换它，请先勾选另一项。</span>
    </div>
  </section>
</template>

<style scoped>
.personality-scope {
  display: grid;
  min-width: 0;
  gap: 6px;
}

.personality-scope__heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.personality-scope__hint,
.personality-scope__group > span {
  color: var(--color-text-supporting);
  font-size: 13px;
  line-height: 1.6;
  margin: 0;
}

.personality-scope__fields,
.personality-scope__group {
  display: grid;
  gap: 8px;
}

.personality-scope__fields {
  padding-block: 8px;
  gap: 14px;
  font-size: 14px;
}

.personality-scope__grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(135px, 100%), 1fr));
  gap: 10px 12px;
}

@media (--breakpoint-sm-down) {
  .personality-scope {
    --product-segmented-tabs-tab-padding: 7px 4px;
    --product-segmented-tabs-tab-font-size: 13px;
  }
}
</style>
