<script setup lang="ts">
import { shallowRef } from 'vue'
import ProductSegmentedTabs from '@/components/product/ProductSegmentedTabs.vue'
import TranslationSettings from './TranslationSettings.vue'
import HqTranslationSettings from './HqTranslationSettings.vue'
import ImageTranslationSettings from './ImageTranslationSettings.vue'
import ProofreadingSettings from './ProofreadingSettings.vue'

const tabs = [
  { id: 'standard', label: '普通翻译', component: TranslationSettings },
  { id: 'hq', label: '高质量翻译', component: HqTranslationSettings },
  { id: 'image', label: '生图翻译', component: ImageTranslationSettings },
  { id: 'proofreading', label: 'AI 校对', component: ProofreadingSettings },
]
const activeTab = shallowRef(tabs[0]!)

function setActiveTab(id: string) {
  const tab = tabs.find(option => option.id === id)
  if (tab) activeTab.value = tab
}
</script>

<template>
  <div>
    <ProductSegmentedTabs
      :tabs="tabs"
      :active-tab="activeTab.id"
      aria-label="翻译方式"
      layout="scroll"
      class="translation-service-settings__tabs"
      @update:active-tab="setActiveTab"
    />
    <KeepAlive>
      <component :is="activeTab.component" />
    </KeepAlive>
  </div>
</template>

<style scoped>
.translation-service-settings__tabs {
  width: fit-content;
  max-width: 100%;
  margin-bottom: 16px;
}

@media (--breakpoint-md-down) {
  .translation-service-settings__tabs {
    --product-segmented-tabs-tab-font-size: 14px;
    --product-segmented-tabs-tab-padding: 8px;
  }
}
</style>
