<script setup lang="ts">
import { computed, ref } from 'vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiField from '@/components/ui/UiField.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import UiInput from '@/components/ui/UiInput.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import { useInsightStore } from '@/stores/insightStore'
import type { BatchConfig } from '@/types/insight'
import InsightSettingsPanel from './InsightSettingsPanel.vue'
import { useInsightSettingsDraft } from './useInsightSettingsDraft'

const emit = defineEmits<{ 'update:config': [config: BatchConfig] }>()
const batch = useInsightStore().config.batch
const layers = ref(batch.layers.map(layer => ({ ...layer })))
const contextBatchCount = ref(batch.contextBatchCount)
const last = computed(() => layers.value.length - 1)

function addLayer(): void {
  layers.value.splice(last.value, 0, { name: `汇总层 ${last.value}`, unitsPerGroup: 5 })
}

useInsightSettingsDraft<BatchConfig>({
  sources: [layers, contextBatchCount],
  deep: true,
  buildDraft: () => ({
    contextBatchCount: contextBatchCount.value,
    layers: layers.value.map(layer => ({ ...layer })),
  }),
  emitDraft: config => emit('update:config', config),
})
</script>

<template>
  <InsightSettingsPanel
    class="batch-settings-tab"
    description="从原图开始批量分析，逐层汇总。概览、问答、时间线、续写和角色工坊共用全书上下文。"
  >
    <UiField variant="settings" label="分析层级" hint="每层接收上一层的结果，最后一层汇总全书。">
      <ol class="batch-settings-tab__layers">
        <li v-for="(layer, index) in layers" :key="index" class="batch-settings-tab__layer">
          <span class="batch-settings-tab__index">{{ index + 1 }}</span>
          <strong v-if="index === 0 || index === last">{{ layer.name }}</strong>
          <UiInput
            v-else
            v-model="layer.name"
            :aria-label="`第 ${index + 1} 层名称`"
            placeholder="层级名称"
            size="sm"
          />
          <span v-if="index === last" class="batch-settings-tab__rule">汇总全部单元</span>
          <div v-else class="batch-settings-tab__rule">
            每
            <UiNumberField
              :model-value="layer.unitsPerGroup"
              :input-id="`insight-batch-layer-units-${index}`"
              :aria-label="index === 0 ? '每批分析页数' : `第 ${index + 1} 层每组单元数`"
              :min="1"
              size="sm"
              @update:model-value="value => { if (value !== null) layer.unitsPerGroup = value }"
            />
            {{ index === 0 ? '页分析一次' : '个单元汇总' }}
          </div>
          <UiIconButton
            v-if="index > 0 && index < last"
            :label="`删除第 ${index + 1} 层`"
            @click="layers.splice(index, 1)"
          >
            <UiIcon name="trash" />
          </UiIconButton>
        </li>
      </ol>
      <ProductActionRow aria-label="分析层级操作" justify="start">
        <UiButton variant="secondary" type="button" size="sm" @click="addLayer">
          <UiIcon name="plus" />添加汇总层
        </UiButton>
      </ProductActionRow>
    </UiField>

    <UiField
      variant="settings"
      label="上文参考批次数"
      hint="分析新的一批原图时参考前几批的结果。设为 0 则不参考。"
      control-id="insight-batch-context-batch-count"
    >
      <UiNumberField
        v-model="contextBatchCount"
        input-id="insight-batch-context-batch-count"
        :min="0"
      />
    </UiField>
  </InsightSettingsPanel>
</template>

<style scoped>
.batch-settings-tab {
  container-type: inline-size;
}

.batch-settings-tab__layers {
  margin: 0 0 12px;
  padding: 0;
  list-style: none;
}

.batch-settings-tab__layer {
  display: grid;
  grid-template-columns: 24px minmax(0, 1fr) 224px 32px;
  align-items: center;
  gap: 12px;
  padding: 12px 0;
  border-bottom: 1px solid var(--color-border-default);
  font-size: 14px;
}

.batch-settings-tab__index {
  display: grid;
  place-items: center;
  height: 24px;
  color: var(--color-text-brand);
  background: var(--color-surface-muted);
  border-radius: 50%;
  font-size: 13px;
}

.batch-settings-tab__rule {
  --ui-number-field-width: 104px;

  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--color-text-secondary);
  font-size: 13px;
}

@container (max-width: 520px) {
  .batch-settings-tab__layer {
    grid-template-columns: 24px minmax(0, 1fr) 32px;
    gap: 8px;
  }

  .batch-settings-tab__rule {
    grid-area: 2 / 2 / 3 / -1;
  }
}
</style>
