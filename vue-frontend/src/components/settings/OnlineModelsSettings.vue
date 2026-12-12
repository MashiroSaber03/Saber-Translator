<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import ProductChipList, { type ProductChipItem } from '@/components/product/ProductChipList.vue'
import ProductSearchField from '@/components/product/ProductSearchField.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import {
  ONLINE_MODEL_LABELS, onlineModelLabel, onlineModelName, onlineModelSupplierLabel,
  type OnlineModelChoice, type OnlineModelOperation,
} from '@/config/onlineModels'
import { useOnlineModelsStore } from '@/stores/onlineModelsStore'
import OnlineModelEditor from './OnlineModelEditor.vue'
import OnlineModelTags from './OnlineModelTags.vue'

const store = useOnlineModelsStore()
const query = ref('')
const filters = ref<OnlineModelOperation[]>([])
const editing = ref<OnlineModelChoice | null>()

const tagItems = computed<ProductChipItem[]>(() => Object.entries(ONLINE_MODEL_LABELS).map(([id, label]) => ({
  id,
  label,
  interactive: true,
  selected: filters.value.includes(id as OnlineModelOperation),
})))
const models = computed(() => {
  const search = query.value.trim().toLocaleLowerCase()
  return store.choices.filter(model =>
    (!filters.value.length || filters.value.includes(model.operation))
    && onlineModelLabel(model).toLocaleLowerCase().includes(search),
  )
})

onMounted(() => void store.load())

function toggleTag(id: string | number) {
  const tag = id as OnlineModelOperation
  filters.value = filters.value.includes(tag)
    ? filters.value.filter(value => value !== tag)
    : [...filters.value, tag]
}

function closeEditor() {
  editing.value = undefined
}
</script>

<template>
  <div class="online-models">
    <div class="online-models__toolbar">
      <ProductSearchField
        v-model="query" class="online-models__search" size="sm"
        placeholder="搜索供应商或模型名" aria-label="搜索在线模型"
      />
      <ProductChipList
        class="online-models__filters" aria-label="按能力筛选"
        :items="tagItems" @select="toggleTag"
      />
      <UiButton
        class="online-models__add" variant="primary" size="sm" type="button"
        :disabled="!store.loaded || store.loading || !!store.error" @click="editing = null"
      >
        <UiIcon name="plus" size="16" />
        添加模型
      </UiButton>
    </div>
    <ProductStatusBanner v-if="store.error" tone="danger" role="alert">
      {{ store.error }}
      <UiButton variant="link" type="button" @click="store.load(true)">重试</UiButton>
    </ProductStatusBanner>
    <div v-else-if="models.length" class="online-models__grid">
      <UiButton
        v-for="model in models" :key="model.id" type="button" variant="card-action"
        class="online-models__card" :title="onlineModelLabel(model)" @click="editing = model"
      >
        <span class="online-models__supplier" :class="{ 'online-models__supplier--standalone': !onlineModelName(model) }">
          {{ onlineModelSupplierLabel(model) }}
        </span>
        <span v-if="onlineModelName(model)" class="online-models__name">{{ onlineModelName(model) }}</span>
        <OnlineModelTags class="online-models__card-tags" :operation="model.operation" />
      </UiButton>
    </div>
    <p v-else class="online-models__empty" role="status">
      {{ store.loading ? '正在读取在线模型…' : query || filters.length ? '没有符合条件的模型' : '尚未添加在线模型' }}
    </p>

    <OnlineModelEditor
      v-if="editing !== undefined" :model="editing ?? undefined"
      @close="closeEditor" @saved="closeEditor"
    />
  </div>
</template>

<style scoped>
.online-models {
  container-type: inline-size;
  display: grid;
  gap: 12px;
}

.online-models__toolbar {
  display: grid;
  grid-template-columns: minmax(160px, 230px) 1fr auto;
  align-items: center;
  gap: 12px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--color-border-muted);
}

.online-models__search {
  --ui-input-sm-min-height: 36px;
  --ui-input-sm-padding: 8px 36px 8px 36px;

  min-width: 0;
}

.online-models__add {
  --ui-button-primary-background: var(--color-surface-brand);
  --ui-button-primary-hover-background: var(--color-surface-brand-strong);
  --ui-button-primary-shadow: none;
  --ui-button-primary-hover-shadow: none;
  --ui-button-primary-hover-transform: none;

  display: inline-flex;
  align-items: center;
  gap: 5px;
  min-height: 36px;
}

.online-models__filters {
  --product-chip-list-neutral-background: transparent;
  --product-chip-list-custom-background: var(--color-focus-brand-soft);
  --product-chip-list-custom-text: var(--color-text-brand);
  --product-chip-list-custom-border: var(--color-border-brand);
}

.online-models__grid {
  --online-model-card-min-width: 174px;

  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, var(--online-model-card-min-width)), 1fr));
  gap: 10px;
}

.online-models__card {
  display: grid;
  grid-row: span 3;
  grid-template-rows: subgrid;
  align-items: start;
  row-gap: 4px;
  padding: 10px 11px;
  min-width: 0;
  border: 1px solid var(--color-border-muted);
  border-radius: 10px;
  background: var(--color-surface-card);
  text-align: left;
  white-space: normal;
}

.online-models__card:hover {
  border-color: var(--color-border-subtle);
  background: var(--color-surface-quiet);
}

.online-models__card:focus-visible {
  border-color: var(--color-border-brand);
}

.online-models__supplier {
  grid-row: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--color-text-secondary);
  font-size: 12px;
  line-height: 1.35;
}

.online-models__supplier--standalone {
  grid-row: 1 / 3;
  color: var(--color-text-strong);
  font-size: 14px;
  font-weight: 600;
}

.online-models__name {
  display: -webkit-box;
  grid-row: 2;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
  overflow: hidden;
  overflow-wrap: anywhere;
  color: var(--color-text-strong);
  font-size: 14px;
  font-weight: 600;
  line-height: 1.35;
}

.online-models__card-tags {
  grid-row: 3;
  justify-self: start;
}

.online-models__empty {
  margin: 0;
  padding: 22px 0;
  text-align: center;
  color: var(--color-text-supporting);
}

@container (max-width: 720px) {
  .online-models__toolbar {
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 9px;
  }

  .online-models__filters {
    grid-column: 1 / -1;
    grid-row: 2;
  }
}

@media (--breakpoint-md-down) {
  .online-models__grid {
    --online-model-card-min-width: 154px;
  }
}
</style>
