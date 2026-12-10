<script setup lang="ts">
import { computed } from 'vue'
import { useRouter } from 'vue-router'
import ProductRecordCard from '@/components/product/ProductRecordCard.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import { usePublicUserAccess } from '@/composables/usePublicUserAccess'

defineProps<{ bookId: string }>()

const router = useRouter()
const access = usePublicUserAccess()

const features = [
  {
    route: 'manga-continuation',
    title: '漫画续写',
    description: '沿着原作续写故事，规划分镜、生成画面并整理出稿。',
    icon: 'palette',
    permission: 'insight',
  },
  {
    route: 'character-studio',
    title: '角色工坊',
    description: '根据漫画分析制作角色卡，编辑设定、世界书和对话。',
    icon: 'users',
    permission: 'characterStudio',
  },
] as const

const availableFeatures = computed(() => features.filter(feature => access.featureAllowed(feature.permission)))
</script>

<template>
  <div class="experimental-features">
    <ProductRecordCard v-for="feature in availableFeatures" :key="feature.route" class="experimental-features__entry">
      <template #icon><UiIcon :name="feature.icon" :size="21" /></template>
      <template #meta><h3>{{ feature.title }}</h3></template>
      <p>{{ feature.description }}</p>
      <template #footer>
        <UiButton variant="secondary" @click="router.push({ name: feature.route, query: { book: bookId } })">
          打开{{ feature.title }}
          <UiIcon name="chevron-right" :size="16" />
        </UiButton>
      </template>
    </ProductRecordCard>
  </div>
</template>

<style scoped>
.experimental-features {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 248px), 1fr));
  align-items: stretch;
  gap: 14px;
  max-width: 960px;
  margin-inline: auto;
  padding: clamp(12px, 3vw, 28px);
}

.experimental-features__entry {
  --product-record-card-padding: 18px;
  --product-record-card-gap: 12px;
}

.experimental-features h3 {
  margin: 0;
  font-size: 1.05rem;
  color: var(--color-text-heading);
}

.experimental-features p {
  margin: 0;
  color: var(--color-text-secondary);
  line-height: 1.6;
}
</style>
