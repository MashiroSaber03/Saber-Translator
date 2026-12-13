<script setup lang="ts">
import { ref } from 'vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiFileInput from '@/components/ui/UiFileInput.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductAvatar from '@/components/product/ProductAvatar.vue'
import type { CharacterStudioDocument, CharacterStudioEditorPendingState } from '@/types/characterStudio'
import type { CharacterStudioGenerationSection } from '@/types/characterStudioDocument'
import { displayStudioText } from '@/utils/characterStudioGreetings'
import { isStudioCardRegeneration } from '@/utils/characterStudioDocumentContent'

defineProps<{
  avatarUrl: string
  avatarBusy?: boolean
  document: CharacterStudioDocument
  formatOrigin: (origin: CharacterStudioDocument['origin']['type']) => string
  isGenerationLocked: boolean
  isGenerating: (section: CharacterStudioGenerationSection) => boolean
  pendingState: CharacterStudioEditorPendingState
}>()

const emit = defineEmits<{
  (event: 'update-avatar', file: File | null): void
  (event: 'delete'): void
  (event: 'generate', section: CharacterStudioGenerationSection): void
}>()

const avatarInput = ref<InstanceType<typeof UiFileInput> | null>(null)

function selectAvatar(files: File[]) {
  const file = files[0]
  avatarInput.value?.clear()
  if (file) emit('update-avatar', file)
}
</script>

<template>
  <section class="studio-hero-section">
    <div class="studio-hero-section__main">
      <ProductAvatar
        class="studio-hero-section__avatar"
        :image-src="avatarUrl"
        label="角色头像"
        :fallback-text="document.identity.name"
        size="hero"
        shape="portrait"
      />
      <div class="studio-hero-section__copy">
        <div class="studio-hero-section__heading">
          <h2 class="studio-hero-section__title">{{ document.meta.title || document.identity.name }}</h2>
          <span class="studio-hero-section__meta-pill">{{
            document.identity.design
              ? document.identity.design.kind === 'story' ? '剧情角色卡' : '人格角色卡'
              : formatOrigin(document.origin.type)
          }}</span>
        </div>
        <p class="studio-hero-section__description" :title="document.identity.description || document.identity.personality">
          {{ displayStudioText(document.identity.description || document.identity.personality, document.identity) || '可在角色设定中填写简介，或让 AI 根据原作补全。' }}
        </p>
        <div class="studio-hero-section__meta">
          <span v-if="document.origin.source_character">来自「{{ document.origin.source_character }}」</span>
          <span v-if="document.meta.tags.length">{{ document.meta.tags.length }} 个标签</span>
          <span v-if="document.status.frozen_sections.length">已保护 {{ document.status.frozen_sections.length }} 项</span>
          <UiButton
            variant="link"
            size="xs"
            :disabled="avatarBusy || pendingState.deleting || isGenerationLocked"
            @click="avatarInput?.click()"
          >
            {{ avatarBusy ? '保存图片中...' : avatarUrl ? '更换图片' : '上传图片' }}
          </UiButton>
          <UiButton
            v-if="avatarUrl"
            variant="link"
            size="xs"
            :disabled="avatarBusy || pendingState.deleting || isGenerationLocked"
            @click="emit('update-avatar', null)"
          >
            移除图片
          </UiButton>
          <UiFileInput
            ref="avatarInput"
            hidden
            accept="image/*"
            aria-label="上传角色图片"
            :disabled="avatarBusy || pendingState.deleting || isGenerationLocked"
            @files-change="selectAvatar"
          />
        </div>
      </div>
    </div>
    <ProductActionRow justify="start" class="studio-hero-section__actions" aria-label="角色概览操作">
      <UiButton
        variant="primary"
        size="sm"
        :disabled="isGenerationLocked"
        @click="$emit('generate', 'full')"
      >
        {{ isGenerating('full') ? '正在生成角色卡…' : isStudioCardRegeneration(document) ? '重新生成整卡' : 'AI 一键补全整卡' }}
      </UiButton>
      <UiButton
        variant="secondary"
        size="sm"
        :disabled="isGenerationLocked"
        @click="$emit('generate', 'review')"
      >
        {{ isGenerating('review') ? '审查中...' : 'AI 审查当前角色' }}
      </UiButton>
      <UiButton
        class="studio-hero-section__delete"
        variant="link"
        size="xs"
        tone="danger"
        :disabled="pendingState.deleting || isGenerationLocked"
        @click="$emit('delete')"
      >
        {{ pendingState.deleting ? '删除中...' : '删除文档' }}
      </UiButton>
    </ProductActionRow>
  </section>
</template>

<style scoped>
.studio-hero-section {
  display: grid;
  gap: 12px;
  min-width: 0;
}

.studio-hero-section__main {
  display: flex;
  gap: 14px;
  align-items: center;
}

.studio-hero-section__avatar {
  --product-avatar-width: 68px;
  --product-avatar-height: 88px;
  --product-avatar-radius: 8px;
  --product-avatar-font-size: 24px;
  --product-avatar-background: var(--studio-surface-tint);
  --product-avatar-color: var(--color-text-link-strong);
}

.studio-hero-section__copy {
  min-width: 0;
}

.studio-hero-section__heading,
.studio-hero-section__meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 10px;
  font-size: 12px;
  color: var(--studio-text-muted);
}

.studio-hero-section__title {
  margin: 0;
  font-size: 20px;
  color: var(--color-text-heading);
  overflow-wrap: anywhere;
}

.studio-hero-section__description {
  display: -webkit-box;
  margin: 4px 0;
  overflow: hidden;
  color: var(--studio-text-default);
  font-size: 13px;
  line-height: 1.55;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
}

.studio-hero-section__meta-pill {
  border-inline-start: 1px solid var(--studio-border-strong);
  padding-inline-start: 10px;
}

.studio-hero-section__actions {
  gap: 6px;
}

.studio-hero-section__delete {
  margin-inline-start: auto;
}
</style>
