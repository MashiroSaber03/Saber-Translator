<script setup lang="ts">
import { useId } from 'vue'
import UiCheckbox from '@/components/ui/UiCheckbox.vue'
import UiField from '@/components/ui/UiField.vue'
import UiInput from '@/components/ui/UiInput.vue'
import UiTextarea from '@/components/ui/UiTextarea.vue'
import PersonalityScope from './PersonalityScope.vue'
import type { StudioCardDesign } from '@/types/characterStudio'

defineProps<{ editing?: boolean; source: boolean }>()
const design = defineModel<StudioCardDesign>({ required: true })
const prefix = useId()
</script>

<template>
  <template v-if="design.kind === 'personality'">
    <PersonalityScope v-model="design.facets" />
    <slot />
  </template>
  <details class="writing-options__options">
    <summary>
      <template v-if="design.kind === 'story'">
        {{ editing ? '整卡生成偏好' : '自定义设定' }}
        <span>{{ editing ? '下次生成时使用' : '留空由 AI 构思' }}</span>
      </template>
      <template v-else>
        新角色设定
        <span>{{ design.direction.trim() ? '已填写' : '可选，留空不添加背景' }}</span>
      </template>
    </summary>
    <div class="writing-options__fields">
      <template v-if="design.kind === 'story'">
        <UiField label="故事起点" :control-id="`${prefix}-setting`" variant="settings">
          <UiInput :id="`${prefix}-setting`" v-model="design.setting" placeholder="例如，文化祭前一天的傍晚" variant="studio" />
        </UiField>
        <UiField label="我在故事里的身份" :control-id="`${prefix}-player`" variant="settings">
          <UiInput :id="`${prefix}-player`" v-model="design.playerRole" placeholder="例如，负责舞台道具的同学" variant="studio" />
        </UiField>
      </template>
      <UiField class="writing-options__direction" :label="design.kind === 'story' ? '剧情方向' : '新身份与世界背景'" :control-id="`${prefix}-direction`" variant="settings">
        <UiTextarea
          :id="`${prefix}-direction`" v-model="design.direction" :rows="3" variant="studio"
          :placeholder="design.kind === 'story' ? '例如，围绕一次误会展开，让我自己判断要不要追查' : '例如，在星际港口工作的维修师。这里填写的设定优先于原作。'"
        />
      </UiField>
    </div>
  </details>
  <p v-if="editing && design.kind === 'personality'" class="writing-options__hint">
    修改后在下次生成时生效。要更新所有未钉住的内容，请重新生成整卡。已有对话会保留。
  </p>
  <div v-if="source">
    <UiCheckbox v-model="design.usePages" label="参考原作画面" />
    <p class="writing-options__hint">
      {{ design.usePages ? '配置视觉模型后，会发送最多 4 张关联原页，核对说话方式与动作。' : '仅读取现有漫画分析，不发送原页。' }}
    </p>
  </div>
</template>

<style scoped>
.writing-options__hint,
.writing-options__options summary span {
  color: var(--color-text-supporting);
  font-size: 13px;
  line-height: 1.6;
  font-weight: 400;
}

.writing-options__hint {
  margin: 4px 0 0;
}

.writing-options__options {
  border-block: 1px solid var(--color-border-default);
  padding-block: 14px;
}

.writing-options__options summary {
  display: flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
  font-weight: 600;
}

.writing-options__options summary::before {
  content: '›';
  font-size: 18px;
}

.writing-options__options[open] summary::before {
  transform: rotate(90deg);
}

.writing-options__options summary span {
  margin: 0 0 0 auto;
}

.writing-options__fields {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 250px), 1fr));
  margin-top: 16px;
  column-gap: 12px;
}

.writing-options__direction {
  grid-column: 1 / -1;
}
</style>
