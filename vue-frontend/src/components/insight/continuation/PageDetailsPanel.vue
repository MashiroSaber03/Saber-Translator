<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import UiField from '@/components/ui/UiField.vue'
import UiInput from '@/components/ui/UiInput.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiTextarea from '@/components/ui/UiTextarea.vue'
import type { PageContent, V2ContinuationPanel } from '@/api/continuation'
import type { PageStoryField, PageStoryValue } from './pageStoryTypes'

const props = defineProps<{ page: PageContent; disabled?: boolean; canEditDialogue?: boolean }>()
const emit = defineEmits<{
  'story-change': [page: number, field: PageStoryField, value: PageStoryValue]
  'prompt-change': [page: number, value: string]
  'form-change': [page: number, characterId: string, formId: string]
  'lettering-change': [page: number, line: number, text: string]
  'panels-change': [page: number, panels: V2ContinuationPanel[], order: 'rtl' | 'ltr']
  'outfit-change': [page: number, character: string, outfit: string]
  'edit-dialogue': []
  'open-characters': []
}>()

const fields = computed(() => [
  { key: 'story_text', id: 'story', label: props.page.panels ? '本页剧情' : '本页分镜', rows: 5 },
  ...(!props.page.panels && !props.page.lettering?.length
    ? [{ key: 'dialogue_text', id: 'dialogue', label: '对白', rows: 3 } as const]
    : []),
] as const)

const castText = ref('')
const parseCast = (value: string) => value.split(/[、，,]/).map(name => name.trim()).filter(Boolean)

watch(() => props.page.characters, names => {
  if (parseCast(castText.value).join('、') !== names.join('、')) castText.value = names.join('、')
}, { immediate: true })

function changeCast(value: string | number) {
  castText.value = String(value)
  emit('story-change', props.page.page_number, 'characters', parseCast(castText.value))
}

type CastReference = NonNullable<PageContent['cast_references']>[number]

function selectedFormId(role: CastReference): string {
  const chosen = role.characterId ? props.page.character_form_ids?.[role.characterId] : undefined
  return chosen && role.forms.some(form => form.formId === chosen) ? chosen : ''
}

function displayedForm(role: CastReference) {
  return role.forms.find(form => form.formId === (selectedFormId(role) || role.activeFormId))
}

const outfitFor = (name: string) => props.page.outfit_changes?.[name] ?? ''
const adoptedLettering = computed(() => props.page.image_versions.some(version => version.active && version.editableDialogue))
const readingOrders = [{ label: '从右向左', value: 'rtl' }, { label: '从左向右', value: 'ltr' }]
const letteringDirections = [{ label: '竖排', value: 'vertical' }, { label: '横排', value: 'horizontal' }]

function changePanel(index: number, changes: Partial<V2ContinuationPanel>) {
  const panels = props.page.panels
  if (!panels) return
  emit('panels-change', props.page.page_number, panels.map((panel, i) => i === index ? { ...panel, ...changes } : panel),
    props.page.reading_order ?? 'rtl')
}

function changeLine(index: number, lineIndex: number, changes: Partial<V2ContinuationPanel['dialogue'][number]>) {
  const panel = props.page.panels?.[index]
  if (panel) changePanel(index, { dialogue: panel.dialogue.map((line, i) => i === lineIndex ? { ...line, ...changes } : line) })
}
</script>

<template>
  <section class="continuation-page-fields" aria-label="本页分镜">
    <UiField
      v-for="field in fields"
      :key="field.key"
      class="continuation-page-fields__field"
      variant="settings"
      :label="field.label"
      :control-id="`continuation-page-${page.page_number}-${field.id}`"
    >
      <UiTextarea
        :id="`continuation-page-${page.page_number}-${field.id}`"
        :model-value="page[field.key]"
        :rows="field.rows"
        :disabled="disabled"
        size="sm"
        variant="panel"
        @update:model-value="emit('story-change', page.page_number, field.key, $event)"
      />
    </UiField>
    <UiButton
      v-if="adoptedLettering && canEditDialogue"
      variant="secondary"
      size="sm"
      :disabled="disabled"
      @click="emit('edit-dialogue')"
    >
      编辑已采用对白
    </UiButton>
    <details v-else-if="!page.panels && page.lettering?.length && !adoptedLettering" class="continuation-page-fields__prompt">
      <summary>对白（{{ page.lettering.length }}）</summary>
      <UiTextarea
        v-for="(line, index) in page.lettering"
        :key="index"
        :aria-label="`第 ${index + 1} 条对白`"
        :model-value="line.text"
        :disabled="disabled"
        :rows="2"
        size="sm"
        variant="panel"
        @update:model-value="emit('lettering-change', page.page_number, index, $event)"
      />
    </details>
    <template v-if="page.panels">
      <UiField variant="settings" label="画格阅读顺序" control-id="continuation-panel-reading-order">
        <UiSelect
          id="continuation-panel-reading-order"
          :model-value="page.reading_order ?? 'rtl'"
          :options="readingOrders"
          size="sm"
          :disabled="disabled"
          @update:model-value="emit('panels-change', page.page_number, page.panels, $event === 'ltr' ? 'ltr' : 'rtl')"
        />
      </UiField>
      <details v-for="(panel, index) in page.panels" :key="index" class="continuation-page-fields__prompt">
        <summary>第 {{ index + 1 }} 格<span v-if="panel.dialogue.length"> · {{ panel.dialogue.length }} 句对白</span></summary>
        <UiTextarea
          :aria-label="`第 ${index + 1} 格画面`"
          :model-value="panel.action"
          :disabled="disabled"
          :rows="3"
          size="sm"
          variant="panel"
          @update:model-value="changePanel(index, { action: $event })"
        />
        <div v-for="(line, lineIndex) in panel.dialogue" :key="lineIndex" class="continuation-page-fields__dialogue">
          <div class="continuation-page-fields__line-settings">
            <UiInput
              :aria-label="`第 ${index + 1} 格第 ${lineIndex + 1} 句说话人`"
              :model-value="line.speaker"
              :disabled="disabled"
              size="sm"
              placeholder="旁白或音效"
              @update:model-value="changeLine(index, lineIndex, { speaker: String($event) })"
            />
            <UiSelect
              :aria-label="`第 ${index + 1} 格第 ${lineIndex + 1} 句方向`"
              :model-value="line.direction"
              :options="letteringDirections"
              :disabled="disabled"
              size="sm"
              @update:model-value="changeLine(index, lineIndex, { direction: $event === 'horizontal' ? 'horizontal' : 'vertical' })"
            />
          </div>
          <UiTextarea
            :aria-label="`第 ${index + 1} 格第 ${lineIndex + 1} 句对白`"
            :model-value="line.text"
            :disabled="disabled"
            :rows="2"
            size="sm"
            variant="panel"
            @update:model-value="changeLine(index, lineIndex, { text: $event })"
          />
        </div>
      </details>
    </template>
    <UiField class="continuation-page-fields__field" variant="settings" label="场景" control-id="continuation-page-scene">
      <UiInput
        id="continuation-page-scene"
        :model-value="page.scene ?? ''"
        size="sm"
        :disabled="disabled"
        placeholder="同一场景沿用同名"
        @update:model-value="emit('story-change', page.page_number, 'scene', String($event))"
      />
    </UiField>
    <UiField
      class="continuation-page-fields__field"
      variant="settings"
      label="出场角色"
      control-id="continuation-page-characters"
    >
      <UiInput
        id="continuation-page-characters"
        :model-value="castText"
        :disabled="disabled"
        size="sm"
        placeholder="用顿号分隔角色名称"
        @update:model-value="changeCast"
      />
    </UiField>
    <div v-if="page.cast_references?.length" class="continuation-page-fields__cast" aria-label="本页角色造型">
      <div v-for="role in page.cast_references" :key="role.characterId ?? role.name" class="continuation-page-fields__role">
        <img
          v-if="displayedForm(role)"
          :src="displayedForm(role)?.assetUrl"
          :alt="`${role.name} ${displayedForm(role)?.name}`"
        >
        <div>
          <strong>{{ role.name }}</strong>
          <UiSelect
            v-if="role.characterId && role.forms.length > 1"
            :aria-label="`${role.name}的本页造型`"
            :model-value="selectedFormId(role)"
            :options="[
              { label: `自动 · ${role.forms.find(form => form.formId === role.activeFormId)?.name ?? '按场景选择'}`, value: '' },
              ...role.forms.map(form => ({ label: form.name, value: form.formId })),
            ]"
            :disabled="disabled"
            size="xs"
            @update:model-value="emit('form-change', page.page_number, role.characterId, String($event ?? ''))"
          />
          <small v-else>{{ displayedForm(role)?.name ?? '缺少造型参考' }}</small>
        </div>
      </div>
      <UiButton variant="link" size="sm" :disabled="disabled" @click="emit('open-characters')">管理角色造型</UiButton>
    </div>
    <details v-if="page.characters.length" class="continuation-page-fields__prompt">
      <summary>本页换装</summary>
      <UiField v-for="character in [...new Set(page.characters)]" :key="character" variant="settings" :label="character">
        <UiInput
          :aria-label="`${character}的换装说明`"
          :model-value="outfitFor(character)"
          :disabled="disabled"
          size="sm"
          placeholder="留空沿用当前造型"
          @update:model-value="emit('outfit-change', page.page_number, character, String($event))"
        />
      </UiField>
    </details>
    <details class="continuation-page-fields__prompt">
      <summary>上页承接</summary>
      <UiTextarea
        :id="`continuation-page-${page.page_number}-continuity`"
        aria-label="上页承接"
        :model-value="page.continuity_text"
        :disabled="disabled"
        :rows="3"
        size="sm"
        variant="panel"
        @update:model-value="emit('story-change', page.page_number, 'continuity_text', $event)"
      />
    </details>
    <details v-if="!page.panels" class="continuation-page-fields__prompt">
      <summary>绘制说明</summary>
      <UiField
        class="continuation-page-fields__field"
        variant="settings"
        label="本页绘制说明"
        control-id="continuation-page-prompt"
        label-visually-hidden
      >
        <UiTextarea
          id="continuation-page-prompt"
          :model-value="page.drawing_notes ?? (page.story_text.trim() ? '' : page.final_prompt)"
          :disabled="disabled"
          rows="6"
          size="sm"
          variant="panel"
          @update:model-value="emit('prompt-change', page.page_number, $event)"
        />
        <details v-if="page.drawing_notes === undefined && page.story_text.trim() && page.final_prompt">
          <summary>查看原提示词</summary>
          <UiTextarea :model-value="page.final_prompt" aria-label="原提示词" readonly :rows="5" size="sm" />
          <UiButton variant="link" size="sm" :disabled="disabled" @click="emit('prompt-change', page.page_number, page.final_prompt)">
            带入绘制说明
          </UiButton>
        </details>
      </UiField>
    </details>
    <details v-else-if="page.drawing_notes || page.final_prompt" class="continuation-page-fields__prompt">
      <summary>旧绘制说明</summary>
      <UiTextarea :model-value="page.drawing_notes || page.final_prompt" aria-label="旧绘制说明" readonly :rows="5" size="sm" />
    </details>
  </section>
</template>

<style scoped>
.continuation-page-fields__dialogue {
  display: grid;
  gap: 5px;
  margin-top: 9px;
}

.continuation-page-fields__line-settings {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 5.2rem;
  gap: 6px;
}

.continuation-page-fields {
  --ui-field-label-font-size: .82rem;
  --ui-textarea-panel-padding: 9px 10px;

  display: grid;
  gap: 13px;
}

.continuation-page-fields__field {
  margin-bottom: 0;
}

.continuation-page-fields__cast {
  display: grid;
  gap: 8px;
}

.continuation-page-fields__role {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  align-items: center;
  gap: 9px;
}

.continuation-page-fields__role img {
  width: 38px;
  height: 44px;
  border-radius: 5px;
  background: var(--color-surface-quiet);
  object-fit: contain;
}

.continuation-page-fields__role > div {
  grid-column: 2;
  display: grid;
  gap: 3px;
  font-size: .82rem;
}

.continuation-page-fields__role small {
  color: var(--color-text-muted);
}

.continuation-page-fields__prompt {
  padding: 8px 10px;
  border: 1px solid var(--color-border-muted);
  border-radius: 7px;
  background: var(--color-surface-quiet);
  color: var(--color-text-default);
}

.continuation-page-fields__prompt summary {
  cursor: pointer;
  font-size: .82rem;
  font-weight: 600;
}

.continuation-page-fields__prompt[open] summary {
  margin-bottom: 8px;
}
</style>
