<script setup lang="ts">
import { computed, nextTick, ref, useId, watch } from 'vue'
import UiButton from '../ui/UiButton.vue'
import UiInput from '../ui/UiInput.vue'
import type { UiSelectOption } from '../ui/selectTypes'
import {
  matchesOnlineModel, onlineModelLabel, onlineModelName, onlineSupplierLabel, requiredOnlineModelTags,
  ONLINE_MODEL_LABELS,
  type OnlineModelChoice, type OnlineModelRole,
} from '../../config/onlineModels'
import OnlineModelTags from './OnlineModelTags.vue'

const props = withDefaults(defineProps<{
  role: OnlineModelRole
  label: string
  models: OnlineModelChoice[]
  modelId?: string
  localProvider?: string
  localOptions?: UiSelectOption[]
  inputId?: string
  disabled?: boolean
  loading?: boolean
  error?: string
  addLabel?: string
}>(), { addLabel: '添加在线模型' })

const emit = defineEmits<{
  open: []
  add: []
  select: [model: OnlineModelChoice]
  local: [provider: string]
}>()

const panelId = useId()
const panel = ref<HTMLElement>()
const button = ref<InstanceType<typeof UiButton>>()
const search = ref<InstanceType<typeof UiInput>>()
const open = ref(false)
const query = ref('')
const filter = computed(() => query.value.trim().toLocaleLowerCase())
const requirements = computed(() => requiredOnlineModelTags(props.role).map(tag => ONLINE_MODEL_LABELS[tag]).join('、'))
const eligible = computed(() => props.models.filter(model => matchesOnlineModel(model, props.role)))
const visibleModels = computed(() => eligible.value
  .filter(model => onlineModelLabel(model).toLocaleLowerCase().includes(filter.value))
  .sort((a, b) => Number(b.id === props.modelId) - Number(a.id === props.modelId)))
const visibleLocal = computed(() => (props.localOptions ?? []).filter(
  model => model.label.toLocaleLowerCase().includes(filter.value),
))
const selection = computed(() => {
  const model = eligible.value.find(entry => entry.id === props.modelId)
  if (model) {
    const name = onlineModelName(model)
    const supplier = onlineSupplierLabel(model.connection.provider)
    return { name: name || supplier, supplier: name ? supplier : '', label: onlineModelLabel(model) }
  }
  const local = props.localOptions?.find(entry => entry.value === props.localProvider)?.label
  return local ? { name: local, supplier: '', label: local } : undefined
})

function alignPanel() {
  const bounds = (button.value?.$el as HTMLElement | undefined)?.getBoundingClientRect()
  const element = panel.value
  if (!element || !bounds) return
  const padding = 8
  const gap = 6
  const width = Math.min(Math.max(bounds.width, 328), 466, window.innerWidth - 2 * padding)
  const above = bounds.top - gap - padding
  const below = window.innerHeight - bounds.bottom - gap - padding
  const placeAbove = below < 300 && above > below
  Object.assign(element.style, {
    width: width + 'px',
    left: Math.max(padding, Math.min(bounds.left, window.innerWidth - width - padding)) + 'px',
    top: placeAbove ? 'auto' : bounds.bottom + gap + 'px',
    bottom: placeAbove ? window.innerHeight - bounds.top + gap + 'px' : 'auto',
    maxHeight: Math.min(402, placeAbove ? above : below) + 'px',
  })
}

function onToggle(event: ToggleEvent) {
  open.value = event.newState === 'open'
  query.value = ''
  if (!open.value) return
  alignPanel()
  emit('open')
  void nextTick(() => search.value?.focus())
}

watch(open, (active, _previous, cleanup) => {
  const trigger = button.value?.$el as HTMLElement | undefined
  if (!active || !trigger) return
  const visibility = new IntersectionObserver(([entry]) => {
    if (!entry?.isIntersecting) panel.value?.hidePopover()
  })
  visibility.observe(trigger)
  window.addEventListener('resize', alignPanel)
  window.addEventListener('scroll', alignPanel, true)
  cleanup(() => {
    visibility.disconnect()
    window.removeEventListener('resize', alignPanel)
    window.removeEventListener('scroll', alignPanel, true)
  })
})

watch(() => props.disabled, disabled => {
  if (disabled && open.value) panel.value?.hidePopover()
})

function close() {
  panel.value?.hidePopover()
  button.value?.$el.focus({ preventScroll: true })
}

function escapeFromTrigger(event: KeyboardEvent) {
  if (!open.value) return
  event.stopPropagation()
  close()
}

function focusLeft(event: FocusEvent) {
  const target = event.relatedTarget as Node | null
  if (target && !panel.value?.contains(target) && target !== button.value?.$el) {
    panel.value?.hidePopover()
  }
}

function select(model: OnlineModelChoice) {
  close()
  emit('select', model)
}

function selectLocal(model: UiSelectOption) {
  close()
  emit('local', String(model.value))
}

function add() {
  close()
  emit('add')
}
</script>

<template>
  <div class="online-model-picker">
    <UiButton
      :id="inputId" ref="button" variant="card-action" class="online-model-picker__trigger"
      :title="selection?.label" :disabled="disabled" :popovertarget="panelId"
      :aria-label="selection ? label + '，' + selection.label : label"
      aria-haspopup="dialog" :aria-expanded="open" :aria-controls="panelId"
      @click="alignPanel" @keydown.esc="escapeFromTrigger"
    >
      <span class="online-model-picker__value">
        <span class="online-model-picker__value-name" :class="{ 'online-model-picker__placeholder': !selection }">
          {{ selection?.name || '选择模型' }}
        </span>
        <span v-if="selection?.supplier" class="online-model-picker__value-supplier">{{ selection.supplier }}</span>
      </span>
      <span class="online-model-picker__chevron" aria-hidden="true" />
    </UiButton>
    <div
      :id="panelId" ref="panel" popover role="dialog" aria-label="选择模型"
      class="online-model-picker__panel" @toggle="onToggle"
      @focusout="focusLeft" @keydown.esc.stop.prevent="close"
    >
      <template v-if="open">
        <div class="online-model-picker__header">
          <UiInput
            :model-value="query" ref="search" class="online-model-picker__search"
            type="search" aria-label="搜索模型" placeholder="搜索模型或供应商"
            @update:model-value="query = String($event)"
          />
          <div class="online-model-picker__requirements">
            <span>所需能力</span>
            <strong>{{ requirements }}</strong>
          </div>
        </div>

        <div class="online-model-picker__list">
          <UiButton
            v-for="model in visibleModels" :key="model.id" variant="card-action"
            class="online-model-picker__row" :aria-pressed="model.id === modelId"
            :title="onlineModelLabel(model)" @click="select(model)"
          >
            <span class="online-model-picker__identity">
              <strong>{{ onlineModelName(model) || onlineSupplierLabel(model.connection.provider) }}</strong>
              <span class="online-model-picker__metadata">
                <span v-if="onlineModelName(model)" class="online-model-picker__supplier">{{ onlineSupplierLabel(model.connection.provider) }}</span>
                <OnlineModelTags :tags="model.tags" />
              </span>
            </span>
            <span v-if="model.id === modelId" class="online-model-picker__check" aria-hidden="true">✓</span>
          </UiButton>

          <p v-if="!visibleModels.length" class="online-model-picker__note" role="status">
            {{ loading ? '正在读取在线模型…' : error || (query ? '没有匹配的在线模型' : '还没有符合要求的在线模型') }}
          </p>

          <div v-if="visibleLocal.length" class="online-model-picker__local">
            <UiButton
              v-for="model in visibleLocal" :key="model.value" variant="card-action"
              class="online-model-picker__row" :aria-pressed="model.value === localProvider"
              :disabled="model.disabled" @click="selectLocal(model)"
            >
              <span class="online-model-picker__identity">{{ model.label }}</span>
              <span v-if="model.value === localProvider" class="online-model-picker__check" aria-hidden="true">✓</span>
            </UiButton>
          </div>
        </div>

        <div class="online-model-picker__footer">
          <UiButton variant="card-action" class="online-model-picker__add" @click="add">
            <span class="online-model-picker__plus" aria-hidden="true">+</span> {{ addLabel }}
          </UiButton>
        </div>
      </template>
    </div>
  </div>
</template>

<style scoped>
.online-model-picker {
  --picker-surface: var(--color-surface-card, var(--s-surface));
  --picker-inset: var(--color-surface-quiet, var(--s-inset));
  --picker-hover: var(--color-surface-neutral-muted, var(--s-inset));
  --picker-border: var(--color-border-muted, var(--s-line));
  --picker-text: var(--color-text-strong, var(--s-text));
  --picker-muted: var(--color-text-secondary, var(--s-muted));
  --picker-accent: var(--color-text-brand, var(--s-accent-strong));
  --picker-selected: var(--color-focus-brand-soft, var(--s-accent-soft));

  min-width: 0;
}

.online-model-picker__trigger {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  width: 100%;
  min-height: 38px;
  padding: 7px 12px;
  border: 1px solid var(--picker-border);
  border-radius: 8px;
  background: var(--picker-surface);
  color: var(--picker-text);
  text-align: left;
  font-family: inherit;
  font-size: 14px;
  line-height: 1.35;
}

.online-model-picker__value {
  display: flex;
  flex: 1;
  align-items: baseline;
  gap: 6px;
  min-width: 0;
}

.online-model-picker__value-name,
.online-model-picker__value-supplier {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.online-model-picker__value-supplier {
  flex: 0 0 auto;
  max-width: 30%;
  padding-inline-start: 6px;
  border-inline-start: 1px solid var(--picker-border);
  color: var(--picker-muted);
  font-size: 12px;
}

.online-model-picker__placeholder,
.online-model-picker__supplier,
.online-model-picker__requirements,
.online-model-picker__note {
  color: var(--picker-muted);
}

.online-model-picker__chevron {
  flex: none;
  width: 7px;
  height: 7px;
  border-right: 1px solid currentcolor;
  border-bottom: 1px solid currentcolor;
  transform: rotate(45deg) translateY(-2px);
  color: var(--picker-muted);
  margin-inline-end: 2px;
}

.online-model-picker__trigger[aria-expanded='true'] {
  background: var(--picker-inset);
}

.online-model-picker__trigger[aria-expanded='true'] .online-model-picker__chevron {
  transform: rotate(225deg) translateY(-2px);
}

.online-model-picker__trigger:focus-visible {
  border-color: var(--picker-accent);
  outline: 2px solid var(--picker-selected);
}

.online-model-picker__panel {
  box-sizing: border-box;
  inset: auto;
  padding: 0;
  margin: 0;
  overflow: hidden;
  border: 1px solid var(--picker-border);
  border-radius: 12px;
  background: var(--picker-surface);
  color: var(--picker-text);
  box-shadow: var(--s-shadow, 0 10px 28px var(--shadow-medium));
}

.online-model-picker__panel:popover-open {
  display: flex;
  flex-direction: column;
}

.online-model-picker__header {
  display: grid;
  gap: 6px;
  padding: 9px 10px 7px;
  border-bottom: 1px solid var(--picker-border);
}

.online-model-picker__search {
  --ui-input-border: 1px solid var(--picker-border);
  --ui-input-background: var(--picker-inset);
  --ui-input-color: var(--picker-text);
  --ui-input-focus-border: var(--picker-accent);
  --ui-input-focus-shadow: transparent;
  --ui-input-min-height: 34px;
  --ui-input-padding: 6px 10px;
  --ui-input-font-size: 13px;
  --ui-input-radius: 7px;
}

.online-model-picker__requirements {
  display: flex;
  align-items: center;
  gap: 7px;
  padding-inline: 2px;
  font-size: 12px;
}

.online-model-picker__requirements strong {
  color: var(--picker-text);
  font-weight: 500;
}

.online-model-picker__list {
  min-height: 0;
  padding: 4px 6px;
  overflow: auto;
  scrollbar-width: thin;
  scrollbar-color: var(--picker-border) transparent;
}

.online-model-picker__row {
  display: flex;
  width: 100%;
  align-items: center;
  gap: 8px;
  padding: 7px 8px;
  border: 0;
  border-radius: 7px;
  background: transparent;
  color: var(--picker-text);
  text-align: left;
  font-family: inherit;
  font-size: 13px;
  line-height: 1.4;
  white-space: normal;
}

.online-model-picker__row:hover,
.online-model-picker__row:focus-visible {
  background: var(--picker-hover);
}

.online-model-picker__row:focus-visible {
  outline: 1px solid var(--picker-accent);
  outline-offset: -1px;
}

.online-model-picker__row[aria-pressed='true'] {
  background: var(--picker-selected);
}

.online-model-picker__identity {
  display: grid;
  flex: 1;
  min-width: 0;
  gap: 3px;
  overflow-wrap: anywhere;
}

.online-model-picker__identity strong {
  font-size: 14px;
  font-weight: 600;
}

.online-model-picker__metadata {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 7px;
}

.online-model-picker__supplier {
  font-size: 12px;
}

.online-model-picker__check {
  color: var(--picker-accent);
}

.online-model-picker__note {
  margin: 8px;
  font-size: 13px;
}

.online-model-picker__local {
  display: grid;
  padding-top: 6px;
  margin-top: 2px;
  border-top: 1px solid var(--picker-border);
}

.online-model-picker__footer {
  padding: 6px;
  border-top: 1px solid var(--picker-border);
}

.online-model-picker__add {
  display: flex;
  align-items: center;
  gap: 5px;
  width: 100%;
  padding: 6px 8px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: var(--picker-accent);
  text-align: left;
  font-family: inherit;
  font-size: 13px;
  line-height: 1.35;
  font-weight: 600;
}

.online-model-picker__plus {
  font-size: 16px;
}

.online-model-picker__add:hover,
.online-model-picker__add:focus-visible {
  background: var(--picker-selected);
}
</style>
