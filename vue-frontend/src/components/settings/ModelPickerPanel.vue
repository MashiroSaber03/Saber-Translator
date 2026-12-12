<script setup lang="ts">
import { computed, nextTick, ref, useId, watch } from 'vue'
import UiButton from '../ui/UiButton.vue'
import UiInput from '../ui/UiInput.vue'
import type { UiSelectOption, UiSelectValue } from '../ui/selectTypes'
import {
  acceptedOnlineOperations, matchesOnlineModel, onlineModelLabel, onlineModelName, onlineModelSupplierLabel,
  ONLINE_MODEL_LABELS,
  type OnlineModelChoice,
} from '../../config/onlineModels'
import type { ModelPickerOption, ModelPickerProps } from './modelPickerTypes'
import OnlineModelTags from './OnlineModelTags.vue'

const props = withDefaults(defineProps<ModelPickerProps & {
  showLocalGroup?: boolean
  localError?: string
  retryLocal?: () => void
}>(), { models: () => [], placeholder: '选择模型', size: 'md', addLabel: '添加在线模型' })

const emit = defineEmits<{
  open: []
  close: []
  add: []
  retry: []
  select: [model: OnlineModelChoice]
  local: [value: UiSelectValue]
}>()

const panelId = useId()
const panel = ref<HTMLElement>()
const button = ref<InstanceType<typeof UiButton>>()
const search = ref<InstanceType<typeof UiInput>>()
const open = ref(false)
const query = ref('')
const filter = computed(() => query.value.trim().toLocaleLowerCase())
const requirements = computed(() => props.role && acceptedOnlineOperations(props.role).map(operation => ONLINE_MODEL_LABELS[operation]).join(' / '))
const eligible = computed(() => {
  const role = props.role
  return role ? props.models.filter(model => matchesOnlineModel(model, role)) : []
})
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
    const supplier = onlineModelSupplierLabel(model)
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
  const width = Math.min(Math.max(bounds.width, props.role ? 328 : 220), 466, window.innerWidth - 2 * padding)
  const above = bounds.top - gap - padding
  const below = window.innerHeight - bounds.bottom - gap - padding
  const placeAbove = below < 300 && above > below
  Object.assign(element.style, {
    width: width + 'px',
    left: Math.max(padding, Math.min(bounds.left, window.innerWidth - width - padding)) + 'px',
    top: placeAbove ? 'auto' : bounds.bottom + gap + 'px',
    bottom: placeAbove ? window.innerHeight - bounds.top + gap + 'px' : 'auto',
    maxHeight: Math.min(props.role && props.showLocalGroup ? 480 : 402, placeAbove ? above : below) + 'px',
  })
}

function onToggle(event: ToggleEvent) {
  open.value = event.newState === 'open'
  query.value = ''
  if (!open.value) {
    emit('close')
    return
  }
  alignPanel()
  emit('open')
  void nextTick(() => {
    if (props.role) {
      search.value?.focus()
    } else {
      const selected = panel.value?.querySelector<HTMLButtonElement>('button[aria-pressed="true"]:not(:disabled)')
      const first = panel.value?.querySelector<HTMLButtonElement>('button:not(:disabled)')
      const focusTarget = selected ?? first ?? panel.value
      focusTarget?.focus({ preventScroll: true })
    }
  })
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
  if (!open.value) return
  const target = event.relatedTarget as Node | null
  if (target && !panel.value?.contains(target) && target !== button.value?.$el) {
    panel.value?.hidePopover()
  }
}

function moveLocalFocus(event: KeyboardEvent) {
  if (props.role || !panel.value || (event.key !== 'ArrowDown' && event.key !== 'ArrowUp')) return
  event.preventDefault()
  event.stopPropagation()
  if (!open.value) {
    panel.value.showPopover()
    return
  }
  const choices = [...panel.value.querySelectorAll<HTMLButtonElement>('button:not(:disabled)')]
  if (!choices.length) return
  const index = choices.findIndex(choice => choice === document.activeElement)
  const next = event.key === 'ArrowDown' ? index + 1 : (index < 0 ? choices.length - 1 : index - 1)
  choices[(next + choices.length) % choices.length]?.focus()
}

function select(model: OnlineModelChoice) {
  close()
  emit('select', model)
}

function selectLocal(model: UiSelectOption) {
  close()
  emit('local', model.value)
}

function runAction(action: NonNullable<ModelPickerOption['action']>) {
  action.run()
  panel.value?.focus({ preventScroll: true })
}

function add() {
  close()
  emit('add')
}
</script>

<template>
  <div class="model-picker" :class="{ 'model-picker--local': !role }">
    <UiButton
      :id="inputId" ref="button" variant="card-action" :size="size" class="model-picker__trigger"
      :class="{ 'model-picker__trigger--sm': size === 'sm' }"
      :title="selection?.label" :disabled="disabled" :popovertarget="panelId"
      :role="role ? undefined : 'combobox'"
      :aria-label="role && selection ? label + '，' + selection.label : label"
      aria-haspopup="dialog" :aria-expanded="open" :aria-controls="panelId"
      @click="alignPanel" @keydown.esc="escapeFromTrigger" @keydown="moveLocalFocus"
    >
      <span class="model-picker__value">
        <span class="model-picker__value-name" :class="{ 'model-picker__placeholder': !selection }">
          {{ selection?.name || placeholder }}
        </span>
        <span v-if="selection?.supplier" class="model-picker__value-supplier">{{ selection.supplier }}</span>
      </span>
      <span class="model-picker__chevron" aria-hidden="true" />
    </UiButton>
    <div
      :id="panelId" ref="panel" popover :role="open ? 'dialog' : undefined" aria-label="选择模型" tabindex="-1"
      class="model-picker__panel" @toggle="onToggle"
      @focusout="focusLeft" @keydown.esc.stop.prevent="close" @keydown="moveLocalFocus"
    >
      <template v-if="open">
        <div v-if="role" class="model-picker__header">
          <UiInput
            :model-value="query" ref="search" class="model-picker__search"
            type="search" aria-label="搜索模型" placeholder="搜索模型或供应商"
            @update:model-value="query = String($event)"
          />
          <div class="model-picker__requirements">
            <span>所需能力</span>
            <strong>{{ requirements }}</strong>
          </div>
        </div>

        <div class="model-picker__list">
          <p v-if="role && loading" class="model-picker__note" role="status">正在读取在线模型…</p>
          <p v-else-if="role && error" class="model-picker__note" role="alert">
            {{ error }}
            <UiButton class="model-picker__retry" variant="link" @click="emit('retry')">重试</UiButton>
          </p>
          <p v-else-if="role && !visibleModels.length && !visibleLocal.length" class="model-picker__note" role="status">
            {{ filter ? '没有匹配的模型' : '还没有符合要求的在线模型' }}
          </p>
          <UiButton
            v-for="model in visibleModels" :key="model.id" variant="card-action"
            class="model-picker__row" :aria-pressed="model.id === modelId"
            :title="onlineModelLabel(model)" @click="select(model)"
          >
            <span class="model-picker__identity">
              <strong>{{ onlineModelName(model) || onlineModelSupplierLabel(model) }}</strong>
              <span class="model-picker__metadata">
                <span v-if="onlineModelName(model)" class="model-picker__supplier">{{ onlineModelSupplierLabel(model) }}</span>
                <OnlineModelTags :operation="model.operation" />
              </span>
            </span>
            <span v-if="model.id === modelId" class="model-picker__check" aria-hidden="true">✓</span>
          </UiButton>

          <div v-if="visibleLocal.length" class="model-picker__local">
            <p v-if="role && showLocalGroup" class="model-picker__note">本地模型</p>
            <p v-if="localError" class="model-picker__note" role="alert">
              {{ localError }}
              <UiButton v-if="retryLocal" class="model-picker__retry" variant="link" @click="retryLocal()">重试</UiButton>
            </p>
            <div v-for="model in visibleLocal" :key="model.value" class="model-picker__local-row">
              <UiButton
                variant="card-action" class="model-picker__row" :aria-pressed="model.value === localProvider"
                :disabled="model.disabled" @click="selectLocal(model)"
              >
                <span class="model-picker__identity">
                  {{ model.label }}
                  <span v-if="model.action && model.state" class="model-picker__state">{{ model.state }}</span>
                </span>
                <span v-if="!model.disabled && model.value === localProvider" class="model-picker__check" aria-hidden="true">✓</span>
              </UiButton>
              <UiButton
                v-if="model.action" size="xs" class="model-picker__download" :disabled="model.action.disabled"
                :aria-label="`${model.action.label} ${model.label}`" :title="model.action.title"
                @click="runAction(model.action)"
              >
                {{ model.action.label }}
              </UiButton>
              <span v-else-if="model.state" class="model-picker__state model-picker__row-status" role="status">
                {{ model.state }}
              </span>
              <p v-if="model.problem" class="model-picker__problem" role="status">{{ model.problem }}</p>
            </div>
          </div>
        </div>

        <div v-if="role" class="model-picker__footer">
          <UiButton variant="card-action" class="model-picker__add" :disabled="loading || !!error" @click="add">
            <span class="model-picker__plus" aria-hidden="true">+</span> {{ addLabel }}
          </UiButton>
        </div>
      </template>
    </div>
  </div>
</template>

<style scoped>
.model-picker {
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

.model-picker--local {
  --picker-surface: var(--ui-selector-dropdown-background, var(--color-surface-card));
  --picker-border: var(--ui-selector-dropdown-border, var(--color-border-muted));
  --picker-text: var(--ui-selector-control-text, var(--color-text-strong));
  --picker-muted: color-mix(in srgb, var(--picker-text) 68%, var(--picker-surface));
  --picker-hover: var(--ui-selector-option-hover-background, var(--color-surface-neutral-muted));
  --picker-selected: var(--ui-selector-option-selected-background, var(--color-focus-brand-soft));
}

.model-picker__trigger {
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

.model-picker--local .model-picker__trigger {
  min-height: var(--ui-selector-control-min-height);
  padding: var(--ui-selector-control-padding);
  border: var(--ui-select-border, 1px solid var(--ui-selector-control-border));
  background: var(--ui-select-background, var(--ui-selector-control-background));
  color: var(--ui-select-color, var(--picker-text));
  font-size: var(--ui-selector-control-font-size);
}

.model-picker--local .model-picker__trigger--sm {
  min-height: 32px;
  padding: 6px 10px;
  font-size: 0.85rem;
}

.model-picker__value {
  display: flex;
  flex: 1;
  align-items: baseline;
  gap: 6px;
  min-width: 0;
}

.model-picker__value-name,
.model-picker__value-supplier {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.model-picker__value-supplier {
  flex: 0 0 auto;
  max-width: 30%;
  padding-inline-start: 6px;
  border-inline-start: 1px solid var(--picker-border);
  color: var(--picker-muted);
  font-size: 12px;
}

.model-picker__placeholder,
.model-picker__supplier,
.model-picker__requirements,
.model-picker__note {
  color: var(--picker-muted);
}

.model-picker__chevron {
  flex: none;
  width: 7px;
  height: 7px;
  border-right: 1px solid currentcolor;
  border-bottom: 1px solid currentcolor;
  transform: rotate(45deg) translateY(-2px);
  color: var(--picker-muted);
  margin-inline-end: 2px;
}

.model-picker:not(.model-picker--local) .model-picker__trigger[aria-expanded='true'] {
  background: var(--picker-inset);
}

.model-picker--local .model-picker__trigger[aria-expanded='true'] {
  border-color: var(--picker-accent);
}

.model-picker__trigger[aria-expanded='true'] .model-picker__chevron {
  transform: rotate(225deg) translateY(-2px);
}

.model-picker__trigger:focus-visible {
  border-color: var(--picker-accent);
  outline: 2px solid var(--picker-selected);
}

.model-picker__panel {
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

.model-picker__panel:popover-open {
  display: flex;
  flex-direction: column;
}

.model-picker__header {
  display: grid;
  gap: 6px;
  padding: 9px 10px 7px;
  border-bottom: 1px solid var(--picker-border);
}

.model-picker__search {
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

.model-picker__requirements {
  display: flex;
  align-items: center;
  gap: 7px;
  padding-inline: 2px;
  font-size: 12px;
}

.model-picker__requirements strong {
  color: var(--picker-text);
  font-weight: 500;
}

.model-picker__list {
  min-height: 0;
  padding: 4px 6px;
  overflow: auto;
  scrollbar-width: thin;
  scrollbar-color: var(--picker-border) transparent;
}

.model-picker__row {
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

.model-picker__row:hover:not(:disabled),
.model-picker__row:focus-visible {
  background: var(--picker-hover);
}

.model-picker__row:focus-visible {
  outline: 1px solid var(--picker-accent);
  outline-offset: -1px;
}

.model-picker__row[aria-pressed='true']:not(:disabled) {
  background: var(--picker-selected);
}

.model-picker__identity {
  display: grid;
  flex: 1;
  min-width: 0;
  gap: 3px;
  overflow-wrap: anywhere;
}

.model-picker__identity strong {
  font-size: 14px;
  font-weight: 600;
}

.model-picker__metadata {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 7px;
}

.model-picker__supplier {
  font-size: 12px;
}

.model-picker__check {
  color: var(--picker-accent);
}

.model-picker__note {
  margin: 8px;
  font-size: 13px;
  overflow-wrap: anywhere;
}

.model-picker__note[role="alert"] {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  color: var(--color-status-error, var(--s-danger));
}

.model-picker__retry {
  --ui-button-link-color: var(--picker-accent);
  --ui-button-link-hover-color: var(--picker-accent);
  --ui-button-link-font-size: 13px;

  flex: none;
  padding: 6px 8px;
}

.model-picker__local {
  display: grid;
  padding-top: 6px;
  margin-top: 2px;
  border-top: 1px solid var(--picker-border);
}

.model-picker--local .model-picker__local {
  margin: 0;
  padding: 0;
  border-top: 0;
}

.model-picker__local-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  column-gap: 6px;
}

.model-picker__row:disabled {
  color: var(--picker-muted);
  cursor: default;
}

.model-picker__download {
  --ui-button-secondary-background: var(--picker-surface);
  --ui-button-secondary-color: var(--picker-text);
  --ui-button-secondary-border: 1px solid var(--picker-border);
  --ui-button-secondary-hover-background: var(--picker-hover);
  --ui-button-disabled-background: var(--picker-surface);
  --ui-button-disabled-color: var(--picker-muted);

  margin-inline-end: 4px;
}

.model-picker__state,
.model-picker__problem {
  font-size: 12px;
  font-weight: 400;
}

.model-picker__row-status {
  padding-inline-end: 6px;
  color: var(--picker-muted);
}

.model-picker__problem {
  grid-column: 1 / -1;
  margin: 0 8px 6px;
  color: var(--color-status-error);
  overflow-wrap: anywhere;
}

.model-picker__footer {
  padding: 6px;
  border-top: 1px solid var(--picker-border);
}

.model-picker__add {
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

.model-picker__plus {
  font-size: 16px;
}

.model-picker__add:hover,
.model-picker__add:focus-visible {
  background: var(--picker-selected);
}
</style>
