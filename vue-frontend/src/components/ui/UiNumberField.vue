<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'

import UiButton from '@/components/ui/UiButton.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiInput from '@/components/ui/UiInput.vue'

const props = withDefaults(defineProps<{
  ariaLabel?: string
  controls?: boolean
  controlsPlacement?: 'split' | 'after'
  decrementLabel?: string
  decrementText?: string
  disabled?: boolean
  emptyValue?: number
  incrementLabel?: string
  incrementText?: string
  inputId?: string
  max?: number
  min?: number
  modelValue: number | null
  nullable?: boolean
  placeholder?: string
  size?: 'lg' | 'md' | 'sm' | 'xs'
  step?: number
  spinStep?: number
  title?: string
  variant?: 'default' | 'editor' | 'studio'
}>(), {
  ariaLabel: undefined,
  controls: false,
  controlsPlacement: 'split',
  decrementLabel: '减少数值',
  decrementText: '',
  disabled: false,
  emptyValue: undefined,
  incrementLabel: '增加数值',
  incrementText: '',
  inputId: undefined,
  max: undefined,
  min: undefined,
  nullable: false,
  placeholder: undefined,
  size: 'sm',
  step: 1,
  title: '',
  variant: 'default',
})

const emit = defineEmits<{
  'update:modelValue': [value: number | null]
  change: [value: number | null]
  commit: [value: number]
}>()

const stepValue = computed(() => props.modelValue ?? props.emptyValue)
const canDecrement = computed(() => !props.disabled && (
  stepValue.value !== undefined && (props.min === undefined || stepValue.value > props.min)
))
const canIncrement = computed(() => !props.disabled && (
  stepValue.value === undefined || props.max === undefined || stepValue.value < props.max
))
const inputValue = ref(String(props.modelValue ?? ''))
const focused = ref(false)
watch(() => props.modelValue, value => {
  if (!focused.value) inputValue.value = String(value ?? '')
})

function clampValue(value: number): number {
  if (!Number.isFinite(value)) return props.min ?? 0
  const lowerBounded = props.min === undefined ? value : Math.max(props.min, value)
  return props.max === undefined ? lowerBounded : Math.min(props.max, lowerBounded)
}

function commitValue(value: number): void {
  const nextValue = clampValue(value)
  inputValue.value = String(nextValue)
  if (nextValue !== props.modelValue) {
    emit('update:modelValue', nextValue)
    emit('change', nextValue)
    emit('commit', nextValue)
  }
}

function handleInput(event: Event): void {
  const value = (event.target as HTMLInputElement).value
  inputValue.value = value
  if (props.nullable && value === '') {
    emit('update:modelValue', null)
    emit('change', null)
    return
  }
  const number = Number(value)
  // Keep partial values such as the first "1" of "150" in the input. Only valid
  // values reach live previews; bounds are applied when the user finishes typing.
  if (value !== '' && Number.isFinite(number)
    && (props.min === undefined || number >= props.min)
    && (props.max === undefined || number <= props.max)) {
    emit('update:modelValue', number)
    emit('change', number)
  }
}

function finishInput(): void {
  if (inputValue.value === '') {
    inputValue.value = String(props.modelValue ?? (props.nullable ? '' : props.emptyValue ?? props.min ?? 0))
  } else commitValue(Number(inputValue.value))
  // Consumers such as RGB fields may round an accepted value. Show their final
  // value after committing, including when that rounding leaves the model unchanged.
  void nextTick(() => { inputValue.value = String(props.modelValue ?? '') })
}

function handleBlur(): void {
  focused.value = false
  finishInput()
}

function stepBy(direction: -1 | 1): void {
  if ((direction < 0 && !canDecrement.value) || (direction > 0 && !canIncrement.value)) return
  if (stepValue.value === undefined) {
    commitValue(props.min ?? 0)
    return
  }
  commitValue(Number((stepValue.value + (props.spinStep ?? props.step) * direction).toPrecision(12)))
}
function handleArrow(event: KeyboardEvent): void {
  if (event.key === 'Enter') {
    event.preventDefault()
    finishInput()
    return
  }
  if (props.spinStep === undefined || !['ArrowUp', 'ArrowDown'].includes(event.key)) return
  event.preventDefault()
  stepBy(event.key === 'ArrowUp' ? 1 : -1)
}

function handleWheel(event: WheelEvent): void {
  // Scrolling the surrounding panel must not step a focused number input.
  ;(event.currentTarget as HTMLInputElement).blur()
}
</script>

<template>
  <div
    class="ui-number-field"
    :class="[
      `ui-number-field--${size}`,
      { 'ui-number-field--with-controls': controls, 'ui-number-field--custom-spin': spinStep !== undefined },
    ]"
  >
    <UiButton
      v-if="controls && controlsPlacement === 'split'"
      variant="secondary"
      icon
      :size="size"
      :aria-label="decrementLabel"
      :disabled="!canDecrement"
      @click="stepBy(-1)"
    >
      <span v-if="decrementText" class="ui-number-field__control-text">{{ decrementText }}</span>
      <UiIcon v-else name="minus" />
    </UiButton>

    <UiInput
      :id="inputId"
      class="ui-number-field__input"
      type="number"
      :model-value="inputValue"
      :placeholder="placeholder"
      :min="min"
      :max="max"
      :step="step"
      :size="size"
      :variant="variant"
      :disabled="disabled"
      :aria-label="ariaLabel"
      :title="title || undefined"
      @input="handleInput"
      @focus="focused = true"
      @blur="handleBlur"
      @keydown="handleArrow"
      @wheel.passive="handleWheel"
    />
    <span v-if="spinStep !== undefined && !controls" class="ui-number-field__arrows">
      <UiButton variant="ghost" size="xs" :aria-label="incrementLabel" :disabled="!canIncrement" @click="stepBy(1)">▴</UiButton>
      <UiButton variant="ghost" size="xs" :aria-label="decrementLabel" :disabled="!canDecrement" @click="stepBy(-1)">▾</UiButton>
    </span>

    <UiButton
      v-if="controls"
      variant="secondary"
      icon
      :size="size"
      :aria-label="incrementLabel"
      :disabled="!canIncrement"
      @click="stepBy(1)"
    >
      <span v-if="incrementText" class="ui-number-field__control-text">{{ incrementText }}</span>
      <UiIcon v-else name="plus" />
    </UiButton>

    <UiButton
      v-if="controls && controlsPlacement === 'after'"
      variant="secondary"
      icon
      :size="size"
      :aria-label="decrementLabel"
      :disabled="!canDecrement"
      @click="stepBy(-1)"
    >
      <span v-if="decrementText" class="ui-number-field__control-text">{{ decrementText }}</span>
      <UiIcon v-else name="minus" />
    </UiButton>
  </div>
</template>

<style scoped>
.ui-number-field {
  --internal-ui-number-field-input-width: 120px;

  display: inline-flex;
  align-items: center;
  gap: 6px;
  width: var(--ui-number-field-width, fit-content);
}

.ui-number-field__input {
  flex: 1 1 auto;
  min-width: 0;
  width: var(--ui-number-field-input-width, var(--internal-ui-number-field-input-width));
  text-align: var(--ui-number-field-text-align, center);
}

.ui-number-field--xs {
  --internal-ui-number-field-input-width: 72px;
}

.ui-number-field--sm {
  --internal-ui-number-field-input-width: 96px;
}

.ui-number-field--with-controls {
  --ui-button-icon-width: var(--ui-number-field-control-width, 28px);
  --ui-button-icon-height: var(--ui-number-field-control-height, 28px);
}

.ui-number-field--with-controls > .ui-button { flex-shrink: 0; }

.ui-number-field__control-text {
  font-size: 13px;
  font-weight: 600;
  line-height: 1;
}

.ui-number-field--custom-spin { position: relative; }
.ui-number-field--custom-spin .ui-number-field__input { appearance: textfield; padding-right: 24px; }

.ui-number-field--custom-spin .ui-number-field__input::-webkit-inner-spin-button,
.ui-number-field--custom-spin .ui-number-field__input::-webkit-outer-spin-button { appearance: none; margin: 0; }
.ui-number-field__arrows { position: absolute; right: 3px; top: 3px; bottom: 3px; display: flex; flex-direction: column; width: 20px; }
.ui-number-field__arrows button { flex: 1; min-height: 0; height: auto; padding: 0; border: 0; border-radius: 3px; background: transparent; color: var(--color-text-supporting); font-size: 12px; line-height: 1; cursor: pointer; }
.ui-number-field__arrows button:hover:not(:disabled) { background: var(--color-surface-muted); color: var(--color-text-heading); }
.ui-number-field__arrows button:disabled { opacity: 0.4; cursor: default; }

</style>
