import type { OnlineModelChoice, OnlineModelRole } from '../../config/onlineModels'
import type { UiSelectOption, UiSelectValue } from '../ui/selectTypes'

export interface ModelPickerOption extends UiSelectOption {
  state?: string
  problem?: string
  action?: { label: string; title?: string; disabled: boolean; run: () => void }
}

export interface ModelPickerProps {
  role?: OnlineModelRole
  label: string
  models?: OnlineModelChoice[]
  modelId?: string
  localProvider?: UiSelectValue
  localOptions?: readonly ModelPickerOption[]
  inputId?: string
  size?: 'md' | 'sm'
  placeholder?: string
  disabled?: boolean
  loading?: boolean
  error?: string
  addLabel?: string
}
