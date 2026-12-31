import type { PublicModelKey } from '../api/v2/auth'
import type { UiSelectOption } from '../components/ui/selectTypes'

export const UPSCALE_MODEL_OPTIONS = [
  { value: 'waifu2x_art_scan', label: 'Waifu2x SwinUNet Art/Scan' },
] as const
export type UpscaleModelId = typeof UPSCALE_MODEL_OPTIONS[number]['value']
export const DEFAULT_UPSCALE_MODEL_ID: UpscaleModelId = 'waifu2x_art_scan'

export type ManagedModelKey = PublicModelKey | 'valen_08b' | 'valen_2b' | 'valen_1_5_4b_q8' | UpscaleModelId
export type ManagedModelKeys = Partial<Record<string, ManagedModelKey>>

export const OCR_MODEL_KEYS: Partial<Record<string, PublicModelKey>> = {
  manga_ocr: 'manga_ocr', '48px_ocr': 'ocr_48px',
  paddle_ocr: 'paddle_ocr', paddleocr_vl: 'paddleocr_vl',
}
export const DETECTOR_MODEL_KEYS: Partial<Record<string, PublicModelKey>> = {
  default: 'detector_default', ctd: 'detector_ctd', yolo: 'detector_yolo',
}
export const INPAINT_MODEL_KEYS: Partial<Record<string, PublicModelKey>> = {
  lama_mpe: 'lama_mpe', litelama: 'litelama', lama_manga: 'lama_manga', flux3: 'flux3',
}

export const VALEN_MODEL_KEYS = {
  'Valen-0.8B': 'valen_08b',
  'Valen-2B': 'valen_2b',
  'Valen-Decision-1.5-4B-Q8': 'valen_1_5_4b_q8',
} as const satisfies ManagedModelKeys

export const UPSCALE_MODEL_KEYS = Object.fromEntries(
  UPSCALE_MODEL_OPTIONS.map(({ value }) => [value, value]),
) satisfies ManagedModelKeys

export function isUpscaleModelId(value: unknown): value is UpscaleModelId {
  return UPSCALE_MODEL_OPTIONS.some(option => option.value === value)
}

export function requiredLocalModels(model: ManagedModelKey): ManagedModelKey[] {
  // CTD/YOLO provide boxes; their precise masks still come from Default.
  if (model === 'detector_ctd' || model === 'detector_yolo') {
    return [model, 'detector_default']
  }
  return [model === 'aux_ysg_yolo' ? 'detector_yolo' : model]
}

export function localModelInstalled(model: PublicModelKey, installed: readonly string[]): boolean {
  return requiredLocalModels(model).every(key => installed.includes(key))
}

export function installedModelOptions<T extends UiSelectOption>(
  options: T[], keys: Partial<Record<string, PublicModelKey>>, installed: readonly string[],
): T[] {
  return options.filter(option => {
    const model = keys[String(option.value)]
    return !model || localModelInstalled(model, installed)
  })
}
