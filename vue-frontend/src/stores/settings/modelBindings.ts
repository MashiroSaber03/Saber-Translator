import type { TranslationSettings } from '@/types/translationSettings'
import { modelSelectionValue } from '@/config/onlineModels'
import { deepClone } from '@/utils/deepClone'
import { proofreadingProviderDomain } from './proofreadingIdentity'

export function modelSections(value: TranslationSettings) {
  return [
    ['translation', value.translation], ['hq', value.hqTranslation], ['plugin_agent', value.pluginAgent],
    ['image_translation', value.imageTranslation],
    ['ai_vision_ocr', value.aiVisionOcr], ['ocr', value.baiduOcr],
    ...value.proofreading.rounds.map(round => [proofreadingProviderDomain(round.id), round] as const),
  ] as const
}

export function persistModelSelections(value: TranslationSettings): void {
  for (const [, section] of modelSections(value)) {
    const selector = modelSelectionValue(section)
    Object.assign(section, { provider: selector })
    delete section.onlineModelId
  }
}

// Both the web editor and the extension write the same translation document.
// The style and credentials have separate persistence paths.
export function sanitizedSettingsPayload(value: TranslationSettings): Record<string, unknown> {
  const payload = deepClone(value)
  persistModelSelections(payload)
  for (const [, section] of modelSections(payload)) {
    const fields = section as { apiKey?: string; secretKey?: string }
    delete fields.apiKey
    delete fields.secretKey
  }
  const { textStyle: _style, ...settings } = payload
  return settings
}
