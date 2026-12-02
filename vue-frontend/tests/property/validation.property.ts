import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import * as fc from 'fast-check'

import { useValidation } from '@/composables/useValidation'
import { useSettingsStore } from '@/stores/settings'
import type { ProofreadingRound } from '@/types/settings'

const toast = vi.hoisted(() => ({ error: vi.fn() }))

vi.mock('@/utils/toast', () => ({
  useToast: () => toast,
}))

describe('validation properties', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('requires a model card binding for online translation and HQ', () => {
    fc.assert(fc.property(fc.uuid(), onlineModelId => {
      setActivePinia(createPinia())
      const store = useSettingsStore()
      const validation = useValidation()
      const legacyFields = {
        apiKey: 'key', modelName: 'model', customBaseUrl: 'https://provider.example/v1',
      }
      store.setTranslationProvider('openai')
      store.setHqProvider('openai')
      store.updateTranslationService(legacyFields)
      store.updateHqTranslation(legacyFields)

      expect(validation.validateBeforeTranslation('normal')).toBe(false)
      expect(validation.validateBeforeTranslation('hq')).toBe(false)

      store.updateTranslationService({ onlineModelId })
      store.updateHqTranslation({ onlineModelId })

      expect(validation.validateBeforeTranslation('normal')).toBe(true)
      expect(validation.validateBeforeTranslation('hq')).toBe(true)
    }))
  })

  it('validates proofreading only through the page-facing workflow entry', () => {
    const validRound: ProofreadingRound = {
      id: '11111111-1111-4111-8111-111111111111',
      name: '第一轮',
      provider: 'deepseek',
      onlineModelId: '22222222-2222-4222-8222-222222222222',
      apiKey: '',
      modelName: '',
      customBaseUrl: '',
      batchSize: 5,
      rpmLimit: 0,
      forceJsonOutput: false,
      prompt: '',
    }
    const validation = useValidation()

    expect(validation.validateBeforeTranslation('proofread', {
      proofreadingRounds: [validRound],
    })).toBe(true)
    expect(validation.validateBeforeTranslation('proofread', {
      proofreadingRounds: [],
    })).toBe(false)
  })

  it('validates local OCR and requires a card for Baidu and AI vision OCR', () => {
    const store = useSettingsStore()
    const validation = useValidation()
    const onlineModelId = '22222222-2222-4222-8222-222222222222'

    store.setOcrEngine('manga_ocr')
    expect(validation.validateBeforeTranslation('ocr')).toBe(true)

    store.setOcrEngine('baidu_ocr')
    expect(validation.validateBeforeTranslation('ocr')).toBe(false)
    store.updateBaiduOcr({ onlineModelId })
    expect(validation.validateBeforeTranslation('ocr')).toBe(true)

    store.setOcrEngine('ai_vision')
    expect(validation.validateBeforeTranslation('ocr')).toBe(false)
    store.updateAiVisionOcr({ onlineModelId })
    expect(validation.validateBeforeTranslation('ocr')).toBe(true)
  })
})
