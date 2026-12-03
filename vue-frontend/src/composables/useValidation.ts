import { getCurrentInstance, onUnmounted, ref } from 'vue'
import {
  getProviderDisplayName,
  isLocalProviderId,
  providerRequiresBaseUrl,
  providerRequiresModel,
  providerSupportsCapability,
  type ProviderCapability,
} from '@/config/aiProviders'
import { useSettingsStore } from '@/stores/settings'
import { useToast } from '@/utils/toast'
import type { ProofreadingRound } from '@/types/settings'
import { isSupportedHybridOcrCombo } from '@/utils/hybridOcr'

interface ValidationResult {
  valid: boolean
  message: string
  missingItems?: string[]
}

type ValidationType = 'normal' | 'hq' | 'image' | 'proofread' | 'ocr'

interface ValidationOptions {
  proofreadingRounds?: ProofreadingRound[]
}

export function useValidation() {
  const settingsStore = useSettingsStore()
  const toast = useToast()

  const isSettingsButtonHighlighted = ref(false)
  let highlightTimer: ReturnType<typeof setTimeout> | null = null

  function validateOcrConfig(): ValidationResult {
    const settings = settingsStore.settings
    const engine = settings.ocrEngine
    const baiduOcr = settings.baiduOcr
    const aiVisionOcr = settings.aiVisionOcr
    const missingItems: string[] = []

    if (!engine) {
      return {
        valid: false,
        message: '请先在顶部设置菜单中选择 OCR 引擎',
        missingItems: ['OCR 引擎']
      }
    }

    const validateEngineConfig = (ocrEngine: string, prefix = '') => {
      if (ocrEngine === 'baidu_ocr' && !baiduOcr.onlineModelId) {
        missingItems.push(`${prefix}百度 OCR 模型`)
      } else if (ocrEngine === 'ai_vision') {
        missingItems.push(...missingModel(aiVisionOcr, 'visionOcr', `${prefix}AI 视觉 OCR`))
      }
    }

    validateEngineConfig(engine)

    if (settings.hybridOcr?.enabled) {
      if (!isSupportedHybridOcrCombo(engine, settings.hybridOcr.secondaryEngine)) {
        return {
          valid: false,
          message: '请先在顶部设置菜单中选择 MangaOCR / 48px OCR 组合',
          missingItems: ['混合OCR引擎组合']
        }
      }
      validateEngineConfig(settings.hybridOcr.secondaryEngine, '备用')
    }

    if (missingItems.length > 0) {
      return {
        valid: false,
        message: '请在设置的 OCR识别中选择已配置的模型',
        missingItems
      }
    }

    return { valid: true, message: '' }
  }

  function missingModel(
    selection: { onlineModelId?: string; provider: string; modelName: string; customBaseUrl: string },
    capability: ProviderCapability,
    label: string,
  ): string[] {
    if (selection.onlineModelId) return []
    const { provider, modelName, customBaseUrl } = selection
    if (!isLocalProviderId(provider) || !providerSupportsCapability(provider, capability)) {
      return [`${label}模型`]
    }
    const name = getProviderDisplayName(provider)
    const missing: string[] = []
    if (providerRequiresModel(provider) && !modelName.trim()) missing.push(`${name} 的模型名称`)
    if (providerRequiresBaseUrl(provider) && !customBaseUrl.trim()) missing.push(`${name} 的服务地址`)
    return missing
  }

  function validateTranslationConfig(): ValidationResult {
    const missingItems = missingModel(settingsStore.settings.translation, 'translation', '翻译')
    return { valid: !missingItems.length, message: '请在设置的翻译服务中选择已配置的模型', missingItems }
  }

  function validateHqTranslationConfig(): ValidationResult {
    const missingItems = missingModel(settingsStore.settings.hqTranslation, 'hqTranslation', '高质量翻译')
    return { valid: !missingItems.length, message: '请在设置 → 翻译服务 → 高质量翻译中选择模型', missingItems }
  }

  function validateProofreadingConfig(rounds = settingsStore.settings.proofreading.rounds): ValidationResult {
    if (!rounds.length) {
      return { valid: false, message: '请先在顶部设置菜单中添加至少一个校对轮次', missingItems: ['校对轮次'] }
    }

    for (const [index, round] of rounds.entries()) {
      const roundName = round.name || `轮次${index + 1}`
      const missingItems = missingModel(round, 'hqTranslation', roundName)
      if (missingItems.length) {
        return {
          valid: false,
          message: `请在设置 → 翻译服务 → AI 校对中为 ${roundName} 选择模型`,
          missingItems,
        }
      }
    }
    return { valid: true, message: '' }
  }

  function validateBeforeTranslation(
    type: ValidationType = 'normal',
    options: ValidationOptions = {}
  ): boolean {
    let result: ValidationResult

    switch (type) {
      case 'normal':
        result = validateTranslationConfig()
        break
      case 'hq':
        result = validateHqTranslationConfig()
        break
      case 'image':
        result = {
          valid: !!settingsStore.settings.imageTranslation.onlineModelId,
          message: '请在设置 → 翻译服务 → 生图翻译中选择图生图模型',
        }
        break
      case 'proofread':
        result = validateProofreadingConfig(options.proofreadingRounds)
        break
      case 'ocr':
        result = validateOcrConfig()
        break
      default: {
        const exhaustive: never = type
        return exhaustive
      }
    }

    if (!result.valid) {
      toast.error(result.message)
      highlightSettingsButton()
      return false
    }

    return true
  }

  function clearHighlightTimer(): void {
    if (highlightTimer) {
      clearTimeout(highlightTimer)
      highlightTimer = null
    }
    isSettingsButtonHighlighted.value = false
  }

  function highlightSettingsButton(): void {
    clearHighlightTimer()
    isSettingsButtonHighlighted.value = true

    highlightTimer = setTimeout(() => {
      clearHighlightTimer()
    }, 3000)
  }

  if (getCurrentInstance()) {
    onUnmounted(() => {
      clearHighlightTimer()
    })
  }

  return {
    isSettingsButtonHighlighted,
    validateBeforeTranslation,
  }
}
