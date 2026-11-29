import { getCurrentInstance, onUnmounted, ref } from 'vue'
import {
  getProviderDisplayName,
  isLocalProviderId,
  normalizeProviderId,
  providerRequiresApiKeyForBaseUrl,
  providerRequiresBaseUrl,
  providerRequiresModel,
  providerSupportsCapability,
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

type ValidationType = 'normal' | 'hq' | 'proofread' | 'ocr'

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
        const apiKey = baiduOcr?.apiKey?.trim() ?? ''
        const secretKey = baiduOcr?.secretKey?.trim() ?? ''
        if (!apiKey) {
          missingItems.push(`${prefix}百度OCR 的 API Key`)
        }
        if (!secretKey) {
          missingItems.push(`${prefix}百度OCR 的 Secret Key`)
        }
      }

      if (ocrEngine === 'ai_vision' && !aiVisionOcr.onlineModelId) {
        if (
          !aiVisionOcr?.provider
          || !providerSupportsCapability(aiVisionOcr.provider, 'visionOcr')
        ) {
          missingItems.push(`${prefix}AI视觉OCR 的服务商`)
        }
        if (
          aiVisionOcr?.provider &&
          providerRequiresApiKeyForBaseUrl(
            normalizeProviderId(aiVisionOcr.provider),
            aiVisionOcr.customBaseUrl,
          ) &&
          !aiVisionOcr?.apiKey?.trim()
        ) {
          missingItems.push(`${prefix}AI视觉OCR 的 API Key`)
        }
        if (
          aiVisionOcr?.provider
          && providerRequiresModel(aiVisionOcr.provider)
          && (!aiVisionOcr?.modelName || aiVisionOcr.modelName.trim() === '')
        ) {
          missingItems.push(`${prefix}AI视觉OCR 的模型名称`)
        }
        if (
          aiVisionOcr?.provider
          && providerRequiresBaseUrl(aiVisionOcr.provider)
          &&
          (!aiVisionOcr?.customBaseUrl || aiVisionOcr.customBaseUrl.trim() === '')
        ) {
          missingItems.push(`${prefix}AI视觉OCR 的自定义 Base URL`)
        }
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

  function validateTranslationConfig(): ValidationResult {
    const { translation } = settingsStore.settings
    if (translation.onlineModelId) return { valid: true, message: '' }
    const { provider, apiKey, modelName, customBaseUrl } = translation
    const missingItems: string[] = []

    if (!provider || !providerSupportsCapability(provider, 'translation')) {
      return {
        valid: false,
        message: '请在设置的翻译服务中选择模型',
        missingItems: ['翻译服务商']
      }
    }

    if (providerRequiresApiKeyForBaseUrl(provider, customBaseUrl)) {
      if (!apiKey?.trim()) {
        missingItems.push(`${getProviderDisplayName(provider)} 的 API Key`)
      }
    }

    if (
      providerRequiresModel(provider)
      && (!modelName || modelName.trim() === '')
    ) {
      missingItems.push(`${getProviderDisplayName(provider)} 的模型名称`)
    }

    if (providerRequiresBaseUrl(provider)) {
      if (!customBaseUrl || customBaseUrl.trim() === '') {
        missingItems.push('自定义 OpenAI 服务的 Base URL')
      }
    }

    if (missingItems.length > 0) {
      return {
        valid: false,
        message: isLocalProviderId(provider)
          ? `请先在设置中填写 ${missingItems[0]}`
          : '请在设置的翻译服务中选择已配置的模型',
        missingItems
      }
    }

    return { valid: true, message: '' }
  }

  function validateHqTranslationConfig(): ValidationResult {
    const { hqTranslation } = settingsStore.settings
    if (hqTranslation.onlineModelId) return { valid: true, message: '' }
    const { provider, apiKey, modelName, customBaseUrl } = hqTranslation
    const missingItems: string[] = []

    if (!provider || !providerSupportsCapability(provider, 'hqTranslation')) {
      return {
        valid: false,
        message: '请在设置的高质量翻译中选择模型',
        missingItems: ['高质量翻译服务商']
      }
    }

    if (
      providerRequiresApiKeyForBaseUrl(provider, customBaseUrl)
      && !apiKey?.trim()
    ) {
      missingItems.push('高质量翻译的 API Key')
    }

    if (providerRequiresModel(provider) && (!modelName || modelName.trim() === '')) {
      missingItems.push('高质量翻译的模型名称')
    }

    if (providerRequiresBaseUrl(provider)) {
      if (!customBaseUrl || customBaseUrl.trim() === '') {
        missingItems.push('高质量翻译的 Base URL')
      }
    }

    if (missingItems.length > 0) {
      return {
        valid: false,
        message: isLocalProviderId(provider)
          ? `请先在设置中填写 ${missingItems[0]}`
          : '请在设置的高质量翻译中选择已配置的模型',
        missingItems
      }
    }

    return { valid: true, message: '' }
  }

  function validateProofreadingConfig(proofreadingRounds?: ProofreadingRound[]): ValidationResult {
    const rounds = proofreadingRounds || settingsStore.settings.proofreading.rounds
    const missingItems: string[] = []

    if (!rounds || rounds.length === 0) {
      return {
        valid: false,
        message: '请先在顶部设置菜单中添加至少一个校对轮次',
        missingItems: ['校对轮次']
      }
    }

    for (let i = 0; i < rounds.length; i++) {
      const round = rounds[i]
      if (!round || round.onlineModelId) continue

      const roundName = round.name || `轮次${i + 1}`

      if (
        !round.provider
        || !providerSupportsCapability(round.provider, 'hqTranslation')
      ) {
        missingItems.push(`校对 ${roundName} 的服务商`)
      }

      if (
        providerRequiresApiKeyForBaseUrl(round.provider, round.customBaseUrl)
        && !round.apiKey?.trim()
      ) {
        missingItems.push(`校对 ${roundName} 的 API Key`)
      }

      if (
        providerRequiresModel(round.provider)
        && (!round.modelName || round.modelName.trim() === '')
      ) {
        missingItems.push(`校对 ${roundName} 的模型名称`)
      }

      if (
        providerRequiresBaseUrl(round.provider)
        && (!round.customBaseUrl || round.customBaseUrl.trim() === '')
      ) {
        missingItems.push(`校对 ${roundName} 的 Base URL`)
      }

      if (missingItems.length > 0) {
        return {
          valid: false,
          message: `请在设置的 AI校对中为 ${roundName} 选择已配置的模型`,
          missingItems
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
