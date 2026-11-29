import type { OpenAICompatibleOptions } from '@/types/settings'

interface ProviderConfig {
  onlineModelId?: string
  apiKey?: string
  modelName?: string
  customBaseUrl?: string
}

export interface TranslationProviderConfig extends ProviderConfig {
  openaiOptions?: OpenAICompatibleOptions
  translationMode?: 'batch' | 'single'
}

export interface HqTranslationProviderConfig extends ProviderConfig {
  batchSize?: number
  openaiOptions?: OpenAICompatibleOptions
  prompt?: string
}

export interface PluginAgentProviderConfig extends ProviderConfig {
  openaiOptions?: OpenAICompatibleOptions
}

export interface AiVisionOcrProviderConfig extends ProviderConfig {
  prompt?: string
  promptMode?: 'normal' | 'json' | 'paddleocr_vl'
  openaiOptions?: OpenAICompatibleOptions
  minImageSize?: number
}

export type FontMatchingProviderConfig = ProviderConfig

export interface ProviderConfigsCache {
  translation: Record<string, TranslationProviderConfig>
  hqTranslation: Record<string, HqTranslationProviderConfig>
  pluginAgent: Record<string, PluginAgentProviderConfig>
  aiVisionOcr: Record<string, AiVisionOcrProviderConfig>
  fontMatching: Record<string, FontMatchingProviderConfig>
}
