import type {
  HqTranslationProvider,
  OcrEngine,
  PluginAgentProvider,
  TextDetector,
  TranslationProvider,
} from './settingsProviders'
import type { OpenAICompatibleOptions } from './openaiSettings'
import type {
  AiVisionOcrSettings,
  BaiduOcrSettings,
  HybridOcrSettings,
  PaddleOcrVlSettings,
} from './ocrSettings'
import type { UpscaleModelId } from '@/utils/localModelAvailability'
import type { ParallelStageKind } from '@/constants'
import type { TextStyleSettings } from './textStyleSettings'

export type TranslationMode = 'batch' | 'single'

export interface TranslationServiceSettings {
  onlineModelId?: string
  provider: TranslationProvider
  apiKey: string
  modelName: string
  customBaseUrl: string
  openaiOptions: OpenAICompatibleOptions
  translationMode: TranslationMode
  batchNormalPrompt: string
  batchJsonPrompt: string
  singleNormalPrompt: string
  singleJsonPrompt: string
}

export interface HqTranslationSettings {
  onlineModelId?: string
  provider: HqTranslationProvider
  apiKey: string
  modelName: string
  customBaseUrl: string
  openaiOptions: OpenAICompatibleOptions
  batchSize: number
  prompt: string
}

export interface PluginAgentSettings {
  onlineModelId?: string
  provider: PluginAgentProvider
  apiKey: string
  modelName: string
  customBaseUrl: string
  openaiOptions: OpenAICompatibleOptions
}

export interface ProofreadingRound {
  onlineModelId?: string
  id: string
  name: string
  provider: HqTranslationProvider
  apiKey: string
  modelName: string
  customBaseUrl: string
  openaiOptions: OpenAICompatibleOptions
  batchSize: number
  prompt: string
}

export interface ProofreadingSettings {
  enabled: boolean
  rounds: ProofreadingRound[]
}

export interface BoxExpandSettings {
  ratio: number
  top: number
  bottom: number
  left: number
  right: number
}

export interface PreciseMaskSettings {
  dilateSize: number
  boxExpandRatio: number
}

export interface ParallelSettings {
  enabled: boolean
  deepLearningLockSize: number
  maxActiveStages: number
  stageConcurrency: Record<ParallelStageKind, number>
}

export interface TranslationSettings {
  textStyle: TextStyleSettings
  ocrEngine: OcrEngine
  textDetector: TextDetector
  upscaleModel: UpscaleModelId
  minTextBlockAreaPercent: number
  enableAuxYoloDetection: boolean
  auxYoloConfThreshold: number
  auxYoloOverlapThreshold: number
  enableSaberYoloRefine: boolean
  saberYoloRefineOverlapThreshold: number
  baiduOcr: BaiduOcrSettings
  paddleOcrVl: PaddleOcrVlSettings
  aiVisionOcr: AiVisionOcrSettings
  hybridOcr: HybridOcrSettings
  translation: TranslationServiceSettings
  imageTranslation: {
    onlineModelId?: string
    provider: string
    modelName: string
    customBaseUrl: string
    prompt: string
    rpmLimit: number
    businessRetries: number
    transportRetries: number
    timeoutSeconds: number
  }
  targetLanguage: string
  translatePrompt: string
  useTextboxPrompt: boolean
  textboxPrompt: string
  hqTranslation: HqTranslationSettings
  pluginAgent: PluginAgentSettings
  proofreading: ProofreadingSettings
  boxExpand: BoxExpandSettings
  preciseMask: PreciseMaskSettings
  showDetectionDebug: boolean
  parallel: ParallelSettings
  removeTextWithOcr: boolean
  aiLineBreaks: boolean
  compressVisionImages: boolean
  lamaDisableResize: boolean
  lamaRegionalInpainting: boolean
}

export type TranslationSettingsUpdates = Partial<TranslationSettings>
