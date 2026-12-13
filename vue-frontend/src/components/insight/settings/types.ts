import {
  AI_PROVIDER_MANIFEST,
  getProviderOptionsForCapability,
} from '@/config/aiProviders'

export const VLM_PROVIDER_OPTIONS = getProviderOptionsForCapability('vlm')

export const LLM_PROVIDER_OPTIONS = getProviderOptionsForCapability('chat')

export const EMBEDDING_PROVIDER_OPTIONS = getProviderOptionsForCapability('embedding')

export const PROMPT_TYPE_OPTIONS = [
  { value: 'batch_analysis', label: '批量分析提示词' },
  { value: 'segment_summary', label: '段落总结提示词' },
  { value: 'qa_response', label: '问答响应提示词' },
]

export const SUPPORTED_FETCH_PROVIDERS = AI_PROVIDER_MANIFEST
  .filter(entry => entry.capabilities.includes('modelFetch') && entry.kind !== 'adapter')
  .map(entry => entry.id)
