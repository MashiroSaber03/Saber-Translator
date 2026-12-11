import rules from '../../../src/shared/online_model_capabilities.json'
import type { components } from '@/api/generated/v2'
import {
  AI_PROVIDER_MANIFEST,
  getProviderManifest,
  providerSupportsCapability,
  type ProviderCapability,
} from './aiProviders'

export type OnlineModelChoice = components['schemas']['OnlineModel']
export type OnlineModelConnection = components['schemas']['OnlineModelConnection']
export type OnlineModelCatalog = components['schemas']['OnlineModelCatalog']
export type OnlineModelOperation = components['schemas']['OnlineModelOperation']
export type OnlineModelRole = keyof typeof rules.roles

const operations = Object.entries(rules.operations) as [
  OnlineModelOperation, { label: string; protocol?: ProviderCapability; providers?: string[] },
][]
const roleRules = rules.roles as Record<OnlineModelRole, OnlineModelOperation[]>
export const ONLINE_MODEL_LABELS = Object.fromEntries(
  operations.map(([operation, rule]) => [operation, rule.label]),
) as Record<OnlineModelOperation, string>
export const ONLINE_MODELS_DOMAIN = 'online_models'
export const ONLINE_CONNECTION_DOMAIN = 'online_model_connection'

const special: Record<string, { label: string; baseUrl: string; modelName?: string }> = {
  openai_decisions: { label: 'OpenAI Decisions', baseUrl: 'https://api.openai.com/v1' },
  jev: { label: 'TypeSafe', baseUrl: 'https://api.typesafe.ai/v1' },
  gemini_decisions: {
    label: 'Gemini Decisions', baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
    modelName: 'gemini-decision-1',
  },
  baidu_ocr: { label: '百度 OCR', baseUrl: '', modelName: 'standard' },
}
export const FIXED_TRANSLATION_SERVICES = new Set(rules.operations.translation.providers)

export const ONLINE_SUPPLIERS = [
  ...AI_PROVIDER_MANIFEST.filter(p => onlineModelOperations(p.id).length).map(p => ({ value: p.id, label: p.label })),
  ...Object.entries(special).map(([value, { label }]) => ({ value, label })),
]

export function onlineModelOperations(provider: string): OnlineModelOperation[] {
  if (getProviderManifest(provider)?.isLocal) return []
  return operations.filter(([, rule]) => rule.providers?.includes(provider)
    || (rule.protocol && providerSupportsCapability(provider, rule.protocol))).map(([operation]) => operation)
}

export function defaultOnlineAddress(provider: string): string {
  return special[provider]?.baseUrl ?? getProviderManifest(provider)?.defaultBaseUrl ?? ''
}

export function defaultOnlineModelName(provider: string): string {
  return special[provider]?.modelName ?? ''
}

export function onlineModelProvider(provider: string): string {
  return provider === 'openai_decisions' ? 'openai' : provider === 'baidu_ocr' ? 'baidu' : provider
}

export function isOnlineModelRole(value: unknown): value is OnlineModelRole {
  return typeof value === 'string' && Object.hasOwn(roleRules, value)
}

export function acceptedOnlineOperations(role: OnlineModelRole): OnlineModelOperation[] {
  return roleRules[role]
}

export function supportsOnlineModelRole(provider: string, role: OnlineModelRole): boolean {
  return onlineModelOperations(provider).some(operation => roleRules[role].includes(operation))
}

export function matchesOnlineModel(model: OnlineModelChoice, role: OnlineModelRole): boolean {
  return roleRules[role].includes(model.operation)
    && onlineModelOperations(model.connection.provider).includes(model.operation)
}

export function onlineSupplierLabel(provider: string): string {
  return ONLINE_SUPPLIERS.find(item => item.value === provider)?.label ?? provider
}

export function onlineModelSupplierLabel(model: OnlineModelChoice): string {
  return model.providerDisplayName || onlineSupplierLabel(model.connection.provider)
}

export function onlineModelName(model: OnlineModelChoice): string {
  return model.connection.provider === 'baidu_ocr'
    ? (model.modelName === 'high_precision' ? '高精度版' : '标准版')
    : model.modelName
}

export function onlineModelLabel(model: OnlineModelChoice): string {
  const provider = onlineModelSupplierLabel(model)
  const name = onlineModelName(model)
  return name ? `${provider} · ${name}` : provider
}

export function onlineSelection(model: OnlineModelChoice) {
  return {
    onlineModelId: model.id,
    modelName: model.modelName,
    customBaseUrl: model.connection.baseUrl,
    apiKey: '',
  }
}

export function modelSelectionValue(selection: { provider?: string; onlineModelId?: string }): string {
  const { provider, onlineModelId } = selection
  if (onlineModelId) return onlineModelId
  return provider && (provider === 'valen' || getProviderManifest(provider)?.isLocal) ? provider : 'online'
}

export function connectionSecretFields(provider: string): Array<{ key: string; label: string }> {
  if (provider === 'baidu_ocr') return [
    { key: 'baidu_api_key', label: 'API Key' }, { key: 'baidu_secret_key', label: 'Secret Key' },
  ]
  if (provider === 'baidu_translate') return [
    { key: 'api_key', label: 'App ID' }, { key: 'app_secret', label: '密钥' },
  ]
  if (provider === 'youdao_translate') return [
    { key: 'api_key', label: 'App Key' }, { key: 'app_secret', label: 'App Secret' },
  ]
  return [{ key: 'api_key', label: 'API Key' }]
}

export function readCatalogChoices(document?: components['schemas']['SettingsDocument'] | null): OnlineModelChoice[] {
  const row = document?.settings.find(entry => entry.domain === ONLINE_MODELS_DOMAIN)
  return (row?.payload as OnlineModelCatalog | undefined)?.models ?? []
}
