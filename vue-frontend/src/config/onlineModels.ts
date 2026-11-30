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
export type OnlineModelTag = components['schemas']['OnlineModelTag']
const pickerRoles = { ...rules.roles, ocr_picker: rules.roles.ai_vision_ocr }
export type OnlineModelRole = keyof typeof pickerRoles

const tagRules = Object.entries(rules.tags) as [OnlineModelTag, { label: string; capabilities: ProviderCapability[] }][]
const roleRules = pickerRoles as Record<OnlineModelRole, { tags: OnlineModelTag[]; capability?: ProviderCapability }>
export const ONLINE_MODEL_LABELS = Object.fromEntries(tagRules.map(([tag, rule]) => [tag, rule.label])) as Record<OnlineModelTag, string>
export const ONLINE_MODELS_DOMAIN = 'online_models'
export const ONLINE_CONNECTION_DOMAIN = 'online_model_connection'

const special = {
  openai_decisions: { label: 'OpenAI Decisions', baseUrl: 'https://api.openai.com/v1', tag: 'decision' },
  jev: { label: 'TypeSafe', baseUrl: 'https://api.typesafe.ai/v1', tag: 'decision' },
  baidu_ocr: { label: '百度 OCR', baseUrl: '', tag: 'vision' },
} as const
export const FIXED_TRANSLATION_SERVICES = new Set(['baidu_translate', 'youdao_translate', 'caiyun'])

function specialProvider(provider: string) {
  return special[provider as keyof typeof special]
}

export const ONLINE_SUPPLIERS = [
  ...AI_PROVIDER_MANIFEST.filter(p => !p.isLocal).map(p => ({ value: p.id, label: p.label })),
  ...Object.entries(special).map(([value, { label }]) => ({ value, label })),
]

export function onlineModelTags(provider: string): OnlineModelTag[] {
  const adapter = specialProvider(provider)
  if (adapter) return [adapter.tag]
  return tagRules.filter(([, rule]) => rule.capabilities.some(capability => providerSupportsCapability(provider, capability)))
    .map(([tag]) => tag)
}

export function defaultOnlineAddress(provider: string): string {
  return specialProvider(provider)?.baseUrl ?? getProviderManifest(provider)?.defaultBaseUrl ?? ''
}

export function onlineModelProvider(provider: string): string {
  return provider === 'openai_decisions' ? 'openai' : provider === 'baidu_ocr' ? 'baidu' : provider
}

export function isOnlineModelRole(value: unknown): value is OnlineModelRole {
  return typeof value === 'string' && Object.hasOwn(roleRules, value)
}

export function requiredOnlineModelTags(role: OnlineModelRole): OnlineModelTag[] {
  return roleRules[role].tags
}

export function supportsOnlineModelRole(provider: string, role: OnlineModelRole): boolean {
  if (role === 'font_matching') return specialProvider(provider)?.tag === 'decision'
  if ((role === 'ocr' || role === 'ocr_picker') && provider === 'baidu_ocr') return true
  const capability = roleRules[role].capability
  return !!capability && providerSupportsCapability(provider, capability)
}

export function matchesOnlineModel(model: OnlineModelChoice, role: OnlineModelRole): boolean {
  return supportsOnlineModelRole(model.connection.provider, role)
    && requiredOnlineModelTags(role).every(tag => model.tags.includes(tag))
}

export function onlineSupplierLabel(provider: string): string {
  return ONLINE_SUPPLIERS.find(item => item.value === provider)?.label ?? provider
}

export function onlineModelName(model: OnlineModelChoice): string {
  return model.connection.provider === 'baidu_ocr'
    ? (model.modelName === 'high_precision' ? '高精度版' : '标准版')
    : model.modelName
}

export function onlineModelLabel(model: OnlineModelChoice): string {
  const provider = onlineSupplierLabel(model.connection.provider)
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
