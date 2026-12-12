import { normalizeProviderId } from '@/config/aiProviders'
import { onlineModelProvider, onlineSelection, type OnlineModelChoice } from '@/config/onlineModels'

export type ProviderCredentialConfig = {
  onlineModelId?: string
  apiKey?: string
  modelName?: string
  customBaseUrl?: string
}

export type ProviderCredentialTarget = {
  onlineModelId?: string
  apiKey: string
  modelName: string
  customBaseUrl: string
}

export function switchModel(
  target: ProviderCredentialTarget & { provider: string },
  selection: string | OnlineModelChoice,
  save: (provider: string) => void,
  restore: (key: string) => void,
): boolean {
  const provider = typeof selection === 'string'
    ? normalizeProviderId(selection)
    : onlineModelProvider(selection.connection.provider)
  const key = typeof selection === 'string' ? provider : selection.id
  if ((target.onlineModelId ?? target.provider) === key) return false

  save(target.provider)
  target.provider = provider
  restore(key)
  if (typeof selection !== 'string') Object.assign(target, onlineSelection(selection))
  return true
}

type NormalizeProvider = (provider: string) => string | null

type SaveProviderCacheEntryOptions<TConfig> = {
  provider: string
  cache: Record<string, TConfig>
  buildConfig: () => TConfig
  normalizeProvider?: NormalizeProvider
}

type RestoreProviderCacheEntryOptions<TConfig> = {
  provider: string
  cache: Record<string, TConfig>
  applyCached: (config: TConfig) => void
  resetToDefaults: () => void
  normalizeProvider?: NormalizeProvider
}

function getProviderCacheKey(provider: string, normalizeProvider: NormalizeProvider): string | null {
  if (!provider) return null
  const normalizedProvider = normalizeProvider(provider)
  return normalizedProvider || null
}

export function snapshotProviderCredentials(
  target: ProviderCredentialTarget
): ProviderCredentialTarget {
  return {
    ...(target.onlineModelId ? { onlineModelId: target.onlineModelId } : {}),
    apiKey: target.apiKey,
    modelName: target.modelName,
    customBaseUrl: target.customBaseUrl,
  }
}

export function applyProviderCredentials(
  target: ProviderCredentialTarget,
  config: ProviderCredentialConfig
): void {
  target.onlineModelId = config.onlineModelId
  if (config.apiKey !== undefined) target.apiKey = config.apiKey
  if (config.modelName !== undefined) target.modelName = config.modelName
  if (config.customBaseUrl !== undefined) target.customBaseUrl = config.customBaseUrl
}

export function clearProviderCredentials(target: ProviderCredentialTarget): void {
  delete target.onlineModelId
  target.apiKey = ''
  target.modelName = ''
  target.customBaseUrl = ''
}

export function saveProviderCacheEntry<TConfig extends ProviderCredentialConfig>({
  provider,
  cache,
  buildConfig,
  normalizeProvider = normalizeProviderId,
}: SaveProviderCacheEntryOptions<TConfig>): void {
  const providerKey = getProviderCacheKey(provider, normalizeProvider)
  if (!providerKey) return

  const config = buildConfig()
  cache[config.onlineModelId ?? providerKey] = config
}

export function restoreProviderCacheEntry<TConfig>({
  provider,
  cache,
  applyCached,
  resetToDefaults,
  normalizeProvider = normalizeProviderId,
}: RestoreProviderCacheEntryOptions<TConfig>): void {
  const providerKey = getProviderCacheKey(provider, normalizeProvider)
  if (!providerKey) return

  const cached = cache[providerKey]
  resetToDefaults()
  if (cached) applyCached(cached)
}
