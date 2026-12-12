import { computed, type Ref } from 'vue'
import type { OnlineModelChoice } from '@/config/onlineModels'
import { createDefaultSettings } from '../defaults'
import {
  applyOpenAiOptionsPatch,
  cloneOpenAiOptions,
  type OpenAiOptionsPatch,
} from '@/utils/openaiOptions'
import type {
  PluginAgentProvider,
  PluginAgentSettings,
  TranslationSettings,
} from '@/types/settings'
import type { PluginAgentProviderConfig, ProviderConfigsCache } from '../types'
import {
  applyProviderCredentials,
  clearProviderCredentials,
  restoreProviderCacheEntry,
  saveProviderCacheEntry,
  snapshotProviderCredentials,
  switchModel,
} from '../providerConfigCache'

export function usePluginAgentSettings(
  settings: Ref<TranslationSettings>,
  providerConfigs: Ref<ProviderConfigsCache>,
) {
  type AgentUiUpdates = Partial<Omit<PluginAgentSettings, 'provider'>>
    & OpenAiOptionsPatch

  const provider = computed(() => settings.value.pluginAgent.provider)
  const getDefaultOpenAiOptions = () => cloneOpenAiOptions(
    createDefaultSettings().pluginAgent.openaiOptions,
  )

  function setProvider(selection: PluginAgentProvider | OnlineModelChoice): void {
    switchModel(settings.value.pluginAgent, selection, saveProviderConfig, restoreProviderConfig)
  }

  function updateAgent(updates: AgentUiUpdates): void {
    if ('onlineModelId' in updates) settings.value.pluginAgent.onlineModelId = updates.onlineModelId
    if (updates.apiKey !== undefined) settings.value.pluginAgent.apiKey = updates.apiKey
    if (updates.modelName !== undefined) settings.value.pluginAgent.modelName = updates.modelName
    if (updates.customBaseUrl !== undefined) settings.value.pluginAgent.customBaseUrl = updates.customBaseUrl
    if (updates.openaiOptions !== undefined) {
      settings.value.pluginAgent.openaiOptions = cloneOpenAiOptions(updates.openaiOptions)
    }
    applyOpenAiOptionsPatch(settings.value.pluginAgent.openaiOptions, updates)
  }

  function saveProviderConfig(provider: string): void {
    saveProviderCacheEntry({
      provider,
      cache: providerConfigs.value.pluginAgent,
      buildConfig: (): PluginAgentProviderConfig => ({
        ...snapshotProviderCredentials(settings.value.pluginAgent),
        openaiOptions: cloneOpenAiOptions(settings.value.pluginAgent.openaiOptions),
      }),
    })
  }

  function restoreProviderConfig(provider: string): void {
    restoreProviderCacheEntry({
      provider,
      cache: providerConfigs.value.pluginAgent,
      applyCached: (cached) => {
        applyProviderCredentials(settings.value.pluginAgent, cached)
        if (cached.openaiOptions !== undefined) {
          settings.value.pluginAgent.openaiOptions = cloneOpenAiOptions(cached.openaiOptions)
        }
      },
      resetToDefaults: () => {
        clearProviderCredentials(settings.value.pluginAgent)
        settings.value.pluginAgent.openaiOptions = getDefaultOpenAiOptions()
      },
    })
  }

  return {
    pluginAgentProvider: provider,
    setPluginAgentProvider: setProvider,
    updatePluginAgent: updateAgent,
    savePluginAgentProviderConfig: saveProviderConfig,
    restorePluginAgentProviderConfig: restoreProviderConfig,
  }
}
