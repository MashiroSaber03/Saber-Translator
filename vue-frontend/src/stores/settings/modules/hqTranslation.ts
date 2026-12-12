import { computed, type Ref } from 'vue'
import type { OnlineModelChoice } from '@/config/onlineModels'
import type {
  TranslationSettings,
  HqTranslationSettings,
  HqTranslationProvider
} from '@/types/settings'
import {
  applyOpenAiOptionsPatch,
  cloneOpenAiOptions,
  omitOpenAiOptionsPatchFields,
  type OpenAiOptionsPatch,
} from '@/utils/openaiOptions'
import type { ProviderConfigsCache, HqTranslationProviderConfig } from '../types'
import {
  applyProviderCredentials,
  clearProviderCredentials,
  restoreProviderCacheEntry,
  saveProviderCacheEntry,
  snapshotProviderCredentials,
  switchModel,
} from '../providerConfigCache'
import { createDefaultSettings } from '../defaults'

export function useHqTranslationSettings(
  settings: Ref<TranslationSettings>,
  providerConfigs: Ref<ProviderConfigsCache>,
) {
  type HqTranslationUiUpdates = Partial<Omit<HqTranslationSettings, 'provider'>>
    & OpenAiOptionsPatch
  const hqProvider = computed(() => settings.value.hqTranslation.provider)
  const defaultHqTranslation = createDefaultSettings().hqTranslation

  function setHqProvider(selection: HqTranslationProvider | OnlineModelChoice): void {
    switchModel(settings.value.hqTranslation, selection, saveHqProviderConfig, restoreHqProviderConfig)
  }

  function updateHqTranslation(updates: HqTranslationUiUpdates): void {
    Object.assign(settings.value.hqTranslation, omitOpenAiOptionsPatchFields(updates))
    applyOpenAiOptionsPatch(settings.value.hqTranslation.openaiOptions, updates)
  }

  function setHqUseStream(useStream: boolean): void {
    settings.value.hqTranslation.openaiOptions.execution.useStream = useStream
  }

  function setHqForceJsonOutput(forceJsonOutput: boolean): void {
    settings.value.hqTranslation.openaiOptions.request.forceJsonOutput = forceJsonOutput
  }

  function saveHqProviderConfig(provider: string): void {
    saveProviderCacheEntry({
      provider,
      cache: providerConfigs.value.hqTranslation,
      buildConfig: (): HqTranslationProviderConfig => ({
        ...snapshotProviderCredentials(settings.value.hqTranslation),
        batchSize: settings.value.hqTranslation.batchSize,
        openaiOptions: cloneOpenAiOptions(settings.value.hqTranslation.openaiOptions),
        prompt: settings.value.hqTranslation.prompt
      }),
    })
  }

  function restoreHqProviderConfig(provider: string): void {
    restoreProviderCacheEntry({
      provider,
      cache: providerConfigs.value.hqTranslation,
      applyCached: (cached) => {
        applyProviderCredentials(settings.value.hqTranslation, cached)
        if (cached.batchSize !== undefined) settings.value.hqTranslation.batchSize = cached.batchSize
        if (cached.openaiOptions !== undefined) {
          settings.value.hqTranslation.openaiOptions = cloneOpenAiOptions(cached.openaiOptions)
        }
        if (cached.prompt !== undefined) settings.value.hqTranslation.prompt = cached.prompt
      },
      resetToDefaults: () => {
        clearProviderCredentials(settings.value.hqTranslation)
        settings.value.hqTranslation.openaiOptions = cloneOpenAiOptions(
          defaultHqTranslation.openaiOptions,
        )
        settings.value.hqTranslation.batchSize = defaultHqTranslation.batchSize
        settings.value.hqTranslation.prompt = defaultHqTranslation.prompt
      },
    })
  }

  return {
    hqProvider,
    setHqProvider,
    updateHqTranslation,
    setHqUseStream,
    setHqForceJsonOutput,
    saveHqProviderConfig,
    restoreHqProviderConfig
  }
}
