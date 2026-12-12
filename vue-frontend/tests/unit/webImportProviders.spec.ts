import { ref } from 'vue'
import { describe, expect, it } from 'vitest'

import { WEB_IMPORT_AGENT_PROVIDERS } from '@/constants'
import {
  createDefaultWebImportProviderConfigs,
  createDefaultWebImportSettings,
  useWebImportSettings,
} from '@/stores/settings/modules/webImport'
import {
  parseWebImportSettingsPayload,
} from '@/stores/webImportSettingsPayload'

describe('web import provider settings', () => {
  it('exposes canonical custom provider in the selector list', () => {
    const providers = WEB_IMPORT_AGENT_PROVIDERS.map(provider => provider.value)

    expect(providers).toContain('openai')
    expect(providers).toContain('siliconflow')
    expect(providers).toContain('deepseek')
    expect(providers).toContain('volcano')
    expect(providers).toContain('gemini')
    expect(providers).toContain('custom')
    expect(providers).toContain('qwen')
  })

  it('uses the current custom provider id when saving settings', () => {
    const settings = ref(createDefaultWebImportSettings())
    const providerConfigs = ref(createDefaultWebImportProviderConfigs())
    const { setAgentProvider } = useWebImportSettings(settings, providerConfigs)

    setAgentProvider('custom')

    expect(settings.value.agent.provider).toBe('custom')
  })

  it('selects the explicit card across suppliers and restores only the local service by provider', () => {
    const settings = ref(createDefaultWebImportSettings())
    const providerConfigs = ref(createDefaultWebImportProviderConfigs())
    const { selectOnlineModel, setAgentProvider, setAgentModelName } = useWebImportSettings(settings, providerConfigs)
    const first = {
      id: '11111111-1111-4111-8111-111111111111',
      connection: { id: 'connection-a', provider: 'openai', baseUrl: 'https://openai.example/v1' },
      modelName: 'gpt-web-import', operation: 'tools' as const, extraBody: {},
    }
    const second = {
      ...first, id: '22222222-2222-4222-8222-222222222222',
      connection: { ...first.connection, id: 'connection-b', baseUrl: 'https://second.example/v1' },
    }
    setAgentProvider('ollama')
    setAgentModelName('offline')
    selectOnlineModel(first)
    selectOnlineModel(second)
    expect(settings.value.agent).toMatchObject({
      onlineModelId: second.id, apiKey: '', modelName: second.modelName, customBaseUrl: second.connection.baseUrl,
    })
    setAgentProvider('ollama')
    expect(settings.value.agent.onlineModelId).toBeUndefined()
    expect(settings.value.agent.modelName).toBe('offline')
    expect(settings.value.agent.customBaseUrl).toBe('')
    selectOnlineModel(first)
    expect(settings.value.agent.onlineModelId).toBe(first.id)
    expect(settings.value.agent.customBaseUrl).toBe(first.connection.baseUrl)
    expect(Object.keys(providerConfigs.value.agent)).toEqual(['ollama'])
  })

  it('accepts only the current web-import payload schema and providers', () => {
    const current = {
      settings: createDefaultWebImportSettings(),
      providerConfigs: createDefaultWebImportProviderConfigs(),
    }
    expect(parseWebImportSettingsPayload(current)).not.toBeNull()

    expect(parseWebImportSettingsPayload({
      ...current,
      removedField: true,
    })).toBeNull()
    expect(parseWebImportSettingsPayload({
      ...current,
      providerConfigs: {
        agent: {
          retired: {
            apiKey: '',
            modelName: 'retired-model',
            customBaseUrl: '',
          },
        },
      },
    })).toBeNull()
  })

  it('uses the same numeric boundaries as the backend without arbitrary size gates', () => {
    const providerConfigs = createDefaultWebImportProviderConfigs()
    const fractional = createDefaultWebImportSettings()
    fractional.download.concurrency = 1.5
    expect(parseWebImportSettingsPayload({
      settings: fractional,
      providerConfigs,
    })).toBeNull()

    const negative = createDefaultWebImportSettings()
    negative.download.retries = -1
    expect(parseWebImportSettingsPayload({
      settings: negative,
      providerConfigs,
    })).toBeNull()

    const fractionalTimeouts = createDefaultWebImportSettings()
    fractionalTimeouts.agent.timeout = 120.5
    fractionalTimeouts.download.timeout = 30.25
    expect(parseWebImportSettingsPayload({
      settings: fractionalTimeouts,
      providerConfigs,
    })).not.toBeNull()

    const largeDimensions = createDefaultWebImportSettings()
    largeDimensions.imagePreprocess.compression.maxWidth = 1_000_000
    largeDimensions.imagePreprocess.compression.maxHeight = 1_000_000
    expect(parseWebImportSettingsPayload({
      settings: largeDimensions,
      providerConfigs,
    })).not.toBeNull()
  })
})
