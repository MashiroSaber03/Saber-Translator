<script setup lang="ts">
import { ref, useId } from 'vue'
import ModelPickerPanel from '../../../vue-frontend/src/components/settings/ModelPickerPanel.vue'
import type { PluginSettingsApi } from '../../../vue-frontend/src/types/browserExtensionSettings'
import type { components } from '../../../vue-frontend/src/api/generated/v2'
import {
  ONLINE_MODELS_DOMAIN, readCatalogChoices, type OnlineModelChoice, type OnlineModelRole,
} from '../../../vue-frontend/src/config/onlineModels'
import { serverBase } from '../api'
import { loadSettings } from '../storage'
import type { Choice } from './SelectControl.vue'

const props = defineProps<{
  api: PluginSettingsApi
  role: OnlineModelRole
  models: OnlineModelChoice[]
  modelId?: string
  localProvider?: string
  localOptions?: Choice[]
}>()
const emit = defineEmits<{ select: [model: OnlineModelChoice]; local: [provider: string] }>()

const id = useId()
const catalog = ref<OnlineModelChoice[]>()
const loading = ref(false)
const error = ref('')

async function refresh() {
  if (loading.value) return
  loading.value = true
  error.value = ''
  try {
    const document = await props.api<components['schemas']['SettingsDocument']>('/settings?domains=' + ONLINE_MODELS_DOMAIN)
    catalog.value = readCatalogChoices(document)
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : '在线模型读取失败'
  } finally {
    loading.value = false
  }
}

async function addOnlineModel() {
  const settings = await loadSettings()
  const url = new URL('/', serverBase(settings))
  url.searchParams.set('addOnlineModel', props.role)
  await chrome.tabs.create({ url: url.href })
}
</script>

<template>
  <div class="field">
    <label :for="id">模型</label>
    <ModelPickerPanel :input-id="id" label="模型" :role="role"
      :models="catalog ?? models" :model-id="modelId"
      :local-provider="localProvider" :local-options="localOptions"
      :loading="loading" :error="error" add-label="在 Saber 添加在线模型"
      @open="refresh" @retry="refresh" @add="addOnlineModel"
      @select="emit('select', $event)" @local="emit('local', String($event))" />
  </div>
</template>
