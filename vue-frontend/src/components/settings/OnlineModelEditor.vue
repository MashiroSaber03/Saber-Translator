<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import BaseModal from '@/components/common/BaseModal.vue'
import OpenAIExtraBodyEditor from '@/components/common/OpenAIExtraBodyEditor.vue'
import ProductActionRow from '@/components/product/ProductActionRow.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiField from '@/components/ui/UiField.vue'
import UiFormGrid from '@/components/ui/UiFormGrid.vue'
import UiInput from '@/components/ui/UiInput.vue'
import UiModelPicker from '@/components/ui/UiModelPicker.vue'
import UiPasswordField from '@/components/ui/UiPasswordField.vue'
import UiSelect from '@/components/ui/UiSelect.vue'
import { fetchV2ModelCatalog, runV2ConnectionTest, type V2DiagnosticRequest } from '@/api/v2/settings'
import { getProviderManifest, isLocalAiServiceUrl } from '@/config/aiProviders'
import {
  FIXED_TRANSLATION_SERVICES, ONLINE_MODEL_LABELS, ONLINE_SUPPLIERS,
  connectionSecretFields, defaultOnlineAddress, onlineModelProvider, onlineModelTags,
  requiredOnlineModelTags, supportsOnlineModelRole, type OnlineModelChoice, type OnlineModelConnection, type OnlineModelRole,
  type OnlineModelTag,
} from '@/config/onlineModels'
import { confirmProductAction } from '@/composables/useProductConfirm'
import { useOnlineModelsStore } from '@/stores/onlineModelsStore'
import { sameSettingValue } from '@/utils/providerSettings'
import { createUuid } from '@/utils/uuid'

const props = defineProps<{ model?: OnlineModelChoice; role?: OnlineModelRole }>()
const emit = defineEmits<{ saved: [model: OnlineModelChoice]; close: [] }>()

const store = useOnlineModelsStore()
const suppliers = computed(() => ONLINE_SUPPLIERS.filter(
  option => !props.role || supportsOnlineModelRole(option.value, props.role),
))
const requiredTags = computed(() => props.role ? requiredOnlineModelTags(props.role) : [])
const draft = ref({
  provider: '',
  modelName: '',
  baseUrl: '',
  secret: {} as Record<string, string>,
  tags: [] as OnlineModelTag[],
  extraBody: {} as Record<string, unknown>,
})
const pending = ref<'models' | 'test' | 'save' | ''>('')
const status = ref<{ message: string; success: boolean }>()
const extraBodyEditor = ref<InstanceType<typeof OpenAIExtraBodyEditor>>()
const modelOptions = ref<{ value: string; label: string }[]>([])

const provider = computed(() => draft.value.provider)
const supportedTags = computed(() => onlineModelTags(provider.value))
const address = computed(() => draft.value.baseUrl.trim().replace(/\/+$/, ''))
const normalizedAddress = computed(() =>
  address.value === defaultOnlineAddress(provider.value).replace(/\/+$/, '') ? '' : address.value,
)
const fixedTranslation = computed(() => FIXED_TRANSLATION_SERVICES.has(provider.value))
const isBaiduOcr = computed(() => provider.value === 'baidu_ocr')
const isDecision = computed(() => supportedTags.value.includes('decision'))
const canSetAddress = computed(() => !!provider.value && !fixedTranslation.value && !isBaiduOcr.value)
const canFetch = computed(() => isDecision.value || !!getProviderManifest(provider.value)?.capabilities.includes('modelFetch'))
const hasExtraBody = computed(() => canSetAddress.value
  && draft.value.tags.some(tag => tag === 'vision' || tag === 'text'))
const secretFields = computed(() => connectionSecretFields(provider.value))
const ocrVariants = [
  { value: 'standard', label: '标准版' },
  { value: 'high_precision', label: '高精度版' },
]

async function initialize(force = false) {
  await store.load(force)
  if (!store.loaded || provider.value) return
  if (props.model) {
    draft.value = {
      provider: props.model.connection.provider,
      modelName: props.model.modelName,
      ...connectionFields(props.model.connection.provider, props.model.connection),
      tags: [...props.model.tags],
      extraBody: { ...props.model.extraBody },
    }
    return
  }
  const choices = suppliers.value
  const reused = choices.find(option => store.catalog.providerDefaults[option.value])
  const initial = reused ?? choices.find(option => option.value === 'siliconflow') ?? choices[0]
  if (initial) setProvider(initial.value)
}

onMounted(() => void initialize())

function connectionFields(provider: string, connection?: OnlineModelConnection) {
  return {
    baseUrl: connection?.baseUrl || defaultOnlineAddress(provider),
    secret: connection ? store.secret(connection.id) : {},
  }
}

function setProvider(value: string | number) {
  const id = String(value)
  const tags = onlineModelTags(id)
  draft.value = {
    provider: id,
    ...connectionFields(id, store.catalog.providerDefaults[id]),
    modelName: id === 'baidu_ocr' ? 'standard' : '',
    tags: requiredTags.value.length ? [...requiredTags.value] : tags.length === 1 ? tags : [],
    extraBody: {},
  }
}

function tagLocked(tag: OnlineModelTag) {
  return requiredTags.value.includes(tag) || (tag === 'text' && draft.value.tags.includes('tools'))
}

function toggleTag(tag: OnlineModelTag) {
  const tags = draft.value.tags
  draft.value.tags = tags.includes(tag) ? tags.filter(value => value !== tag) : [...tags, tag]
  if (tag === 'tools' && draft.value.tags.includes('tools') && !draft.value.tags.includes('text')) {
    draft.value.tags.unshift('text')
  }
}

function credentials(fields: Record<string, string>) {
  return Object.fromEntries(secretFields.value.map(({ key }) => [key, fields[key]?.trim() ?? '']))
}

const diagnostic = computed<[string, V2DiagnosticRequest] | undefined>(() => {
  if (!provider.value) return undefined
  const selected = provider.value
  const body: V2DiagnosticRequest = {
    provider: onlineModelProvider(selected),
    model: draft.value.modelName.trim() || undefined,
    baseUrl: normalizedAddress.value || undefined,
    secret: credentials(draft.value.secret),
  }
  if (isDecision.value) return ['font_matching', { ...body, domain: 'font_matching' }]
  if (isBaiduOcr.value) return ['baidu_ocr', { secret: body.secret }]
  if (selected === 'baidu_translate' || selected === 'youdao_translate') {
    const { api_key: key = '', app_secret: secret = '' } = body.secret ?? {}
    return [selected, { secret: selected === 'baidu_translate'
      ? { app_id: key, app_key: secret } : { app_key: key, app_secret: secret } }]
  }
  if (selected === 'caiyun') return ['ai_translate', body]
  if (draft.value.tags.includes('embedding')) return ['embedding', body]
  if (draft.value.tags.includes('rerank')) return ['reranker', body]
  const apis = getProviderManifest(selected)?.capabilities ?? []
  if (draft.value.tags.includes('vision')) {
    if (apis.includes('vlm')) return ['vlm', body]
    if (apis.includes('visionOcr')) return ['ai_vision_ocr', { ...body, secret: { ai_vision_api_key: body.secret?.api_key ?? '' } }]
  }
  if (draft.value.tags.includes('text')) return apis.includes('chat') ? ['llm', body] : ['ai_translate', body]
  return undefined
})

watch(diagnostic, () => { status.value = undefined })

watch(
  () => [provider.value, draft.value.baseUrl, ...Object.values(draft.value.secret)],
  () => { modelOptions.value = [] },
)

async function run(action: 'models' | 'test' | 'save', operation: () => Promise<void>) {
  pending.value = action
  status.value = undefined
  try {
    await operation()
  } catch (error) {
    status.value = { success: false, message: error instanceof Error ? error.message : '操作失败' }
  } finally {
    pending.value = ''
  }
}

function fetchModels() {
  void run('models', async () => {
    const response = await fetchV2ModelCatalog({
      provider: onlineModelProvider(provider.value),
      domain: isDecision.value ? 'font_matching' : undefined,
      baseUrl: normalizedAddress.value || undefined,
      secret: credentials(draft.value.secret),
    })
    modelOptions.value = response.models.map(model => ({ value: model.id, label: model.name }))
  })
}

function testConnection() {
  const request = diagnostic.value
  if (!request) return
  void run('test', async () => {
    const tested = await runV2ConnectionTest(...request)
    status.value = {
      success: tested.success,
      message: tested.message || (tested.success ? '测试通过' : '测试失败'),
    }
  })
}

const canSave = computed(() => !pending.value && !!provider.value
  && (fixedTranslation.value || !!draft.value.modelName.trim())
  && draft.value.tags.length > 0
  && extraBodyEditor.value?.isValid !== false)

function save() {
  void run('save', async () => {
    const fields = credentials(draft.value.secret)
    if (!isLocalAiServiceUrl(address.value) && Object.values(fields).some(value => !value)) {
      throw new Error('请填写此连接的凭据')
    }
    const catalog = store.catalog
    const current = props.model?.connection ?? catalog.providerDefaults[provider.value]
    // Existing cards and running jobs can still refer to the saved credential.
    const reuseCredential = current && normalizedAddress.value === current.baseUrl
      && sameSettingValue(credentials(store.secret(current.id)), fields)
    const connection = reuseCredential ? current : {
      id: createUuid(), provider: provider.value, baseUrl: normalizedAddress.value,
    }
    const model: OnlineModelChoice = {
      id: props.model?.id ?? createUuid(),
      connection,
      modelName: draft.value.modelName.trim(),
      tags: [...draft.value.tags],
      extraBody: hasExtraBody.value ? draft.value.extraBody : {},
    }
    await store.save({
      providerDefaults: props.model ? catalog.providerDefaults : {
        ...catalog.providerDefaults, [provider.value]: connection,
      },
      models: props.model
        ? catalog.models.map(row => row.id === model.id ? model : row)
        : [...catalog.models, model],
    }, reuseCredential ? undefined : { id: connection.id, secret: fields })
    emit('saved', model)
  })
}

async function remove() {
  if (!await confirmProductAction({
    title: '删除模型',
    message: '删除后，使用此模型的功能需要重新选择模型。',
    confirmText: '删除',
    tone: 'danger',
  })) return
  await run('save', async () => {
    await store.save({ ...store.catalog, models: store.catalog.models.filter(row => row.id !== props.model?.id) })
    emit('close')
  })
}
</script>

<template>
  <BaseModal
    :model-value="true"
    :title="model ? '编辑模型' : '添加在线模型'"
    width="min(560px, 94vw)"
    :show-close-button="!pending"
    :close-on-esc="!pending"
    :close-on-overlay="!pending"
    @close="emit('close')"
  >
    <ProductStatusBanner v-if="!store.loaded && store.error" tone="danger" role="alert">
      {{ store.error }}
      <UiButton variant="link" type="button" @click="initialize(true)">重试</UiButton>
    </ProductStatusBanner>
    <p v-else-if="!provider">正在加载在线模型…</p>
    <div v-else class="online-model-editor">
      <UiField class="online-model-editor__field" variant="settings" label="供应商" control-id="online-model-supplier">
        <UiSelect
          id="online-model-supplier" :model-value="provider" :options="suppliers"
          :disabled="!!pending || !!model" @change="setProvider"
        />
      </UiField>

      <UiFormGrid class="online-model-editor__field">
        <UiField v-if="canSetAddress" variant="settings" label="服务地址" control-id="online-model-address">
          <UiInput
            id="online-model-address" v-model="draft.baseUrl"
            placeholder="https://example.com/v1" :disabled="!!pending"
          />
        </UiField>
        <UiField
          v-for="field in secretFields" :key="field.key" variant="settings" :label="field.label"
          :control-id="'online-model-' + field.key"
        >
          <UiPasswordField
            :input-id="'online-model-' + field.key"
            v-model="draft.secret[field.key]" :disabled="!!pending"
          />
        </UiField>
      </UiFormGrid>

      <UiField v-if="!fixedTranslation" class="online-model-editor__field" variant="settings" label="模型" control-id="online-model-name">
        <UiSelect
          v-if="isBaiduOcr" id="online-model-name" v-model="draft.modelName" :options="ocrVariants"
          :disabled="!!pending"
        />
        <UiModelPicker
          v-else v-model="draft.modelName" input-id="online-model-name" :options="modelOptions"
          placeholder="输入模型名称"
          :show-fetch="canFetch" :fetching="pending === 'models'" :disabled="!!pending" @fetch="fetchModels"
        />
      </UiField>
      <UiField class="online-model-editor__field" variant="settings" label="能力标签">
        <div class="online-model-editor__tags">
          <UiButton
            v-for="tag in supportedTags" :key="tag" type="button" size="sm"
            class="online-model-editor__tag" variant="secondary"
            :aria-pressed="draft.tags.includes(tag)" :disabled="!!pending || tagLocked(tag)" @click="toggleTag(tag)"
          >
            {{ ONLINE_MODEL_LABELS[tag] }}
          </UiButton>
        </div>
      </UiField>
      <details v-if="hasExtraBody">
        <summary>附加请求字段</summary>
        <OpenAIExtraBodyEditor
          ref="extraBodyEditor" :label="''" :hint="''" :model-value="draft.extraBody"
          :rows="4" :disabled="!!pending" @update:model-value="draft.extraBody = $event ?? {}"
        />
      </details>
      <ProductStatusBanner v-if="status" :tone="status.success ? 'success' : 'danger'" role="status">
        {{ status.message }}
      </ProductStatusBanner>
    </div>
    <template #footer>
      <ProductActionRow variant="dialog">
        <UiButton
          v-if="model" variant="plain-danger" type="button"
          :disabled="!!pending" @click="remove"
        >
          删除
        </UiButton>
        <UiButton v-if="diagnostic" variant="secondary" type="button" :disabled="!!pending" @click="testConnection">
          {{ pending === 'test' ? '测试中…' : '测试' }}
        </UiButton>
        <UiButton variant="secondary" type="button" :disabled="!!pending" @click="emit('close')">取消</UiButton>
        <UiButton variant="primary" type="button" :disabled="!canSave" @click="save">
          {{ pending === 'save' ? '保存中…' : model ? '保存' : '添加' }}
        </UiButton>
      </ProductActionRow>
    </template>
  </BaseModal>
</template>

<style scoped>
.online-model-editor {
  display: grid;
  gap: 14px;
}

.online-model-editor .online-model-editor__field {
  margin-bottom: 0;
}

.online-model-editor__tag[aria-pressed='true'] {
  --ui-button-secondary-background: var(--color-focus-brand-soft);
  --ui-button-secondary-color: var(--color-text-brand);
  --ui-button-secondary-border: 1px solid var(--color-border-brand);
  --ui-button-secondary-hover-background: var(--color-focus-brand-soft);
  --ui-button-secondary-hover-border-color: var(--color-border-brand);
  --ui-button-disabled-background: var(--color-focus-brand-soft);
  --ui-button-disabled-color: var(--color-text-brand);
  --ui-button-disabled-border: 1px solid var(--color-border-brand);
}

.online-model-editor__tags {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.online-model-editor summary {
  cursor: pointer;
}
</style>
