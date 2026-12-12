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
import { fetchV2ModelCatalog, runV2ConnectionTest } from '@/api/v2/settings'
import { baiduVersionOptions } from '@/config/ocrChoices'
import { getProviderManifest, isLocalAiServiceUrl } from '@/config/aiProviders'
import {
  FIXED_TRANSLATION_SERVICES, ONLINE_MODEL_LABELS, ONLINE_SUPPLIERS,
  acceptedOnlineOperations, connectionSecretFields, defaultOnlineAddress, defaultOnlineModelName, onlineModelOperations,
  onlineModelProvider, onlineModelSupplierLabel, onlineSupplierLabel, supportsOnlineModelRole,
  type OnlineModelChoice, type OnlineModelConnection,
  type OnlineModelOperation, type OnlineModelRole,
} from '@/config/onlineModels'
import { confirmProductAction } from '@/composables/useProductConfirm'
import { useOnlineModelsStore } from '@/stores/onlineModelsStore'
import { sameSettingValue } from '@/utils/providerSettings'
import { createUuid } from '@/utils/uuid'

const props = defineProps<{ model?: OnlineModelChoice; role?: OnlineModelRole }>()
const emit = defineEmits<{ saved: [model: OnlineModelChoice]; close: [] }>()

const store = useOnlineModelsStore()
const modelId = props.model?.id ?? createUuid()
const suppliers = computed(() => ONLINE_SUPPLIERS.filter(
  option => !props.role || supportsOnlineModelRole(option.value, props.role),
))
const draft = ref({
  provider: '',
  providerDisplayName: '',
  modelName: '',
  baseUrl: '',
  secret: {} as Record<string, string>,
  operation: '' as OnlineModelOperation | '',
  extraBody: {} as Record<string, unknown>,
})
const pending = ref<'models' | 'test' | 'save' | ''>('')
const status = ref<{ message: string; success: boolean }>()
const extraBodyEditor = ref<InstanceType<typeof OpenAIExtraBodyEditor>>()
const modelOptions = ref<{ value: string; label: string }[]>([])

const provider = computed(() => draft.value.provider)
function operationsFor(supplier: string) {
  const role = props.role
  return onlineModelOperations(supplier).filter(operation => !role || acceptedOnlineOperations(role).includes(operation))
}
const operationOptions = computed(() => operationsFor(provider.value).map(value => ({
  value, label: ONLINE_MODEL_LABELS[value],
})))
const address = computed(() => draft.value.baseUrl.trim().replace(/\/+$/, ''))
const normalizedAddress = computed(() =>
  address.value === defaultOnlineAddress(provider.value).replace(/\/+$/, '') ? '' : address.value,
)
const fixedTranslation = computed(() => FIXED_TRANSLATION_SERVICES.has(provider.value))
const isBaiduOcr = computed(() => provider.value === 'baidu_ocr')
const isDecision = computed(() => draft.value.operation === 'decision')
const isImageGen = computed(() => draft.value.operation === 'textToImage' || draft.value.operation === 'imageToImage')
const canSetAddress = computed(() => !!provider.value && !fixedTranslation.value && !isBaiduOcr.value)
const canFetch = computed(() => isDecision.value || !!getProviderManifest(provider.value)?.capabilities.includes('modelFetch'))
const hasExtraBody = computed(() => ['vision', 'text', 'tools'].includes(draft.value.operation))
const secretFields = computed(() => connectionSecretFields(provider.value))

async function initialize(force = false) {
  await store.load(force)
  if (!store.loaded || provider.value) return
  if (props.model) {
    draft.value = {
      provider: props.model.connection.provider,
      providerDisplayName: onlineModelSupplierLabel(props.model),
      modelName: props.model.modelName,
      ...connectionFields(props.model.connection.provider, props.model.connection),
      operation: props.model.operation,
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
  const operations = operationsFor(id)
  draft.value = {
    provider: id,
    providerDisplayName: onlineSupplierLabel(id),
    ...connectionFields(id, store.catalog.providerDefaults[id]),
    modelName: defaultOnlineModelName(id),
    operation: operations.length === 1 ? operations[0]! : '',
    extraBody: {},
  }
}

function credentials(fields: Record<string, string>) {
  return Object.fromEntries(secretFields.value.map(({ key }) => [key, fields[key]?.trim() ?? '']))
}

// Saving the catalog can succeed before the browser credential is ready.
// Retrying the same draft must keep both identities.
const draftCredential = computed(() => ({
  connection: { id: createUuid(), provider: provider.value, baseUrl: normalizedAddress.value },
  fields: credentials(draft.value.secret),
}))

const diagnostic = computed(() => {
  if (!provider.value || !draft.value.operation || (!fixedTranslation.value && !draft.value.modelName.trim())) return
  return {
    provider: provider.value,
    operation: draft.value.operation,
    model: draft.value.modelName.trim(),
    baseUrl: normalizedAddress.value || undefined,
    secret: credentials(draft.value.secret),
    extraBody: hasExtraBody.value ? draft.value.extraBody : undefined,
  }
})

watch(diagnostic, () => { status.value = undefined })

watch(
  () => [provider.value, draft.value.operation, draft.value.baseUrl, ...Object.values(draft.value.secret)],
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
      domain: isDecision.value ? 'font_matching' : isImageGen.value ? 'insight_image_gen' : undefined,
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
    const tested = await runV2ConnectionTest('online_model', request)
    status.value = {
      success: tested.success,
      message: tested.message || (tested.success ? '测试通过' : '测试失败'),
    }
  })
}

const canSave = computed(() => !pending.value && !!diagnostic.value && extraBodyEditor.value?.isValid !== false)

function save() {
  const operation = draft.value.operation
  if (!operation) return
  void run('save', async () => {
    const { fields, connection: newConnection } = draftCredential.value
    if (!isLocalAiServiceUrl(address.value) && Object.values(fields).some(value => !value)) {
      throw new Error('请填写此连接的凭据')
    }
    const catalog = store.catalog
    const current = props.model?.connection ?? catalog.providerDefaults[provider.value]
    // Existing cards and running jobs can still refer to the saved credential.
    const reuseCredential = current && normalizedAddress.value === current.baseUrl
      && sameSettingValue(credentials(store.secret(current.id)), fields)
    const connection = reuseCredential ? current : newConnection
    const displayName = draft.value.providerDisplayName.trim()
    const model: OnlineModelChoice = {
      id: modelId,
      connection,
      modelName: draft.value.modelName.trim(),
      operation,
      extraBody: hasExtraBody.value ? draft.value.extraBody : {},
    }
    if (displayName && displayName !== onlineSupplierLabel(provider.value)) {
      model.providerDisplayName = displayName
    }
    await store.save({
      providerDefaults: props.model ? catalog.providerDefaults : {
        ...catalog.providerDefaults, [provider.value]: connection,
      },
      models: catalog.models.some(row => row.id === modelId)
        ? catalog.models.map(row => row.id === modelId ? model : row)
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
      <UiFormGrid class="online-model-editor__field">
        <UiField variant="settings" label="供应商" control-id="online-model-supplier">
          <UiSelect
            id="online-model-supplier" :model-value="provider" :options="suppliers"
            :disabled="!!pending || !!model" @change="setProvider"
          />
        </UiField>
        <UiField variant="settings" label="供应商显示名称" control-id="online-model-provider-display-name">
          <UiInput
            id="online-model-provider-display-name" v-model="draft.providerDisplayName"
            :placeholder="onlineSupplierLabel(provider)" :disabled="!!pending"
          />
        </UiField>
      </UiFormGrid>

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

      <UiField class="online-model-editor__field" variant="settings" label="调用能力" control-id="online-model-operation">
        <UiSelect
          id="online-model-operation" v-model="draft.operation" :options="operationOptions"
          placeholder="选择一种调用能力" :disabled="!!pending || !!model || operationOptions.length === 1"
        />
      </UiField>
      <UiField v-if="!fixedTranslation" class="online-model-editor__field" variant="settings" label="模型" control-id="online-model-name">
        <UiSelect
          v-if="isBaiduOcr" id="online-model-name" v-model="draft.modelName" :options="baiduVersionOptions"
          :disabled="!!pending"
        />
        <UiModelPicker
          v-else v-model="draft.modelName" input-id="online-model-name" :options="modelOptions"
          placeholder="输入模型名称"
          :show-fetch="canFetch" :fetching="pending === 'models'" :disabled="!!pending" @fetch="fetchModels"
        />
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
        <UiButton
          variant="secondary" type="button" :disabled="!canSave"
          :title="isImageGen ? '实际生成一张测试图片，可能产生调用费用' : undefined"
          @click="testConnection"
        >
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

.online-model-editor summary {
  cursor: pointer;
}
</style>
