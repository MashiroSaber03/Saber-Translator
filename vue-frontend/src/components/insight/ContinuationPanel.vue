<template>
  <div class="continuation-workbench" @keydown.esc="mobilePane = undefined">
    <header class="continuation-workbench__toolbar">
      <ProductSegmentedTabs
        class="continuation-workbench__stages"
        :active-tab="mode"
        :tabs="stageTabs"
        aria-label="续写阶段"
        @select="goToMode($event as WorkspaceMode)"
      />
      <div class="continuation-workbench__tools continuation-workbench__mobile-toolbar">
        <UiButton
          variant="ghost"
          size="sm"
          :aria-expanded="mobilePane === 'pages'"
          @click="toggleMobilePane('pages')"
        >
          <UiIcon name="list" :size="16" />页面
        </UiButton>
        <UiButton
          variant="ghost"
          size="sm"
          :aria-expanded="mobilePane === 'inspector'"
          @click="toggleMobilePane('inspector')"
        >
          <UiIcon name="settings" :size="16" />详情
        </UiButton>
      </div>
      <div class="continuation-workbench__tools continuation-workbench__references">
        <ContinuationReferencePicker
          v-model="state.initialReferenceTokens.value"
          :book-id="bookId"
          :max-count="state.styleRefPages.value"
          :disabled="workInProgress || isSavingDraft || !state.isDataReady.value"
          @error="state.showMessage($event, 'error')"
        />
        <UiButton
          variant="ghost"
          size="sm"
          aria-label="角色档案"
          title="角色档案"
          :disabled="!state.isDataReady.value"
          @click="openCharacterProfiles"
        >
          <UiIcon name="users" :size="16" />
          <span class="continuation-workbench__tool-label">角色档案</span>
        </UiButton>
      </div>
      <div class="continuation-workbench__tools continuation-workbench__actions">
        <span
          v-if="state.isDataReady.value"
          class="continuation-workbench__save-state"
          :data-dirty="draftNeedsSave && !isSavingDraft"
          role="status"
        >
          <UiIcon :name="isSavingDraft ? 'clock' : (draftNeedsSave ? 'circle' : 'check')" :size="14" />
          {{ isSavingDraft ? '保存中' : (draftNeedsSave ? '待保存' : '已保存') }}
        </span>
        <UiButton
          variant="secondary"
          size="sm"
          aria-label="保存草稿"
          title="保存草稿"
          :disabled="isOpening || isSavingDraft"
          @click="saveDraftFromButton"
        >
          <UiIcon name="save" :size="15" />
          <span class="continuation-workbench__tool-label">保存草稿</span>
        </UiButton>
        <UiButton
          v-if="mode === 'story'"
          variant="secondary"
          size="sm"
          :disabled="!canProceedToScript || workInProgress || isSavingDraft"
          @click="handleGenerateScript"
        >
          {{ isGeneratingScript ? '生成中…' : (state.chapterScript.value ? '重写续写方案' : '生成续写方案') }}
        </UiButton>
        <UiButton
          v-if="mode === 'story'"
          variant="primary"
          size="sm"
          :disabled="!canProceedToScript || workInProgress || isSavingDraft"
          @click="handleGenerateChapter"
        >
          <UiIcon name="sparkles" :size="16" />
          {{ isGeneratingChapter ? '整话处理中…' : (episodeComplete ? '审片并修整' : (generatedPages.length ? '补齐本话' : '一键生成整话')) }}
        </UiButton>
        <UiButton
          v-else-if="mode === 'storyboard' && canPlanPages"
          variant="primary"
          size="sm"
          :disabled="workInProgress || isSavingDraft"
          @click="handleGeneratePageDetails"
        >
          <UiIcon name="sparkles" :size="16" />
          {{ state.pages.value.length ? '补齐或更新分镜' : '生成逐页分镜' }}
        </UiButton>
        <UiButton
          v-else-if="mode === 'storyboard' && pendingCount"
          variant="primary"
          size="sm"
          :disabled="!canProceedToImages || workInProgress || isSavingDraft"
          @click="handleBatchGenerate"
        >
          <UiIcon name="sparkles" :size="16" />生成剩余 {{ pendingCount }} 页
        </UiButton>
      </div>
    </header>

    <ProductThreePaneWorkspace
      class="continuation-workbench__panes"
      as="main"
      aria-label="漫画续写工作台"
      left-width="clamp(210px, 17.5vw, 270px)"
      right-width="clamp(296px, 26vw, 386px)"
      mobile-mode="drawer"
      :left-mobile-visible="mobilePane === 'pages'"
      :right-mobile-visible="mobilePane === 'inspector'"
    >
      <template #left>
        <ContinuationPageList
          :pages="visibleStagePages"
          :selected="activePage?.page_number"
          :mode="mode"
          :total-pages="state.pageCount.value"
          :drawer-open="mobilePane === 'pages'"
          :loading="isOpening"
          @select="selectPage"
          @close="mobilePane = undefined"
        />
      </template>

      <div v-if="workflowMessage || backgroundJob" class="continuation-workbench__status">
        <div v-if="backgroundJob || imageGen.isGenerating.value" class="continuation-workbench__job">
          <span role="status">{{ chapterJobLabel || workflowMessage || '续写任务运行中' }}</span>
          <UiProgressBar
            v-if="imageGen.isGenerating.value || ['images', 'chapter', 'review', 'repair'].includes(String(backgroundJob?.target.continuationAction))"
            class="continuation-workbench__job-progress"
            :value="imageProgress"
            label="续写任务进度"
          />
          <UiButton variant="link" size="sm" @click="taskCenterStore.open({ bookId })">查看任务</UiButton>
        </div>
        <ProductStatusBanner v-else :tone="workflowMessageTone" aria-live="polite">
          {{ workflowMessage }}
        </ProductStatusBanner>
      </div>

      <div v-if="mode === 'storyboard' && referenceReadiness.total" class="continuation-workbench__reference-status">
        <span title="本章分镜中已有造型参考的角色">全章角色参考 {{ referenceReadiness.ready }}/{{ referenceReadiness.total }}</span>
        <UiButton
          v-if="referenceReadiness.canFind"
          variant="link"
          size="sm"
          :disabled="workInProgress || isSavingDraft"
          @click="handleFindReferences"
        >
          按场景查找原作参考
        </UiButton>
        <UiButton
          v-else-if="referenceReadiness.ready < referenceReadiness.total"
          variant="link"
          size="sm"
          :disabled="workInProgress || isSavingDraft"
          @click="openCharacterProfiles"
        >
          补全角色档案
        </UiButton>
      </div>
      <div v-if="mode === 'storyboard' && canProofDraw" class="continuation-workbench__reference-status">
        <UiButton variant="link" size="sm" :disabled="workInProgress || isSavingDraft" @click="handleProofDraw">
          试画对白最多的 {{ proofPages.length }} 页
        </UiButton>
      </div>

      <ProductEmptyState v-if="isOpening" class="continuation-workbench__loading" title="正在打开续写草稿" />
      <section v-else-if="mode === 'story'" class="continuation-workbench__script" aria-label="章节脚本">
        <div class="continuation-workbench__section-bar">
          <h2>第 {{ state.episode.value }} 话脚本</h2>
          <UiButton
            v-if="state.chapterScript.value"
            variant="secondary"
            size="sm"
            :disabled="workInProgress"
            @click="openAlternatives"
          >
            备选脚本<span v-if="state.scriptAlternatives.value.length">（{{ state.scriptAlternatives.value.length }}）</span>
          </UiButton>
        </div>
        <div class="continuation-workbench__script-body">
          <ProductStatusBanner v-if="missingAnalysisLabels.length" tone="info">
            <div class="continuation-workbench__preparation">
              <div>
                <strong>先准备原作资料</strong>
                <p>还需完成{{ missingAnalysisLabels.join('、') }}。填写的续写想法可留在此浏览器，补齐后回来继续。</p>
              </div>
              <UiButton
                variant="secondary"
                size="sm"
                @click="emit('prepare-analysis', onlyTimelineMissing ? 'timeline' : 'overview')"
              >
                {{ onlyTimelineMissing ? '去生成时间线' : '去漫画分析' }}
              </UiButton>
            </div>
          </ProductStatusBanner>
          <UiField class="continuation-workbench__field" variant="settings" label="续写想法" control-id="continuationDirection">
            <UiTextarea
              id="continuationDirection"
              v-model="state.continuationDirection.value"
              :disabled="isSavingDraft || workInProgress"
              :rows="state.chapterScript.value ? 3 : 6"
              variant="panel"
              placeholder="可以留空，按已有结尾自动续写。也可以写下你希望发生的情节。"
            />
          </UiField>
          <UiField
            v-if="state.chapterScript.value"
            class="continuation-workbench__field"
            variant="settings"
            label="脚本正文"
            control-id="continuation-script"
          >
            <template #label-actions>
              <UiButton
                v-if="scriptDirty"
                variant="link"
                size="sm"
                :disabled="isSavingDraft || workInProgress"
                @click="handleResetScript"
              >
                恢复已保存
              </UiButton>
            </template>
            <UiTextarea
              id="continuation-script"
              class="continuation-workbench__script-text"
              :model-value="state.chapterScript.value.script_text"
              :disabled="isSavingDraft || workInProgress"
              rows="19"
              variant="panel"
              @update:model-value="handleScriptUpdate"
            />
          </UiField>
          <p v-else class="continuation-workbench__script-next">一键生成整话会自动出图、审片，并重绘有明显问题的页。</p>
        </div>
      </section>
      <ContinuationCanvas
        v-else
        v-model:overview="showOverview"
        v-model:region="redrawRegion"
        :selecting-region="selectingRegion"
        :pages="visibleStagePages"
        :page="activePage"
        :candidate="candidateVersion"
        :can-adopt="!workInProgress && !isSavingDraft"
        :storyboard="mode === 'storyboard'"
        :image-size="state.imageSize.value"
        :can-edit-composition="!workInProgress && !isSavingDraft"
        @select="selectPage"
        @adopt="activePage && handleActivateImage(activePage.page_number, $event)"
        @close-compare="selectVersion()"
        @panels-change="activePage && handlePanelsChange(activePage.page_number, $event, activePage.reading_order ?? 'rtl')"
      >
        <template #empty-actions>
          <UiButton
            v-if="mode === 'storyboard' && activePage && canDrawPage(activePage)"
            class="continuation-workbench__mobile-button"
            variant="primary"
            size="sm"
            :disabled="workInProgress || isSavingDraft"
            @click="handleRegenerateImage(activePage.page_number)"
          >
            绘制本页
          </UiButton>
        </template>
      </ContinuationCanvas>

      <template #right>
        <div class="continuation-workbench__inspector">
          <div class="continuation-workbench__section-bar">
            <h2 v-if="mode === 'story'">章节设置</h2>
            <h2 v-else-if="mode === 'delivery'">排字与导出</h2>
            <h2 v-else>页面编辑</h2>
            <span
              v-if="mode === 'storyboard' && activePage"
              class="continuation-workbench__page-status"
              :data-tone="pageStatus(activePage).tone"
            >{{ pageStatus(activePage).label }}</span>
            <UiIconButton
              class="continuation-workbench__mobile-button"
              label="关闭详情"
              variant="plain"
              size="sm"
              @click="mobilePane = undefined"
            >
              <UiIcon name="x" :size="17" />
            </UiIconButton>
          </div>
          <ProductSegmentedTabs
            v-if="mode === 'storyboard' && activePage"
            v-model:active-tab="inspectorTab"
            class="continuation-workbench__inspector-tabs"
            :tabs="inspectorTabs"
            appearance="underline"
            aria-label="本页编辑"
          />
          <div
            v-if="!isOpening"
            :key="mode"
            class="continuation-workbench__inspector-content"
          >
            <template v-if="mode === 'story'">
              <div class="continuation-workbench__number-fields">
                <UiField class="continuation-workbench__field" variant="settings" label="续写页数" control-id="continuationPageCount">
                  <UiNumberField
                    v-model="state.pageCount.value"
                    input-id="continuationPageCount"
                    :disabled="isSavingDraft || workInProgress"
                    :min="1"
                  />
                </UiField>
                <UiField class="continuation-workbench__field" variant="settings" label="画风参考数量" control-id="continuationRefCount">
                  <UiNumberField
                    v-model="state.styleRefPages.value"
                    input-id="continuationRefCount"
                    :disabled="isSavingDraft || workInProgress"
                    :min="1"
                  />
                </UiField>
              </div>
              <section class="continuation-workbench__source" aria-label="原作承接">
                <ProductSectionHeader title="原作承接" :heading-level="3" size="sm" />
                <figure v-if="sourcePage">
                  <img :src="sourcePage.path" :alt="sourcePage.label">
                  <figcaption>{{ sourcePage.label }}</figcaption>
                </figure>
                <p v-if="state.episode.value > 1">剧情接续第 {{ state.episode.value - 1 }} 话已采用的结尾。</p>
                <ContinuationReferencePicker
                  v-model:source-page="state.sourcePage.value"
                  :book-id="bookId"
                  :max-count="1"
                  source-only
                  :disabled="workInProgress || isSavingDraft || !state.isDataReady.value"
                  @error="state.showMessage($event, 'error')"
                />
                <UiButton
                  v-if="canTypeset && state.episode.value > 1"
                  variant="link"
                  size="sm"
                  :disabled="workInProgress || isOpeningTypesetting"
                  @click="handleOpenTypesetting(state.episode.value - 1)"
                >
                  查看上一话
                </UiButton>
                <p role="status">{{ analysisSyncStatus }}</p>
                <UiButton
                  v-if="!missingAnalysisLabels.length"
                  variant="secondary"
                  size="sm"
                  :disabled="state.isSyncingAnalysis.value || workInProgress"
                  @click="handleManualSync"
                >
                  {{ state.isSyncingAnalysis.value ? '同步中…' : '同步分析数据' }}
                </UiButton>
              </section>
              <ContinuationSceneReferences
                v-model="state.sceneReferences.value"
                :book-id="bookId"
                :disabled="workInProgress || isSavingDraft || !state.isDataReady.value"
                @save="persistDraft"
                @error="state.showMessage($event, 'error')"
              />
              <UiField class="continuation-workbench__field" variant="settings" label="对白独立排字">
                <UiSwitch
                  v-model="state.editableDialogue.value"
                  accessibility-label="对白独立排字"
                  :disabled="workInProgress || isSavingDraft || (!state.editableDialogue.value && missingLetteringLayout)"
                />
              </UiField>
              <p class="continuation-workbench__script-next">
                {{ state.editableDialogue.value ? '生图预留对白气泡，出图后可单独编辑文字。' : '对白直接生成在画面上。可先试画对白最多的两页。' }}
              </p>
              <p v-if="!state.editableDialogue.value && missingLetteringLayout" class="continuation-workbench__script-next">
                这份草稿的旧分镜缺少对白框，下一话可使用独立排字。
              </p>
              <UiButton
                v-if="state.chapterScript.value || state.pages.value.length"
                variant="link"
                :disabled="isClearing || workInProgress"
                @click="requestClear"
              >
                清空续写草稿
              </UiButton>
            </template>

            <template v-else-if="mode === 'delivery' && activePage">
              <ExportPanel :book-id="bookId" :generated-count="generatedPages.length" :state="state" />
              <section class="continuation-workbench__typesetting" aria-label="排字">
                <UiField
                  v-if="!activePage.image_versions.find(version => version.active)?.editableDialogue"
                  class="continuation-workbench__field"
                  variant="settings"
                  label="本页对白草稿"
                  control-id="continuation-delivery-dialogue"
                >
                  <template #label-actions>
                    <UiIconButton
                      label="复制本页对白"
                      variant="plain"
                      size="sm"
                      :disabled="!activePage.dialogue_text.trim()"
                      @click="copyDialogue"
                    >
                      <UiIcon name="copy" :size="15" />
                    </UiIconButton>
                  </template>
                  <UiTextarea
                    id="continuation-delivery-dialogue"
                    :model-value="activePage.dialogue_text"
                    :disabled="workInProgress"
                    :readonly="Boolean(activePage.panels)"
                    variant="panel"
                    rows="6"
                    @update:model-value="handleStoryContentChange(activePage.page_number, 'dialogue_text', $event)"
                  />
                </UiField>
                <UiButton
                  v-if="canTypeset"
                  variant="secondary"
                  size="sm"
                  :disabled="workInProgress || isOpeningTypesetting"
                  @click="handleOpenTypesetting()"
                >
                  <UiIcon name="type" :size="15" />{{ isOpeningTypesetting ? '正在准备…' : '打开排字编辑' }}
                </UiButton>
              </section>
              <UiButton
                v-if="episodeComplete"
                variant="primary"
                size="sm"
                :disabled="workInProgress || isSavingDraft || isStartingEpisode"
                @click="handleNextEpisode"
              >
                开始下一话
              </UiButton>
            </template>

            <template v-else-if="activePage">
              <ContinuationVersions
                v-if="inspectorTab === 'versions' && activePage.image_versions.length"
                :versions="activePage.image_versions"
                :candidate="candidateVersion"
                @compare="selectVersion"
              />
              <ContinuationReviewPanel
                v-else-if="inspectorTab === 'review'"
                :pages="generatedPages"
                :page="activePage"
                :candidate="candidateVersion"
                :disabled="workInProgress || isSavingDraft"
                @select="openReviewPage"
                @review="handleReview"
                @repair="handleReviewRepair"
              />
              <PageDetailsPanel
                v-else
                :key="activePage.page_number"
                :page="activePage"
                :disabled="workInProgress || isSavingDraft"
                :can-edit-dialogue="canTypeset && !isOpeningTypesetting"
                @story-change="handleStoryContentChange"
                @prompt-change="handlePromptChange"
                @form-change="handleFormChange"
                @lettering-change="handleLetteringChange"
                @panels-change="handlePanelsChange"
                @outfit-change="handleOutfitChange"
                @edit-dialogue="handleOpenTypesetting()"
                @open-characters="openCharacterProfiles"
              />
            </template>
            <p v-else class="continuation-workbench__script-next">生成逐页分镜后，可在这里编辑分镜、对白和生图提示词。</p>
          </div>
          <footer v-if="mode === 'storyboard' && activePage" class="continuation-workbench__inspector-footer">
            <template v-if="selectingRegion">
              <UiField variant="settings" label="重绘说明" control-id="continuation-redraw-instruction">
                <UiTextarea
                  id="continuation-redraw-instruction"
                  v-model="redrawInstruction"
                  variant="panel"
                  rows="2"
                  placeholder="先在画面中拖出选区，再填写要调整的内容。"
                />
              </UiField>
              <div class="continuation-workbench__tools">
                <UiButton size="sm" variant="secondary" @click="clearRedraw">取消选区</UiButton>
                <UiButton
                  size="sm"
                  variant="primary"
                  :disabled="!redrawRegion || !redrawInstruction.trim() || workInProgress"
                  @click="handleRegionRedraw"
                >
                  重绘选区
                </UiButton>
              </div>
            </template>
            <template v-else>
              <div class="continuation-workbench__tools">
                <UiButton
                  v-if="activePage.image_url"
                  variant="secondary"
                  size="sm"
                  :disabled="workInProgress || isSavingDraft"
                  @click="beginRedraw"
                >
                  局部重绘
                </UiButton>
                <UiButton
                  :variant="activePage.image_url ? 'secondary' : 'primary'"
                  size="sm"
                  :disabled="workInProgress || isSavingDraft || !canDrawPage(activePage)"
                  @click="handleRegenerateImage(activePage.page_number)"
                >
                  <UiIcon name="sparkles" :size="15" />
                  {{ activePage.image_url ? '重新绘制本页' : '绘制本页' }}
                </UiButton>
              </div>
            </template>
          </footer>
        </div>
      </template>
    </ProductThreePaneWorkspace>
    <ContinuationScriptAlternatives
      v-if="showAlternatives && state.chapterScript.value"
      :current="state.chapterScript.value.script_text"
      :alternatives="state.scriptAlternatives.value"
      :busy="isSavingAlternatives"
      :error="alternativesError"
      @save="saveAlternatives"
      @apply="applyAlternative"
      @close="showAlternatives = false"
    />
    <BaseModal v-model="showCharacters" title="角色档案" size="large" max-width="980px" mobile-presentation="fullscreen">
      <CharacterManagementPanel
        v-if="showCharacters"
        :book-id="bookId"
        :character-management="charMgmt"
        :is-loading="state.isLoading.value"
        :state="state"
      >
        <template #actions>
          <UiButton
            v-if="referenceReadiness.canFind"
            variant="secondary"
            size="sm"
            :disabled="workInProgress || isSavingDraft"
            @click="handleFindReferences"
          >
            <UiIcon name="camera" :size="15" />从原作找参考
          </UiButton>
        </template>
      </CharacterManagementPanel>
    </BaseModal>
  </div>
</template>
<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import BaseModal from '@/components/common/BaseModal.vue'
import ProductEmptyState from '@/components/product/ProductEmptyState.vue'
import ProductSectionHeader from '@/components/product/ProductSectionHeader.vue'
import ProductSegmentedTabs, { type ProductSegmentedTab } from '@/components/product/ProductSegmentedTabs.vue'
import ProductStatusBanner from '@/components/product/ProductStatusBanner.vue'
import ProductThreePaneWorkspace from '@/components/product/ProductThreePaneWorkspace.vue'
import UiButton from '@/components/ui/UiButton.vue'
import UiField from '@/components/ui/UiField.vue'
import UiIcon from '@/components/ui/UiIcon.vue'
import UiIconButton from '@/components/ui/UiIconButton.vue'
import UiNumberField from '@/components/ui/UiNumberField.vue'
import UiProgressBar from '@/components/ui/UiProgressBar.vue'
import UiSwitch from '@/components/ui/UiSwitch.vue'
import UiTextarea from '@/components/ui/UiTextarea.vue'
import * as continuationApi from '@/api/continuation'
import type { MangaImageInfo, PageContent, V2ContinuationPanel } from '@/api/continuation'
import type { V2ContinuationArtworkBox, V2ContinuationScriptAlternative, V2ContinuationTypesettingChapter } from '@/api/v2/continuation'
import {
  assertContinuationJobCompleted, runContinuationMutation,
} from '@/composables/continuation/continuationActionRunner'
import { useCharacterManagement } from '@/composables/continuation/useCharacterManagement'
import { useContinuationState } from '@/composables/continuation/useContinuationState'
import { readWorkspaceMemory, writeWorkspaceMemory } from '@/composables/continuation/workspaceMemory'
import { imageProgressPercent, useImageGeneration } from '@/composables/continuation/useImageGeneration'
import { confirmProductAction } from '@/composables/useProductConfirm'
import { useTaskCenterStore } from '@/stores/taskCenterStore'
import { copyTextToClipboard } from '@/utils/clipboard'
import CharacterManagementPanel from './continuation/CharacterManagementPanel.vue'
import ContinuationCanvas from './continuation/ContinuationCanvas.vue'
import ContinuationPageList from './continuation/ContinuationPageList.vue'
import ContinuationReferencePicker from './continuation/ContinuationReferencePicker.vue'
import ContinuationReviewPanel from './continuation/ContinuationReviewPanel.vue'
import ContinuationSceneReferences from './continuation/ContinuationSceneReferences.vue'
import ContinuationScriptAlternatives from './continuation/ContinuationScriptAlternatives.vue'
import ContinuationVersions from './continuation/ContinuationVersions.vue'
import ExportPanel from './continuation/ExportPanel.vue'
import PageDetailsPanel from './continuation/PageDetailsPanel.vue'
import { adoptedVersion, canDrawPage, pageStatus } from './continuation/pagePresentation'
import type { V2JobDetail } from '@/api/v2/jobs'
import type { PageStoryField, PageStoryValue } from './continuation/pageStoryTypes'

type WorkspaceMode = 'story' | 'storyboard' | 'delivery'
type MobilePane = 'pages' | 'inspector'

const props = defineProps<{ bookId: string; stage?: string; canTypeset?: boolean; draftStorageKey?: string }>()
const emit = defineEmits<{
  'stage-change': [stage: WorkspaceMode, page?: number]
  'open-typesetting': [chapter: V2ContinuationTypesettingChapter]
  'prepare-analysis': [tab: 'overview' | 'timeline']
}>()
const selectedPage = defineModel<number>('selectedPage')

const taskCenterStore = useTaskCenterStore()
const bookId = computed(() => props.bookId)
const state = useContinuationState(bookId)
const charMgmt = useCharacterManagement(bookId, state)
const imageGen = useImageGeneration(bookId, state)
const mode = ref<WorkspaceMode>('story')
const mobilePane = ref<MobilePane>()
const showOverview = ref(false)
const showCharacters = ref(false)
const showAlternatives = ref(false)
const isSavingAlternatives = ref(false)
const alternativesError = ref('')
const inspectorTab = ref('story')
const comparedVersion = ref<number>()
const isOpening = ref(true)
const isSavingDraft = ref(false)
const isOpeningTypesetting = ref(false)
const sourcePage = ref<MangaImageInfo | null>(null)
const isGeneratingScript = ref(false)
const isGeneratingChapter = ref(false)
const isRedrawingRegion = ref(false)
const isStartingEpisode = ref(false)
const selectingRegion = ref(false)
const redrawRegion = ref<V2ContinuationArtworkBox>()
const redrawInstruction = ref('')
const isFindingReferences = ref(false)
const isRunningReview = ref(false)
const isSavingScript = ref(false)
const isClearing = ref(false)
const isChangingMode = ref(false)
const activatingPageNumbers = ref<Set<number>>(new Set())
const scriptDirty = ref(false)
const lastSavedScriptText = ref('')
const lastSavedConfig = ref('')
const lastSavedReferences = ref('')
interface PendingPageAutosave {
  bookId: string
  bookGeneration: number
  pages: PageContent[]
  errorLabel: string
}

let pageAutosaveTimer: ReturnType<typeof setTimeout> | null = null
const pendingPageAutosave = shallowRef<PendingPageAutosave | null>(null)
let pageSaveChain: Promise<void> = Promise.resolve()
let savingPage: { request: PendingPageAutosave; operation: Promise<void> } | null = null
let bookGeneration = 0

interface ContinuationBookContext {
  bookId: string
  generation: number
}

function currentBookContext(): ContinuationBookContext | null {
  const activeBookId = bookId.value
  return activeBookId ? { bookId: activeBookId, generation: bookGeneration } : null
}

function isCurrentBookContext(context: ContinuationBookContext): boolean {
  return bookGeneration === context.generation && bookId.value === context.bookId
}

function copyPageForSave(page: PageContent): PageContent {
  return {
    ...page,
    characters: [...page.characters],
    ...(page.character_form_ids && { character_form_ids: { ...page.character_form_ids } }),
  }
}

function clearPageAutosaveTimer() {
  if (pageAutosaveTimer) {
    clearTimeout(pageAutosaveTimer)
    pageAutosaveTimer = null
  }
}

function discardPendingPageAutosave() {
  clearPageAutosaveTimer()
  pendingPageAutosave.value = null
}

function enqueuePageSave(
  request: PendingPageAutosave,
  reportError: boolean,
): Promise<void> {
  if (savingPage?.request === request) return savingPage.operation
  const operation = pageSaveChain
    .then(async () => {
      const saved = await continuationApi.savePages(request.bookId, request.pages)
      if (pendingPageAutosave.value === request) {
        for (const updated of saved) {
          const current = state.pages.value.find(page => page.page_number === updated.page_number)
          if (current) {
            current.cast_references = updated.cast_references
            if (current.panels) {
              current.dialogue_text = updated.dialogue_text
              current.lettering = updated.lettering
            }
          }
        }
        pendingPageAutosave.value = null
      }
    })
    .finally(() => {
      if (savingPage?.request === request) savingPage = null
    })
  savingPage = { request, operation }
  pageSaveChain = operation.catch(error => {
    if (
      reportError
      && bookGeneration === request.bookGeneration
      && bookId.value === request.bookId
    ) {
      state.showMessage(
        `${request.errorLabel}: ${error instanceof Error ? error.message : '网络错误'}`,
        'error',
      )
    }
  })
  return operation
}

function flushPendingPageAutosave(reportError = true): Promise<void> {
  const pending = pendingPageAutosave.value
  clearPageAutosaveTimer()
  return pending ? enqueuePageSave(pending, reportError) : pageSaveChain
}

function schedulePageAutosave(page: PageContent, errorLabel: string) {
  const context = currentBookContext()
  if (!context) return
  const pending = pendingPageAutosave.value
  const pendingPages = (
    pending
    && pending.bookId === context.bookId
    && pending.bookGeneration === context.generation
  ) ? pending.pages : []
  const pagesByNumber = new Map(
    pendingPages.map(pendingPage => [pendingPage.page_number, pendingPage]),
  )
  pagesByNumber.set(page.page_number, copyPageForSave(page))
  pendingPageAutosave.value = {
    bookId: context.bookId,
    bookGeneration: context.generation,
    pages: [...pagesByNumber.values()],
    errorLabel,
  }
  clearPageAutosaveTimer()
  pageAutosaveTimer = setTimeout(() => {
    void flushPendingPageAutosave().catch(() => undefined)
  }, 600)
}

function resetLocalWorkflowState() {
  isGeneratingScript.value = false
  isGeneratingChapter.value = false
  isRedrawingRegion.value = false
  isStartingEpisode.value = false
  clearRedraw()
  isFindingReferences.value = false
  isRunningReview.value = false
  isSavingScript.value = false
  isClearing.value = false
  isChangingMode.value = false
  activatingPageNumbers.value = new Set()
  mobilePane.value = undefined
  showOverview.value = false
  showCharacters.value = false
  showAlternatives.value = false
}
const generatedPages = computed(() => state.pages.value.filter(page => page.image_url))
const episodeComplete = computed(() => generatedPages.value.length === state.pageCount.value)
const visibleStagePages = computed(() => mode.value === 'delivery' ? generatedPages.value : state.pages.value)
const pendingPages = computed(() => state.pages.value.filter(page => !page.image_url))
const pendingCount = computed(() => pendingPages.value.length)
const missingLetteringLayout = computed(() => state.pages.value.some(
  page => page.dialogue_text.trim() && !page.lettering?.length,
))
const proofPages = computed(() => state.pages.value.filter(canDrawPage).map(page => ({
  page,
  length: page.panels
    ? page.panels.flatMap(panel => panel.dialogue).reduce((sum, line) => sum + line.text.trim().length, 0)
    : page.dialogue_text.trim().length,
})).filter(item => item.length).sort((left, right) => right.length - left.length).slice(0, 2).map(item => item.page))
const canProofDraw = computed(() => !state.editableDialogue.value && proofPages.value.some(page => !page.image_url))
const canProceedToScript = state.isDataReady
const canProceedToImages = computed(() =>
  pendingCount.value > 0 && pendingPages.value.every(page => page.status !== 'stale' && canDrawPage(page)),
)
const canPlanPages = computed(() =>
  Boolean(state.chapterScript.value) && (
    state.pages.value.length < state.pageCount.value
    || state.pages.value.some(page => page.status === 'stale' || !canDrawPage(page))
  ),
)
const activePage = computed(() => {
  const pages = visibleStagePages.value
  return pages.find(page => page.page_number === selectedPage.value) ?? generatedPages.value[0] ?? pages[0]
})
const referenceReadiness = computed(() => {
  const allRoles = state.pages.value.flatMap(page => page.cast_references ?? [])
  const cast = new Map(
    allRoles.map(role => [role.characterId ?? role.name, role]),
  )
  const roles = [...cast.values()]
  return {
    total: roles.length,
    ready: roles.filter(role => role.activeFormId).length,
    canFind: allRoles.some(role => role.characterId && (!role.activeFormId || role.needsReference)),
  }
})
const candidateVersion = computed(() => mode.value === 'storyboard'
  ? activePage.value?.image_versions.find(version => version.version === comparedVersion.value && !version.active)
  : undefined,
)
const stageTabs = computed(() => [
  { id: 'story', label: '章节脚本', iconName: 'file-text' },
  { id: 'storyboard', label: '分镜与出图', iconName: 'columns', disabled: isOpening.value || !canOpen('storyboard') },
  { id: 'delivery', label: '排字与导出', iconName: 'download', disabled: isOpening.value || !canOpen('delivery') },
] satisfies ProductSegmentedTab[])
const inspectorTabs = computed(() => [
  { id: 'story', label: '分镜' },
  {
    id: 'versions',
    label: `画面版本（${activePage.value?.image_versions.length ?? 0}）`,
    disabled: !activePage.value?.image_versions.length,
  },
  { id: 'review', label: '审片', disabled: !generatedPages.value.length },
])

watch(() => activePage.value?.page_number, () => {
  inspectorTab.value = 'story'
  comparedVersion.value = undefined
  clearRedraw()
})
watch(
  [() => activePage.value?.page_number, () => activePage.value?.image_versions[0]],
  ([ordinal, next], [previousOrdinal, previous]) => {
    if (ordinal === previousOrdinal && mode.value === 'storyboard' && next && previous
        && !next.active && !next.automaticRepair && next.version > previous.version) {
      inspectorTab.value = 'versions'
      selectVersion(next.version)
    }
  },
)
const isGenerating = computed(() =>
  isGeneratingScript.value || isGeneratingChapter.value || isRedrawingRegion.value || isFindingReferences.value || isRunningReview.value
  || state.isGeneratingPages.value || imageGen.isGenerating.value,
)
const backgroundJob = computed(() => taskCenterStore.queue.find(job =>
  job.bookId === bookId.value && job.kind === 'continuation' && job.target.continuationAction !== 'export',
))
const imageProgress = computed(() => {
  const job = backgroundJob.value
  if (job?.target.continuationAction === 'chapter') {
    const ordinal = job.progress.currentStep?.stepOrdinal ?? 1
    const count = typeof job.target.stepCount === 'number' ? job.target.stepCount : state.pageCount.value * 2 + 2
    return Math.min(99, (ordinal - 1) * 100 / count)
  }
  return job && ['images', 'review', 'repair'].includes(String(job.target.continuationAction)) && job.progress
    ? imageProgressPercent(job.progress)
    : imageGen.generationProgress.value
})
const chapterJobLabel = computed(() => {
  const job = backgroundJob.value
  if (job?.target.continuationAction === 'review') return '正在审片'
  if (job?.target.continuationAction === 'repair') return '正在重绘待修页面'
  if (job?.target.continuationAction !== 'chapter') return ''
  const step = job.progress.currentStep
  if (!step) return '整话任务等待运行'
  const ordinal = step.stepOrdinal
  const count = state.pageCount.value
  if (ordinal === 1) return '正在构思整话脚本'
  if (ordinal <= count + 1) return `正在生成第 ${ordinal - 1} 页分镜`
  if (ordinal === count + 2) return '正在按场景查找角色参考'
  if (step.kind === 'continuation_generate_image') return `正在绘制第 ${ordinal - count - 2} / ${count} 页`
  const drawingSteps = count * 2 + 2
  const totalSteps = job.target.stepCount
  const qualitySteps = typeof totalSteps === 'number' ? (totalSteps - drawingSteps) / count : 3
  const page = Math.floor((ordinal - drawingSteps - 1) / qualitySteps) + 1
  if (step.kind === 'continuation_repair_image') return `正在自动重绘第 ${page} 页`
  if (step.kind === 'continuation_verify_image') return `正在复审第 ${page} 页重绘`
  return `正在审片第 ${page} 页`
})
const workInProgress = computed(() =>
  isGenerating.value || Boolean(backgroundJob.value)
  || state.isLoading.value || activatingPageNumbers.value.size > 0,
)
const workflowMessage = computed(() => state.errorMessage.value || state.successMessage.value)
const workflowMessageTone = computed<'success' | 'danger' | 'info'>(() => {
  const messageType = state.messageType.value || (state.errorMessage.value ? 'error' : 'success')
  return messageType === 'error' ? 'danger' : messageType || 'info'
})
const analysisSyncStatus = computed(() => {
  if (state.isSyncingAnalysis.value) {
    return '正在同步最新分析数据...'
  }
  if (!state.isDataReady.value) {
    return workflowMessage.value || '续写前置数据尚未就绪'
  }
  return '分析数据已就绪'
})
const missingAnalysisLabels = computed(() => state.missingAnalysis.value.map(
  key => continuationApi.continuationPrerequisiteLabels[key] ?? '原作资料',
))
const onlyTimelineMissing = computed(() =>
  state.missingAnalysis.value.length === 1 && state.missingAnalysis.value[0] === 'timeline',
)
const draftConfig = computed(() => ({
  page_count: state.pageCount.value,
  style_reference_pages: state.styleRefPages.value,
  continuation_direction: state.continuationDirection.value,
  source_page: state.sourcePage.value,
  editable_dialogue: state.editableDialogue.value,
}))
const draftReferences = computed(() => ({
  style: state.initialReferenceTokens.value,
  scenes: state.sceneReferences.value,
}))
watch(draftConfig, (config) => {
  if (!isOpening.value && !state.isDataReady.value) writeWorkspaceMemory(props.draftStorageKey, config)
})
const configDirty = computed(() =>
  Boolean(lastSavedConfig.value) && lastSavedConfig.value !== JSON.stringify(draftConfig.value),
)
const referencesDirty = computed(() =>
  Boolean(lastSavedReferences.value) && lastSavedReferences.value !== JSON.stringify(draftReferences.value),
)
const draftNeedsSave = computed(() =>
  configDirty.value || referencesDirty.value || scriptDirty.value || Boolean(pendingPageAutosave.value),
)
let draftSave: Promise<boolean> | null = null

function persistDraft(): Promise<boolean> {
  if (draftSave) return draftSave
  const context = currentBookContext()
  if (!context || isOpening.value) return Promise.resolve(true)
  if (!state.isDataReady.value) {
    if (configDirty.value) writeWorkspaceMemory(props.draftStorageKey, draftConfig.value)
    return Promise.resolve(true)
  }
  isSavingDraft.value = true
  draftSave = (async () => {
    if (configDirty.value) {
      const config = draftConfig.value
      const removesPages = state.pages.value.some(page => page.page_number > config.page_count)
      if (removesPages && !await confirmProductAction({
        title: '缩短续写草稿',
        message: `保存后会删除第 ${config.page_count + 1} 页及之后的续写分镜和图片。确定缩短吗？`,
        confirmText: '缩短草稿',
        cancelText: '取消',
        tone: 'danger',
      })) return false
      await continuationApi.saveConfig(context.bookId, config)
      if (!isCurrentBookContext(context)) return false
      lastSavedConfig.value = JSON.stringify(config)
      writeWorkspaceMemory(props.draftStorageKey)
      if (removesPages) {
        state.pages.value = state.pages.value.filter(page => page.page_number <= config.page_count)
      }
    }
    if (referencesDirty.value) {
      const selected = draftReferences.value
      await continuationApi.setContinuationReferenceTokens(context.bookId, selected.style, selected.scenes)
      if (!isCurrentBookContext(context)) return false
      lastSavedReferences.value = JSON.stringify(selected)
    }
    await flushPendingPageAutosave()
    if (scriptDirty.value && !await handleSaveScript(false)) return false
    return isCurrentBookContext(context)
  })().catch(error => {
    if (isCurrentBookContext(context)) {
      state.showMessage(`续写草稿保存失败：${error instanceof Error ? error.message : '网络错误'}`, 'error')
    }
    return false
  }).finally(() => {
    draftSave = null
    isSavingDraft.value = false
  })
  return draftSave
}

defineExpose({ persistDraft })

async function saveDraftFromButton() {
  if (!state.isDataReady.value) {
    const saved = writeWorkspaceMemory(props.draftStorageKey, draftConfig.value)
    state.showMessage(saved ? '续写想法已暂存在此浏览器' : '浏览器无法暂存续写想法', saved ? 'success' : 'error')
    return
  }
  if (await persistDraft()) state.showMessage('续写草稿已保存', 'success')
}

function warnBeforeUnload(event: BeforeUnloadEvent) {
  if ((!state.isDataReady.value || !draftNeedsSave.value) && !isSavingDraft.value) return
  event.preventDefault()
  event.returnValue = ''
}

function canOpen(view: WorkspaceMode): boolean {
  if (view === 'delivery') return generatedPages.value.length > 0
  if (view === 'storyboard') return Boolean(state.chapterScript.value) || state.pages.value.length > 0
  return true
}

function restoreMode() {
  const requested = props.stage
  if ((requested === 'story' || requested === 'storyboard' || requested === 'delivery') && canOpen(requested)) {
    mode.value = requested
    return
  }
  mode.value = canOpen('storyboard') ? 'storyboard' : 'story'
}

async function handleGenerateScript() {
  const context = currentBookContext()
  if (!context || isGenerating.value || backgroundJob.value) return
  isGeneratingScript.value = true
  state.errorMessage.value = ''
  try {
    if (!await persistDraft()) return
    const jobId = await continuationApi.generateContinuationScript(context.bookId)
    if (!isCurrentBookContext(context)) return
    state.showMessage('脚本生成任务已进入任务中心，关闭浏览器也会继续运行', 'info')
    const job = await taskCenterStore.waitForJob(jobId)
    if (!isCurrentBookContext(context)) return
    await state.initializeData()
    if (!isCurrentBookContext(context)) return
    lastSavedConfig.value = JSON.stringify(draftConfig.value)
    lastSavedReferences.value = JSON.stringify(draftReferences.value)
    assertContinuationJobCompleted(job, '脚本生成')
    lastSavedScriptText.value = state.chapterScript.value?.script_text ?? ''
    scriptDirty.value = false
    if (canOpen('storyboard')) setMode('storyboard')
    state.showMessage('续写方案已生成', 'success')
  } catch (error) {
    if (isCurrentBookContext(context)) {
      state.showMessage('生成失败: ' + (error instanceof Error ? error.message : '网络错误'), 'error')
    }
  } finally {
    if (isCurrentBookContext(context)) isGeneratingScript.value = false
  }
}
async function handleSaveScript(showSuccessMessage = true): Promise<boolean> {
  const context = currentBookContext()
  if (!context || !state.chapterScript.value || isSavingScript.value) return false
  const script = { ...state.chapterScript.value }
  isSavingScript.value = true
  const shouldMarkPagesStale = scriptDirty.value && state.pages.value.length > 0
  try {
    const savedScript = await continuationApi.saveScript(
      context.bookId,
      script
    )
    if (!isCurrentBookContext(context)) return false
    state.chapterScript.value = savedScript
    lastSavedScriptText.value = savedScript.script_text
    scriptDirty.value = false
    if (shouldMarkPagesStale) {
      state.pages.value = state.pages.value.map(page => ({
        ...page,
        status: 'stale',
      }))
      state.showMessage('脚本已更新，已有页面剧情已保留并标记为需要重新生成。', 'info')
      return true
    }
    if (showSuccessMessage) {
      state.showMessage('脚本已保存', 'success')
    }
    return true
  } catch (error) {
    if (isCurrentBookContext(context)) {
      state.showMessage(
        '脚本保存失败: ' + (error instanceof Error ? error.message : '网络错误'),
        'error'
      )
    }
    return false
  } finally {
    if (isCurrentBookContext(context)) isSavingScript.value = false
  }
}
function handleScriptUpdate(scriptText: string) {
  if (!state.chapterScript.value) return
  state.chapterScript.value.script_text = scriptText
  scriptDirty.value = scriptText !== lastSavedScriptText.value
}

function openAlternatives() {
  alternativesError.value = ''
  showAlternatives.value = true
}

async function saveAlternatives(alternatives: V2ContinuationScriptAlternative[]) {
  const context = currentBookContext()
  if (!context || isSavingAlternatives.value) return
  isSavingAlternatives.value = true
  alternativesError.value = ''
  try {
    const saved = await continuationApi.saveScriptAlternatives(context.bookId, alternatives)
    if (isCurrentBookContext(context)) state.scriptAlternatives.value = saved
  } catch (error) {
    if (isCurrentBookContext(context)) {
      alternativesError.value = error instanceof Error ? error.message : '无法保存备选脚本'
    }
  } finally {
    isSavingAlternatives.value = false
  }
}

function applyAlternative(content: string) {
  handleScriptUpdate(content)
  showAlternatives.value = false
}

async function openCharacterProfiles() {
  if (await persistDraft()) showCharacters.value = true
}
function applyPageStoryEdit(page: PageContent, field: PageStoryField, value: PageStoryValue) {
  if (field === 'characters') {
    page.characters = Array.isArray(value) ? value : []
    return
  }
  page[field] = typeof value === 'string' ? value : ''
}
function handleStoryContentChange(
  pageNumber: number,
  field: PageStoryField,
  value: PageStoryValue
) {
  const page = state.pages.value.find(item => item.page_number === pageNumber)
  if (!page) return
  applyPageStoryEdit(page, field, value)

  schedulePageAutosave(page, '页面剧情保存失败')
}
function handleLetteringChange(ordinal: number, line: number, text: string) {
  const page = state.pages.value.find(item => item.page_number === ordinal)
  if (!page?.lettering?.[line]) return
  page.lettering = page.lettering.map((item, index) => index === line ? { ...item, text } : item)
  page.dialogue_text = page.lettering.map(item => item.text).filter(Boolean).join('\n')
  schedulePageAutosave(page, '对白保存失败')
}

function handlePanelsChange(ordinal: number, panels: V2ContinuationPanel[], order: 'rtl' | 'ltr') {
  const page = state.pages.value.find(item => item.page_number === ordinal)
  if (!page) return
  page.panels = panels
  page.reading_order = order
  schedulePageAutosave(page, '逐格分镜保存失败')
}

function handleOutfitChange(ordinal: number, character: string, outfit: string) {
  const page = state.pages.value.find(item => item.page_number === ordinal)
  if (!page) return
  const changes = { ...page.outfit_changes }
  if (outfit.trim()) changes[character] = outfit.trim()
  else delete changes[character]
  page.outfit_changes = Object.keys(changes).length ? changes : undefined
  schedulePageAutosave(page, '换装说明保存失败')
}
function handleResetScript() {
  if (!state.chapterScript.value) return
  state.chapterScript.value.script_text = lastSavedScriptText.value
  scriptDirty.value = false
}
async function handleGeneratePageDetails() {
  const context = currentBookContext()
  if (!context || !state.chapterScript.value || isGenerating.value || backgroundJob.value) return
  state.isGeneratingPages.value = true
  state.errorMessage.value = ''
  try {
    if (!await persistDraft()) return
    const jobId = await continuationApi.generateAllPageDetails(context.bookId)
    if (!isCurrentBookContext(context)) return
    state.showMessage('页面剧情任务已整体进入任务中心，关闭浏览器也会继续运行', 'info')
    const job = await taskCenterStore.waitForJob(jobId)
    if (!isCurrentBookContext(context)) return
    await state.initializeData()
    if (!isCurrentBookContext(context)) return
    const outcome = assertContinuationJobCompleted(job, '页面剧情生成')
    setMode('storyboard')
    state.showMessage(`页面剧情生成完成 (${outcome.completed} 页)`, 'success')
  } catch (error) {
    if (isCurrentBookContext(context)) {
      state.showMessage('生成失败: ' + (error instanceof Error ? error.message : '网络错误'), 'error')
    }
  } finally {
    if (isCurrentBookContext(context)) state.isGeneratingPages.value = false
  }
}
async function handleBatchGenerate() {
  if (!canProceedToImages.value || isGenerating.value || backgroundJob.value || !await persistDraft()) return
  await imageGen.batchGenerateImages(state.pages.value.map(copyPageForSave))
}

async function handleProofDraw() {
  if (!canProofDraw.value || workInProgress.value || !await persistDraft()) return
  await imageGen.batchGenerateImages(proofPages.value)
}

async function openReviewPage(ordinal: number) {
  const keepInspectorOpen = mobilePane.value === 'inspector'
  await selectPage(ordinal)
  await nextTick()
  inspectorTab.value = 'review'
  if (keepInspectorOpen) mobilePane.value = 'inspector'
}

async function runReviewTask(label: string, submit: (book: string) => Promise<string>, done: string) {
  const context = currentBookContext()
  if (!context || workInProgress.value) return
  isRunningReview.value = true
  const isCurrent = () => isCurrentBookContext(context)
  try {
    if (!await persistDraft()) return
    await runContinuationMutation({
      state, isCurrent, failurePrefix: `${label}失败`, successMessage: done,
      run: async () => {
        const jobId = await submit(context.bookId)
        state.showMessage(`${label}任务已进入任务中心`, 'info')
        const job = await taskCenterStore.waitForJob(jobId, { signal: jobWait.signal })
        if (!isCurrent()) return
        await state.initializeData()
        assertContinuationJobCompleted(job, label)
      },
    })
  } finally {
    if (isCurrent()) isRunningReview.value = false
  }
}

function handleReview(ordinals?: number[], version?: number) {
  return runReviewTask('审片', book => continuationApi.reviewContinuationImages(book, ordinals, version), '审片已完成')
}

function handleReviewRepair(ordinals: number[]) {
  return runReviewTask('按审片重绘', book => continuationApi.repairReviewedContinuationImages(book, ordinals), '重绘已生成候选画面')
}

async function handleFindReferences() {
  const context = currentBookContext()
  if (!context || workInProgress.value) return
  isFindingReferences.value = true
  const isCurrent = () => isCurrentBookContext(context)
  const fromCharacters = showCharacters.value
  try {
    if (!await persistDraft()) return
    showCharacters.value = false
    const previous = referenceReadiness.value.ready
    await runContinuationMutation({
      state, isCurrent, failurePrefix: '从原作找参考失败',
      run: async () => {
        const jobId = await continuationApi.findContinuationReferences(context.bookId)
        const job = await taskCenterStore.waitForJob(jobId, { signal: jobWait.signal })
        assertContinuationJobCompleted(job, '从原作找参考')
      },
      afterSuccess: async () => {
        await state.initializeData()
        if (!isCurrent()) return
        const count = referenceReadiness.value.ready - previous
        state.showMessage(count ? `已为 ${count} 位角色找到原作参考，请在角色档案查看` : '没有找到可用的原作角色参考', count ? 'success' : 'info')
        showCharacters.value = fromCharacters
      },
    })
  } finally {
    if (isCurrent()) isFindingReferences.value = false
  }
}
async function handleRegenerateImage(pageNumber: number) {
  if (isGenerating.value || backgroundJob.value || !await persistDraft()) return
  await imageGen.regeneratePageImage(pageNumber)
}

function showChapterCompletion(job: V2JobDetail) {
  const checkpoints = job.items.flatMap(item => item.steps.map(step => step.checkpoint))
  const adopted = checkpoints.filter(checkpoint => checkpoint?.adopted === true).length
  const errors = new Set<number>()
  for (const checkpoint of checkpoints) {
    if (typeof checkpoint?.ordinal !== 'number') continue
    if (checkpoint.qualityError) errors.add(checkpoint.ordinal)
    else if (Array.isArray(checkpoint.issues)) errors.delete(checkpoint.ordinal)
  }
  const pending = generatedPages.value.filter(page => {
    const review = adoptedVersion(page)?.review
    return errors.has(page.page_number) || !review || review.issues.some(issue => issue.severity === 'blocking')
  }).length
  const summary = `第 ${state.episode.value} 话已出图 ${generatedPages.value.length} 页` +
    (adopted ? `，自动采用 ${adopted} 页重绘` : '') + (pending ? `，${pending} 页仍待核对` : '，自动审片完成')
  state.showMessage(summary, pending ? 'info' : 'success')
}

async function handleGenerateChapter() {
  const context = currentBookContext()
  if (!context || workInProgress.value || !await persistDraft()) return
  isGeneratingChapter.value = true
  const isCurrent = () => isCurrentBookContext(context)
  try {
    const jobId = await continuationApi.generateContinuationChapter(context.bookId)
    state.showMessage('整话任务已进入任务中心，关闭页面后也会继续。', 'info')
    const job = await taskCenterStore.waitForJob(jobId, { signal: jobWait.signal })
    if (!isCurrent()) return
    await state.initializeData()
    if (!isCurrent()) return
    assertContinuationJobCompleted(job, '生成整话')
    setMode('storyboard', state.pages.value[0]?.page_number)
    showChapterCompletion(job)
  } catch (error) {
    if (isCurrent()) state.showMessage(error instanceof Error ? error.message : '整话生成失败', 'error')
  } finally {
    if (isCurrent()) isGeneratingChapter.value = false
  }
}

function beginRedraw() {
  comparedVersion.value = undefined
  showOverview.value = false
  selectingRegion.value = true
}

function clearRedraw() {
  selectingRegion.value = false
  redrawRegion.value = undefined
  redrawInstruction.value = ''
}

async function handleRegionRedraw() {
  const context = currentBookContext()
  const page = activePage.value
  const version = page?.image_versions.find(image => image.active)?.version
  const box = redrawRegion.value
  const instruction = redrawInstruction.value.trim()
  if (!context || !page || !version || !box || !instruction || workInProgress.value || !await persistDraft()) return
  isRedrawingRegion.value = true
  const isCurrent = () => isCurrentBookContext(context)
  try {
    const jobId = await continuationApi.redrawContinuationRegion(context.bookId, page.page_number, { box, instruction, version })
    clearRedraw()
    const job = await taskCenterStore.waitForJob(jobId, { signal: jobWait.signal })
    if (!isCurrent()) return
    assertContinuationJobCompleted(job, '局部重绘')
    await state.initializeData()
    if (isCurrent()) state.showMessage('局部重绘已生成候选，确认后即可采用。', 'success')
  } catch (error) {
    if (isCurrent()) state.showMessage(error instanceof Error ? error.message : '局部重绘失败', 'error')
  } finally {
    if (isCurrent()) isRedrawingRegion.value = false
  }
}

async function handleNextEpisode() {
  const context = currentBookContext()
  if (!context || workInProgress.value || !await persistDraft()) return
  isStartingEpisode.value = true
  try {
    await continuationApi.startNextContinuationEpisode(context.bookId)
    if (!isCurrentBookContext(context)) return
    await state.initializeData()
    if (!isCurrentBookContext(context)) return
    lastSavedConfig.value = JSON.stringify(draftConfig.value)
    lastSavedReferences.value = JSON.stringify(draftReferences.value)
    setMode('story')
    state.showMessage('已用上一话采用的结尾创建新草稿。', 'success')
  } catch (error) {
    if (isCurrentBookContext(context)) state.showMessage(error instanceof Error ? error.message : '无法开始下一话', 'error')
  } finally {
    if (isCurrentBookContext(context)) isStartingEpisode.value = false
  }
}
async function handleActivateImage(pageNumber: number, version: number) {
  const context = currentBookContext()
  if (!context || activatingPageNumbers.value.has(pageNumber)) return
  activatingPageNumbers.value = new Set(activatingPageNumbers.value).add(pageNumber)
  try {
    if (!await persistDraft()) return
    await continuationApi.activatePageImageVersion(
      context.bookId,
      pageNumber,
      version,
    )
    if (!isCurrentBookContext(context)) return
    await state.initializeData()
  } catch (error) {
    if (isCurrentBookContext(context)) {
      state.showMessage(
        '切换图片版本失败: ' + (error instanceof Error ? error.message : '网络错误'),
        'error',
      )
    }
  } finally {
    if (isCurrentBookContext(context)) {
      const next = new Set(activatingPageNumbers.value)
      next.delete(pageNumber)
      activatingPageNumbers.value = next
    }
  }
}
async function handleOpenTypesetting(episode?: number) {
  const context = currentBookContext()
  if (!context || isOpeningTypesetting.value) return
  isOpeningTypesetting.value = true
  try {
    if (!await persistDraft()) return
    const chapter = await continuationApi.openContinuationTypesetting(
      context.bookId, episode ? undefined : activePage.value?.page_number, episode,
    )
    if (isCurrentBookContext(context)) emit('open-typesetting', chapter)
  } catch (error) {
    if (isCurrentBookContext(context)) {
      state.showMessage(error instanceof Error ? error.message : '无法打开排字工程', 'error')
    }
  } finally {
    isOpeningTypesetting.value = false
  }
}

async function copyDialogue() {
  const text = activePage.value?.dialogue_text.trim()
  if (!text) return
  const copied = await copyTextToClipboard(text)
  state.showMessage(copied ? '对白已复制' : '复制失败，请选中对白后复制', copied ? 'success' : 'error')
}
async function handlePromptChange(pageNumber: number, prompt: string) {
  const page = state.pages.value.find(item => item.page_number === pageNumber)
  if (!page) return
  page.drawing_notes = prompt

  schedulePageAutosave(page, '绘制说明保存失败')
}
function handleFormChange(pageNumber: number, characterId: string, formId: string) {
  const page = state.pages.value.find(item => item.page_number === pageNumber)
  if (!page) return
  const forms = { ...page.character_form_ids }
  if (formId) forms[characterId] = formId
  else delete forms[characterId]
  page.character_form_ids = Object.keys(forms).length ? forms : undefined
  schedulePageAutosave(page, '角色造型保存失败')
}
async function handleManualSync() {
  if (await persistDraft()) await state.syncAnalysisData()
}
async function requestClear() {
  const context = currentBookContext()
  if (!context || isClearing.value || isGenerating.value || backgroundJob.value) return
  const confirmed = await confirmProductAction({
    title: '清空续写草稿',
    message: '将移除本书的续写方案、分镜和已生成的图片。确定清空吗？',
    confirmText: '清空草稿',
    cancelText: '取消',
    tone: 'danger',
  })
  if (!confirmed || !isCurrentBookContext(context)) return
  isClearing.value = true
  try {
    discardPendingPageAutosave()
    await pageSaveChain
    if (!isCurrentBookContext(context)) return
    await continuationApi.clearContinuationData(context.bookId)
    if (!isCurrentBookContext(context)) return
    writeWorkspaceMemory(props.draftStorageKey)
    state.resetState()
    resetLocalWorkflowState()
    isClearing.value = true
    await state.initializeData()
    if (!isCurrentBookContext(context)) return
    lastSavedConfig.value = JSON.stringify(draftConfig.value)
    lastSavedReferences.value = JSON.stringify(draftReferences.value)
    setMode('story')
    if (state.isDataReady.value) {
      state.showMessage('续写数据已清空，可重新开始。', 'success')
    }
  } catch (error) {
    if (isCurrentBookContext(context)) {
      state.showMessage('清空失败: ' + (error instanceof Error ? error.message : '网络错误'), 'error')
    }
  } finally {
    if (isCurrentBookContext(context)) isClearing.value = false
  }
}

function setMode(view: WorkspaceMode, ordinal?: number) {
  mode.value = view
  showOverview.value = false
  comparedVersion.value = undefined
  inspectorTab.value = 'story'
  mobilePane.value = undefined
  emit('stage-change', view, ordinal)
}

async function goToMode(view: WorkspaceMode, ordinal?: number) {
  if (view === mode.value || !canOpen(view) || isChangingMode.value) return
  isChangingMode.value = true
  try {
    if (!await persistDraft() || !canOpen(view)) return
    const deliveryOrdinal = view === 'delivery'
      ? (activePage.value?.image_url ? activePage.value.page_number : generatedPages.value[0]?.page_number)
      : undefined
    setMode(view, ordinal ?? deliveryOrdinal)
  } finally {
    isChangingMode.value = false
  }
}

async function selectPage(ordinal: number) {
  const page = state.pages.value.find(entry => entry.page_number === ordinal)
  if (!page) return
  if (mode.value === 'story' || (mode.value === 'delivery' && !page.image_url)) {
    await goToMode('storyboard', ordinal)
    return
  }
  selectedPage.value = ordinal
  showOverview.value = false
  mobilePane.value = undefined
}

function selectVersion(version?: number) {
  comparedVersion.value = version
  showOverview.value = false
  mobilePane.value = undefined
}

function toggleMobilePane(pane: MobilePane) {
  mobilePane.value = mobilePane.value === pane ? undefined : pane
}

let openingDraft = Promise.resolve()
watch(
  bookId,
  () => {
    bookGeneration += 1
    const context = currentBookContext()
    if (!context) return
    isOpening.value = true
    lastSavedConfig.value = ''
    lastSavedReferences.value = ''
    sourcePage.value = null
    resetLocalWorkflowState()
    openingDraft = state.initializeData().then(() => {
      if (!isCurrentBookContext(context)) return
      lastSavedConfig.value = JSON.stringify(draftConfig.value)
      lastSavedReferences.value = JSON.stringify(draftReferences.value)
      const preliminary = readWorkspaceMemory<typeof draftConfig.value>(props.draftStorageKey)
      if (preliminary) {
        state.pageCount.value = preliminary.page_count
        state.styleRefPages.value = preliminary.style_reference_pages
        state.continuationDirection.value = preliminary.continuation_direction
        state.sourcePage.value = preliminary.source_page
        if (typeof preliminary.editable_dialogue === 'boolean') state.editableDialogue.value = preliminary.editable_dialogue
      }
      restoreMode()
      isOpening.value = false
    })
  },
  { immediate: true }
)
watch([bookId, state.sourcePage, isOpening], async ([currentBook, ordinal, opening], _, onCleanup) => {
  if (!currentBook || opening) return
  let current = true
  onCleanup(() => { current = false })
  const cursor = ordinal ? Math.floor((ordinal - 1) / 100) * 100 : undefined
  try {
    const { original_images } = await continuationApi.getOriginalReferenceImages(currentBook, cursor)
    if (current) sourcePage.value = (ordinal
      ? original_images.find(page => page.page_number === ordinal)
      : original_images.findLast(page => page.has_image)) ?? null
  } catch {
    if (current) sourcePage.value = null
  }
}, { immediate: true })
watch(() => props.stage, () => {
  if (!isOpening.value) restoreMode()
})

const jobWait = new AbortController()
watch(() => backgroundJob.value?.jobId, async jobId => {
  if (!jobId || isGenerating.value) return
  const context = currentBookContext()
  if (!context) return
  try {
    const job = await taskCenterStore.waitForJob(jobId, { signal: jobWait.signal })
    await openingDraft
    if (!isCurrentBookContext(context) || !await persistDraft()) return
    await state.initializeData()
    if (!isCurrentBookContext(context)) return
    lastSavedConfig.value = JSON.stringify(draftConfig.value)
    lastSavedReferences.value = JSON.stringify(draftReferences.value)
    restoreMode()
    assertContinuationJobCompleted(job, '续写任务')
    if (job.target.continuationAction === 'chapter') showChapterCompletion(job)
  } catch (error) {
    if (isCurrentBookContext(context)) {
      state.showMessage(error instanceof Error ? error.message : '读取续写任务失败', 'error')
    }
  }
}, { immediate: true })
watch(
  () => state.chapterScript.value,
  script => {
    if (script) {
      lastSavedScriptText.value = script.script_text
      scriptDirty.value = false
    } else {
      lastSavedScriptText.value = ''
      scriptDirty.value = false
    }
  },
  { immediate: true }
)
onMounted(() => window.addEventListener('beforeunload', warnBeforeUnload))
onBeforeUnmount(() => {
  bookGeneration += 1
  jobWait.abort()
  window.removeEventListener('beforeunload', warnBeforeUnload)
  void flushPendingPageAutosave(false).catch(() => undefined)
})
</script>

<style scoped>
.continuation-workbench__preparation {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px 16px;
}

.continuation-workbench__preparation p {
  margin: 4px 0 0;
}

.continuation-workbench__reference-status {
  display: flex;
  flex: none;
  justify-content: space-between;
  align-items: center;
  min-height: 34px;
  padding: 4px 14px;
  border-bottom: 1px solid var(--color-border-muted);
  background: var(--color-surface-base);
  color: var(--color-text-secondary);
  font-size: .8rem;
}

.continuation-workbench {
  --continuation-pane-header-height: 54px;

  display: flex;
  flex: 1 1 auto;
  flex-direction: column;
  width: 100%;
  min-width: 0;
  min-height: 0;
  overflow: hidden;
}

.continuation-workbench__toolbar,
.continuation-workbench__tools {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.continuation-workbench__toolbar {
  flex: none;
  gap: 10px;
  min-height: 53px;
  padding: 7px clamp(12px, 1.5vw, 24px);
  border-bottom: 1px solid var(--color-border-muted);
  background: var(--color-surface-base);
}

.continuation-workbench__stages {
  --product-segmented-tabs-border: transparent;
  --product-segmented-tabs-background: var(--color-surface-neutral-muted);
  --product-segmented-tabs-tab-font-size: .82rem;
  --product-segmented-tabs-tab-font-weight: 580;
  --product-segmented-tabs-tab-padding: 6px 11px;
  --product-segmented-tabs-tab-radius: 5px;
  --product-segmented-tabs-active-text: var(--color-text-brand);
  --product-segmented-tabs-active-font-weight: 680;
  --product-segmented-tabs-active-shadow: 0 1px 3px var(--shadow-soft);

  flex: none;
}

.continuation-workbench__references {
  padding-inline-start: 10px;
  border-inline-start: 1px solid var(--color-border-muted);
}

.continuation-workbench__actions {
  justify-content: flex-end;
  margin-inline-start: auto;
}

.continuation-workbench__save-state {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin-inline-end: 5px;
  color: var(--color-text-secondary);
  font-size: .77rem;
  white-space: nowrap;
}

.continuation-workbench__save-state[data-dirty="true"] {
  color: var(--color-text-brand);
}

.continuation-workbench__panes {
  --product-three-pane-pane-background: var(--color-surface-base);
}

.continuation-workbench__mobile-button,
.continuation-workbench__mobile-toolbar {
  display: none;
}

.continuation-workbench__status {
  flex: none;
  padding: 6px 12px;
  border-bottom: 1px solid var(--color-border-muted);
  background: var(--color-surface-base);
}

.continuation-workbench__job {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  min-height: 28px;
  color: var(--color-text-secondary);
  font-size: .8rem;
}

.continuation-workbench__job span {
  min-width: 0;
}

.continuation-workbench__job-progress {
  flex: 0 1 145px;
}

.continuation-workbench__job button {
  flex: none;
}

.continuation-workbench__loading {
  flex: 1 1 auto;
}

.continuation-workbench__script,
.continuation-workbench__inspector {
  display: flex;
  flex: 1 1 auto;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
}

.continuation-workbench__script {
  background: var(--color-surface-page);
}

.continuation-workbench__inspector-tabs {
  --product-segmented-tabs-tab-padding: 9px 10px;
  --product-segmented-tabs-tab-font-size: .82rem;
  --product-segmented-tabs-tab-font-weight: 620;

  flex: none;
  padding-inline: 14px;
}

.continuation-workbench__section-bar {
  display: flex;
  flex: none;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  min-height: var(--continuation-pane-header-height);
  padding: 8px 16px;
  border-bottom: 1px solid var(--color-border-muted);
  background: var(--color-surface-base);
}

.continuation-workbench__section-bar h2 {
  margin: 0;
  color: var(--color-text-heading);
  font-size: .96rem;
  font-weight: 650;
}

.continuation-workbench__script-body,
.continuation-workbench__inspector-content {
  display: grid;
  flex: 1 1 auto;
  align-content: start;
  min-width: 0;
  min-height: 0;
  overflow-y: auto;
  scrollbar-gutter: stable;
}

.continuation-workbench__script-body {
  --color-surface-input: var(--color-surface-base);

  gap: 17px;
  width: min(100%, 830px);
  margin-inline: auto;
  padding: clamp(18px, 3vw, 38px);
}

.continuation-workbench__field {
  margin-bottom: 0;
}

.continuation-workbench__script-text {
  --ui-textarea-panel-line-height: 1.75;
}

.continuation-workbench__script-next {
  margin: 0;
  color: var(--color-text-secondary);
  font-size: .84rem;
  line-height: 1.55;
}

.continuation-workbench__inspector-content {
  gap: 18px;
  padding: 16px 16px 20px;
}

.continuation-workbench__inspector-footer {
  display: grid;
  gap: 8px;
  flex: none;
  padding: 11px 16px;
  border-top: 1px solid var(--color-border-muted);
  background: var(--color-surface-base);
}

.continuation-workbench__typesetting {
  display: grid;
  gap: 12px;
  padding-top: 16px;
  border-top: 1px solid var(--color-border-muted);
}

.continuation-workbench__typesetting > button {
  justify-self: start;
}

.continuation-workbench__number-fields {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}

.continuation-workbench__source {
  display: grid;
  justify-items: start;
  gap: 10px;
  padding: 14px 0 0;
  border-top: 1px solid var(--color-border-muted);
}

.continuation-workbench__source figure {
  display: grid;
  gap: 5px;
  width: 100%;
  margin: 0;
}

.continuation-workbench__source img {
  width: 100%;
  height: 166px;
  border-radius: 5px;
  background: var(--color-surface-quiet);
  object-fit: contain;
}

.continuation-workbench__source figcaption,
.continuation-workbench__source p {
  margin: 0;
  color: var(--color-text-secondary);
  font-size: .8rem;
  line-height: 1.5;
}

.continuation-workbench__page-status {
  flex: none;
  margin-inline-start: auto;
  padding: 3px 8px;
  border-radius: 5px;
  background: var(--color-surface-neutral-muted);
  color: var(--color-text-secondary);
  font-size: .73rem;
}

.continuation-workbench__page-status[data-tone="primary"] {
  background: var(--color-focus-brand-soft);
  color: var(--color-text-brand);
}

.continuation-workbench__page-status[data-tone="warning"] {
  background: var(--color-status-warning-surface-soft);
}

.continuation-workbench__page-status[data-tone="danger"] {
  background: var(--color-surface-danger-soft);
  color: var(--color-text-danger);
}

@media (--breakpoint-lg-down) {
  .continuation-workbench__mobile-button {
    display: inline-flex;
  }

  .continuation-workbench__mobile-toolbar {
    display: flex;
  }

  .continuation-workbench__mobile-toolbar button[aria-expanded="true"] {
    background: var(--color-focus-brand-soft);
    color: var(--color-text-brand);
  }
}

@media (--breakpoint-md-down) {
  .continuation-workbench__toolbar {
    column-gap: 6px;
  }

  .continuation-workbench__stages {
    flex: 1 0 100%;
  }

  .continuation-workbench__references {
    padding-inline-start: 0;
    border-inline-start: 0;
  }
}

@media (--breakpoint-sm-down) {
  .continuation-workbench__toolbar {
    --ui-button-sm-padding: 7px;

    row-gap: 5px;
  }

  .continuation-workbench__stages {
    --product-segmented-tabs-tab-padding: 6px 7px;
    --product-segmented-tabs-tab-gap: 4px;
  }

  .continuation-workbench__save-state,
  .continuation-workbench__tool-label {
    display: none;
  }
}
</style>
