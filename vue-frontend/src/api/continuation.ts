import { downloadBlob } from './download'
import {
  activateV2ContinuationImage,
  adoptV2ContinuationFormImage,
  clearV2Continuation,
  createV2ContinuationCharacter,
  createV2ContinuationForm,
  createV2ContinuationJob,
  deleteV2ContinuationCharacter,
  deleteV2ContinuationForm,
  deleteV2ContinuationReference,
  getV2Continuation,
  listV2ContinuationForms,
  openV2ContinuationTypesetting,
  setV2ContinuationReferences,
  startV2ContinuationEpisode,
  syncV2Continuation,
  updateV2ContinuationCharacter,
  updateV2ContinuationForm,
  updateV2ContinuationPage,
  updateV2ContinuationProject,
  updateV2ContinuationScript,
  uploadV2ContinuationReference,
  type V2ContinuationCharacter,
  type V2ContinuationForm,
  type V2ContinuationPage,
  type V2ContinuationSceneReference,
  type V2ContinuationArtworkBox,
  type V2ContinuationProject,
  type V2ContinuationScriptAlternative,
} from '@/api/v2/continuation'
import { listInsightChapters, listInsightPages } from '@/api/v2/insight'

export { openV2ContinuationTypesetting as openContinuationTypesetting }
export type { V2ContinuationPanel, V2ContinuationSceneReference } from '@/api/v2/continuation'

export interface CharacterForm {
  snapshot: V2ContinuationForm
  form_id: string
  form_name: string
  description: string
  reference_image: string
  enabled?: boolean
}

export interface CharacterProfile {
  name: string
  aliases: string[]
  description: string
  forms: CharacterForm[]
  reference_image: string
  enabled?: boolean
}

export interface CharacterProfilePage {
  items: CharacterProfile[]
  nextCursor: number | null
}

export interface ChapterScript {
  chapter_title: string
  page_count: number
  script_text: string
  generated_at: string
}

export interface PageContent {
  page_number: number
  continuity_text: string
  story_text: string
  dialogue_text: string
  characters: string[]
  final_prompt: string
  drawing_notes?: string
  scene?: string
  outfit_changes?: V2ContinuationPage['payload']['outfitChanges']
  lettering?: V2ContinuationPage['payload']['lettering']
  panels?: V2ContinuationPage['payload']['panels']
  reading_order?: V2ContinuationPage['payload']['readingOrder']
  character_form_ids?: Record<string, string>
  cast_references?: V2ContinuationPage['castReferences']
  image_url: string
  image_versions: V2ContinuationPage['imageVersions']
  review_redraws_remaining?: number
  lettering_pending?: boolean
  status: 'pending' | 'generating' | 'generated' | 'stale' | 'failed'
}

export interface SavedContinuationData {
  project: V2ContinuationProject | null
  episode?: number
  image_size?: string
  script: ChapterScript | null
  script_alternatives?: V2ContinuationScriptAlternative[]
  pages: PageContent[]
  config: {
    page_count?: number
    style_reference_pages?: number
    continuation_direction?: string
    source_page?: number
    editable_dialogue?: boolean
  } | null
  reference_tokens: string[]
  scene_references: V2ContinuationSceneReference[]
  has_data: boolean
}

interface ContinuationPreparation {
  ready: boolean
  message: string
  missing?: string[]
  saved_data: SavedContinuationData
}

export type SyncContinuationResponse = ContinuationPreparation

export const continuationPrerequisiteLabels: Record<string, string> = {
  analysis: '漫画分析',
  timeline: '时间线',
}

export interface MangaImageInfo {
  token: string
  page_number: number
  path: string
  has_image: boolean
  is_placeholder?: boolean
  label?: string
}

export interface CharacterFormInfo {
  token: string
  character_name: string
  form_id: string
  form_name: string
  path: string
  has_image: boolean
  is_placeholder?: boolean
  label?: string
}

export interface OriginalReferenceImages {
  original_images: MangaImageInfo[]
  original_cursor: number
}

export interface AvailableImages extends OriginalReferenceImages {
  continuation_images: MangaImageInfo[]
  character_forms: CharacterFormInfo[]
  character_forms_cursor: number | null
}

const FORM_PAGE_SIZE = 100

function activeImage(page: V2ContinuationPage) {
  return page.imageVersions.find(version => version.active)
}

function mapPage(page: V2ContinuationPage): PageContent {
  const payload = page.payload
  const currentImage = activeImage(page)
  const rawStatus = payload.status
  return {
    page_number: page.ordinal,
    continuity_text: payload.continuityText,
    story_text: payload.storyText,
    dialogue_text: payload.dialogueText,
    characters: [...payload.characters],
    final_prompt: payload.finalPrompt,
    drawing_notes: payload.drawingNotes,
    scene: payload.scene,
    outfit_changes: payload.outfitChanges,
    lettering: payload.lettering,
    panels: payload.panels,
    reading_order: payload.readingOrder,
    character_form_ids: payload.characterFormIds,
    cast_references: page.castReferences,
    image_url: currentImage?.assetUrl ?? '',
    image_versions: page.imageVersions,
    review_redraws_remaining: page.reviewRedrawsRemaining,
    lettering_pending: page.letteringPending,
    status: Boolean(payload.staleReason) || rawStatus === 'stale'
      ? 'stale'
      : rawStatus === 'ready'
        ? 'generated'
        : rawStatus === 'failed'
          ? 'failed'
          : rawStatus === 'generating'
            ? 'generating'
            : 'pending',
  }
}

function pagePayload(page: PageContent): V2ContinuationPage['payload'] {
  return {
    continuityText: page.continuity_text,
    storyText: page.story_text,
    dialogueText: page.dialogue_text,
    characters: page.characters,
    finalPrompt: page.final_prompt,
    drawingNotes: page.drawing_notes,
    scene: page.scene,
    outfitChanges: page.outfit_changes,
    lettering: page.lettering?.filter(line => line.text.trim()),
    panels: page.panels?.map(panel => ({ ...panel, dialogue: panel.dialogue.filter(line => line.text.trim()) })),
    readingOrder: page.reading_order,
    characterFormIds: page.character_form_ids,
    status: page.status === 'generated' ? 'ready' : page.status,
  }
}

function mapScript(project: V2ContinuationProject): ChapterScript | null {
  if (!project.script) return null
  return {
    chapter_title: `续写第 ${project.episode ?? 1} 话`,
    page_count: project.config.pageCount,
    script_text: project.script.content,
    generated_at: '',
  }
}

function savedData(project: V2ContinuationProject | null): SavedContinuationData {
  return {
    project,
    episode: project?.episode,
    image_size: project?.imageSize,
    script: project ? mapScript(project) : null,
    script_alternatives: project?.scriptAlternatives ?? [],
    pages: project?.pages.map(mapPage) ?? [],
    config: project
      ? {
          page_count: project.config.pageCount,
          style_reference_pages: project.config.styleReferencePages,
          continuation_direction: project.config.direction,
          source_page: project.config.sourcePage,
          editable_dialogue: project.config.editableDialogue,
        }
      : null,
    reference_tokens: project?.referenceAssets.map(asset => asset.assetId) ?? [],
    scene_references: project?.sceneReferences ?? [],
    has_data: Boolean(project),
  }
}

function characterFor(project: V2ContinuationProject, name: string): V2ContinuationCharacter {
  const character = project.characters.find(item => item.name === name)
  if (!character) throw new Error(`角色不存在：${name}`)
  return character
}

function formReference(form: V2ContinuationForm) {
  if (form.adoptedAssetId) {
    // Older episodes inherited the adopted asset without its version row.
    const adopted = form.imageVersions.find(version => version.assetId === form.adoptedAssetId)
    const url = adopted?.assetUrl ?? `/api/v2/assets/${form.adoptedAssetId}`
    return { id: form.adoptedAssetId, url, thumbnail: adopted?.thumbnailUrl ?? url }
  }
  return { id: form.referenceAssetId, url: form.referenceAssetUrl, thumbnail: form.referenceThumbnailUrl }
}

function mapForm(form: V2ContinuationForm): CharacterForm {
  return {
    snapshot: form,
    form_id: form.formId,
    form_name: form.name,
    description: String(form.payload.description ?? ''),
    reference_image: formReference(form).url ?? '',
    enabled: form.payload.enabled !== false,
  }
}

function mapCharacter(
  character: V2ContinuationCharacter,
  forms: V2ContinuationForm[]
): CharacterProfile {
  const characterForms = forms.filter(form => form.characterId === character.characterId)
  const mapped = characterForms.map(mapForm)
  return {
    name: character.name,
    aliases: character.aliases,
    description: String(character.payload.description ?? ''),
    forms: mapped,
    reference_image: mapped.find(form => form.reference_image)?.reference_image ?? '',
    enabled: character.enabled,
  }
}

export async function prepareContinuation(bookId: string): Promise<ContinuationPreparation> {
  let state = await getV2Continuation(bookId)
  if (state.ready && !state.project) {
    const project = await syncV2Continuation(bookId)
    state = { ...state, project }
  }
  return {
    ready: state.ready,
    message: state.ready ? '续写数据已就绪' : '请先在漫画分析中准备续写资料。',
    missing: state.missing,
    saved_data: savedData(state.project),
  }
}

export async function syncContinuationAnalysis(bookId: string, draft: V2ContinuationProject | null): Promise<SyncContinuationResponse> {
  const project = await syncV2Continuation(bookId, draft)
  return {
    ready: true,
    message: '分析数据同步完成',
    saved_data: savedData(project),
  }
}

export async function getCharacters(
  project: V2ContinuationProject,
  cursor = 0,
): Promise<CharacterProfilePage> {
  const forms = await listV2ContinuationForms(project.projectId, {
    cursor,
    limit: FORM_PAGE_SIZE,
  })
  return {
    items: project.characters.map(character => mapCharacter(character, forms.items)),
    nextCursor: forms.nextCursor,
  }
}

export async function addCharacter(
  project: V2ContinuationProject,
  data: { name: string; aliases?: string[]; description?: string }
): Promise<CharacterProfile> {
  const created = await createV2ContinuationCharacter(project.projectId, {
    name: data.name,
    aliases: data.aliases ?? [],
    enabled: true,
    payload: { description: data.description ?? '' },
  })
  return mapCharacter(created, [])
}

export async function deleteCharacter(project: V2ContinuationProject, characterName: string): Promise<void> {
  const character = characterFor(project, characterName)
  await deleteV2ContinuationCharacter(character.characterId, character.revision)
}

export async function updateCharacterInfo(
  project: V2ContinuationProject,
  characterName: string,
  data: { name?: string; aliases?: string[]; enabled?: boolean }
): Promise<CharacterProfile> {
  const character = characterFor(project, characterName)
  const updated = await updateV2ContinuationCharacter(character.characterId, {
    baseRevision: character.revision,
    name: data.name ?? character.name,
    aliases: data.aliases ?? character.aliases,
    enabled: data.enabled ?? character.enabled,
    payload: character.payload,
  })
  return mapCharacter(updated, [])
}

export async function addCharacterForm(
  project: V2ContinuationProject,
  characterName: string,
  data: { form_name: string; description?: string }
): Promise<CharacterForm> {
  const character = characterFor(project, characterName)
  const form = await createV2ContinuationForm(character.characterId, {
    name: data.form_name,
    payload: {
      description: data.description ?? '',
      enabled: true,
    },
  })
  return mapForm(form)
}

export async function updateCharacterForm(
  form: V2ContinuationForm,
  data: { form_name?: string; description?: string }
): Promise<void> {
  await updateV2ContinuationForm(form.formId, {
    baseRevision: form.revision,
    name: data.form_name ?? form.name,
    payload: {
      ...form.payload,
      ...(data.description !== undefined ? { description: data.description } : {}),
    },
  })
}

export async function deleteCharacterForm(
  form: V2ContinuationForm
): Promise<void> {
  await deleteV2ContinuationForm(form.formId, form.revision)
}

export async function toggleFormEnabled(
  form: V2ContinuationForm,
  enabled: boolean
): Promise<void> {
  await updateV2ContinuationForm(form.formId, {
    baseRevision: form.revision,
    name: form.name,
    payload: { ...form.payload, enabled },
  })
}

export async function uploadFormImage(
  form: V2ContinuationForm,
  file: File
): Promise<string | null> {
  const updated = await uploadV2ContinuationReference(form.formId, form.revision, file)
  return updated.referenceAssetUrl ?? null
}

export async function deleteFormImage(
  form: V2ContinuationForm
): Promise<void> {
  await deleteV2ContinuationReference(form.formId, form.revision)
}

export async function generateFormOrtho(
  project: V2ContinuationProject,
  form: V2ContinuationForm,
  sourceImage: File
): Promise<string> {
  await uploadV2ContinuationReference(form.formId, form.revision, sourceImage)
  const accepted = await createV2ContinuationJob(project, {
    kind: 'character_sheet',
    formId: form.formId,
  })
  return accepted.jobIds[0]
}

export async function setFormReference(
  form: V2ContinuationForm,
  imagePath: string
): Promise<void> {
  const version = form.imageVersions.find(
    item => item.assetUrl === imagePath || item.assetId === imagePath
  )
  if (!version) throw new Error('未找到生成结果版本')
  await adoptV2ContinuationFormImage(form.formId, version.version, form.revision)
}

export async function saveScript(project: V2ContinuationProject, script: ChapterScript): Promise<ChapterScript> {
  const updated = await updateV2ContinuationScript(
    project.projectId,
    project.script?.revision ?? 0,
    script.script_text
  )
  if (!updated) throw new Error('未能保存续写脚本')
  project.script = updated
  return { ...script, page_count: project.config.pageCount, script_text: updated.content }
}

export async function savePage(project: V2ContinuationProject, page: PageContent): Promise<PageContent> {
  const index = project.pages.findIndex(item => item.ordinal === page.page_number)
  const stored = project.pages[index]
  if (!stored) throw new Error(`第 ${page.page_number} 页已不存在，当前修改尚未保存`)
  const updated = await updateV2ContinuationPage(stored.continuationPageId, stored.revision, pagePayload(page))
  project.pages[index] = updated
  return mapPage(updated)
}

export async function saveConfig(
  project: V2ContinuationProject,
  config: {
    page_count: number
    style_reference_pages: number
    continuation_direction: string
    source_page?: number
    editable_dialogue?: boolean
  }
): Promise<void> {
  const result = await updateV2ContinuationProject(project.projectId, project.revision, {
    pageCount: config.page_count,
    styleReferencePages: config.style_reference_pages,
    direction: config.continuation_direction,
    ...(config.source_page !== undefined ? { sourcePage: config.source_page } : {}),
    ...(config.editable_dialogue !== undefined ? { editableDialogue: config.editable_dialogue } : {}),
  })
  project.revision = result.revision
  project.config = result.config
  project.pages = project.pages.filter(page => page.ordinal <= config.page_count)
}

export async function saveScriptAlternatives(
  project: V2ContinuationProject, alternatives: V2ContinuationScriptAlternative[],
): Promise<V2ContinuationScriptAlternative[]> {
  const result = await updateV2ContinuationProject(project.projectId, project.revision, project.config, alternatives)
  project.revision = result.revision
  return result.scriptAlternatives ?? []
}

export async function clearContinuationData(project: V2ContinuationProject): Promise<void> {
  await clearV2Continuation(project)
}

export async function regeneratePageImage(
  project: V2ContinuationProject,
  pageNumber: number,
): Promise<string> {
  const accepted = await createV2ContinuationJob(project, {
    kind: 'images',
    ordinals: [pageNumber],
  })
  return accepted.jobIds[0]
}

export async function createContinuationExportJob(
  project: V2ContinuationProject,
  format: 'pdf' | 'zip'
): Promise<string> {
  const accepted = await createV2ContinuationJob(project, { kind: 'export', format })
  return accepted.jobIds[0]
}

export async function downloadContinuationExport(
  assetId: string,
  bookId: string,
  format: 'pdf' | 'zip'
): Promise<Blob> {
  const { blob } = await downloadBlob({
    url: `/api/v2/assets/${assetId}`,
    fallbackFilename:
      format === 'pdf' ? `${bookId}.continuation.pdf` : `${bookId}.continuation-images.zip`,
    fallbackErrorMessage: '导出失败',
  })
  return blob
}

export async function getAvailableImages(
  project: V2ContinuationProject,
): Promise<AvailableImages> {
  const [originalImages, forms] = await Promise.all([
    getOriginalReferenceImages(project.bookId),
    loadMoreAvailableCharacterForms(project, 0),
  ])
  return {
    ...originalImages,
    continuation_images: project.pages.flatMap(page => {
      const image = activeImage(page)
      return image
        ? [
            {
              token: image.assetId,
              page_number: page.ordinal,
              path: image.thumbnailUrl,
              has_image: true,
              label: `续写第 ${page.ordinal} 页`,
            },
          ]
        : []
    }),
    character_forms: forms.character_forms,
    character_forms_cursor: forms.next_cursor,
  }
}

export async function getOriginalReferenceImages(
  bookId: string,
  requestedCursor?: number,
): Promise<OriginalReferenceImages> {
  const chapterPage = await listInsightChapters(bookId)
  const totalOriginalPages = chapterPage.items.reduce(
    (total, chapter) => total + chapter.pageCount,
    0
  )
  const cursor = requestedCursor ?? Math.max(0, totalOriginalPages - 100)
  const sourcePage = await listInsightPages(bookId, { cursor, limit: 100 })
  return {
    original_images: sourcePage.items.map(page => ({
      token: page.sourceAssetId,
      page_number: page.displayPageNumber,
      path: page.thumbnailUrl ?? '',
      has_image: Boolean(page.thumbnailUrl),
      is_placeholder: !page.thumbnailUrl,
      label: `原作第 ${page.displayPageNumber} 页`,
    })),
    original_cursor: cursor,
  }
}

function mapAvailableCharacterForms(
  project: V2ContinuationProject,
  forms: V2ContinuationForm[],
): CharacterFormInfo[] {
  return forms.flatMap(form => {
      const { id, thumbnail: path } = formReference(form)
      return path
        ? [
            {
              token: id ?? '',
              character_name:
                project.characters.find(character => character.characterId === form.characterId)
                  ?.name ?? '',
              form_id: form.formId,
              form_name: form.name,
              path,
              has_image: true,
            },
          ]
        : []
  })
}

export async function loadMoreAvailableCharacterForms(
  project: V2ContinuationProject,
  cursor: number,
): Promise<{ character_forms: CharacterFormInfo[]; next_cursor: number | null }> {
  const forms = await listV2ContinuationForms(project.projectId, {
    cursor,
    limit: FORM_PAGE_SIZE,
  })
  return {
    character_forms: mapAvailableCharacterForms(project, forms.items),
    next_cursor: forms.nextCursor,
  }
}

export async function generateContinuationScript(project: V2ContinuationProject): Promise<string> {
  const accepted = await createV2ContinuationJob(project, { kind: 'script' })
  return accepted.jobIds[0]
}

export async function generateAllPageDetails(project: V2ContinuationProject): Promise<string> {
  const accepted = await createV2ContinuationJob(project, { kind: 'pages' })
  return accepted.jobIds[0]
}

export async function generateAllPageImages(project: V2ContinuationProject, ordinals?: number[]): Promise<string> {
  const accepted = await createV2ContinuationJob(project, {
    kind: 'images',
    ...(ordinals ? { ordinals } : {}),
  })
  return accepted.jobIds[0]
}

export async function generateContinuationChapter(project: V2ContinuationProject): Promise<string> {
  const accepted = await createV2ContinuationJob(project, { kind: 'chapter' })
  return accepted.jobIds[0]
}

export async function redrawContinuationRegion(
  project: V2ContinuationProject, page: number, redraw: { box: V2ContinuationArtworkBox; instruction: string; version: number },
): Promise<string> {
  const accepted = await createV2ContinuationJob(project, { kind: 'images', ordinals: [page], redraw })
  return accepted.jobIds[0]
}

export async function startNextContinuationEpisode(project: V2ContinuationProject): Promise<void> {
  await startV2ContinuationEpisode(project.bookId, project.revision, project.projectId)
}

export async function findContinuationReferences(project: V2ContinuationProject): Promise<string> {
  const accepted = await createV2ContinuationJob(project, { kind: 'references' })
  return accepted.jobIds[0]
}

export async function setContinuationReferenceTokens(
  project: V2ContinuationProject,
  assetIds: string[],
  sceneReferences?: V2ContinuationSceneReference[],
): Promise<void> {
  const result = await setV2ContinuationReferences(project.projectId, project.revision, assetIds, sceneReferences)
  project.revision = result.revision
}

export async function reviewContinuationImages(
  project: V2ContinuationProject, ordinals?: number[], version?: number,
): Promise<string> {
  const accepted = await createV2ContinuationJob(project, { kind: 'review', ordinals, version })
  return accepted.jobIds[0]
}

export async function repairReviewedContinuationImages(project: V2ContinuationProject, ordinals: number[]): Promise<string> {
  const accepted = await createV2ContinuationJob(project, { kind: 'repair', ordinals })
  return accepted.jobIds[0]
}

export async function activatePageImageVersion(
  project: V2ContinuationProject,
  pageNumber: number,
  version: number
): Promise<void> {
  const page = project.pages.find(item => item.ordinal === pageNumber)
  if (!page?.imageVersions.some(item => item.version === version)) {
    throw new Error('未找到要采用的图片版本')
  }
  await activateV2ContinuationImage(page.continuationPageId, version, page.revision)
}
