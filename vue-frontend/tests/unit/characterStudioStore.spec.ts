import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import type { CharacterStudioChatStreamEvent } from '@/api/characterStudio'
import type {
  CharacterStudioAgentPatchV2,
  CharacterStudioChatSession,
  CharacterStudioDocument,
} from '@/types/characterStudio'
import { buildCharacterStudioGreetingOptions } from '@/utils/characterStudioGreetings'
import { deepClone } from '@/utils/deepClone'
import { uploadV2StudioAsset } from '@/api/v2/studio'

vi.mock('@/api/v2/studio', () => ({ uploadV2StudioAsset: vi.fn() }))

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((nextResolve, nextReject) => {
    resolve = nextResolve
    reject = nextReject
  })
  return { promise, resolve, reject }
}

const demoDocument: CharacterStudioDocument = {
  id: 'doc_alpha',
  bookId: 'book-demo',
  revision: 1,
  avatarAssetId: null,
  avatarUrl: null,
  createdAt: '2026-05-15T00:00:00',
  updatedAt: '2026-05-15T00:00:00',
  origin: { type: 'manual', source_character: null },
  status: {
    is_favorite: false,
    frozen_sections: [],
    last_diagnostics: null,
    last_validated_at: null,
  },
  meta: {
    title: '阿尔法',
    tags: ['主角'],
  },
  identity: {
    name: '阿尔法',
    aliases: [],
    description: '测试角色',
    personality: '沉稳',
    scenario: '测试场景',
  },
  coreMessages: {
    first_message: '我是阿尔法。',
    message_example: '<START>',
    alternate_greetings: [],
    system_prompt: '保持角色设定一致。',
    post_history_instructions: '',
    creator_notes: '',
    character_version: '2.0.0',
  },
  lorebook: { name: '阿尔法世界书', entries: [] },
  regexScripts: [],
  stateTasks: [],
  exportArtifacts: {},
}

const structuredDocument: CharacterStudioDocument = {
  ...deepClone(demoDocument),
  lorebook: {
    name: '阿尔法世界书',
    entries: [
      {
        id: 'entry_root',
        comment: '根条目',
        keys: ['阿尔法'],
        secondary_keys: [],
        content: '根条目内容',
        enabled: true,
        constant: false,
        selective: true,
        priority: 100,
        position: 'before_char',
        depth: 4,
        probability: 100,
        prevent_recursion: true,
        use_regex: false,
        match_persona_description: true,
        match_character_description: true,
        match_character_personality: true,
        match_character_depth_prompt: true,
        match_scenario: true,
        children: [
          {
            id: 'entry_child',
            comment: '子条目',
            keys: ['测试'],
            secondary_keys: [],
            content: '子条目内容',
            enabled: true,
            constant: false,
            selective: true,
            priority: 80,
            position: 'before_char',
            depth: 3,
            probability: 100,
            prevent_recursion: true,
            use_regex: false,
            match_persona_description: true,
            match_character_description: true,
            match_character_personality: true,
            match_character_depth_prompt: true,
            match_scenario: true,
            children: [],
          },
        ],
      },
    ],
  },
  regexScripts: [
    {
      id: 'regex_alpha',
      scriptName: '初始脚本',
      findRegex: '初始内容',
      replaceString: '新内容',
      placement: [2],
      markdownOnly: false,
      promptOnly: false,
      runOnEdit: true,
      disabled: false,
    },
  ],
  stateTasks: [
    {
      id: 'task_alpha',
      name: '初始化任务',
      triggerTiming: 'initialization',
      interval: 0,
      commands: "<<taskjs>>\nawait STscript('/setvar key=trust_score 20');\n<</taskjs>>",
      disabled: false,
    },
  ],
}

const candidateDocument: CharacterStudioDocument = {
  ...demoDocument,
  id: 'doc_candidate',
  origin: { type: 'analysis', source_character: '候选角色' },
  meta: { ...demoDocument.meta, title: '候选角色', tags: [] },
  identity: {
    ...demoDocument.identity,
    name: '候选角色',
    aliases: [],
    description: '',
    personality: '',
    scenario: '',
  },
  coreMessages: { ...demoDocument.coreMessages, first_message: '', alternate_greetings: [] },
  lorebook: { name: '候选角色世界书', entries: [] },
  regexScripts: [],
  stateTasks: [],
}

const getCharacterStudioIndexMock = vi.fn().mockResolvedValue({
  book_id: 'book-demo',
  documents: [
    {
      id: 'doc_alpha',
      title: '阿尔法',
      origin: 'manual',
      source_character: null,
      updated_at: '2026-05-15T00:00:00',
      tags: ['主角'],
      is_favorite: false,
      has_avatar: false,
    },
  ],
  candidates: [
    {
      id: 'candidate-alpha',
      name: '阿尔法',
      aliases: [],
      first_appearance_page: 1,
      key_moment_count: 2,
      related_page_count: 1,
      related_page_numbers: [1],
      profile: '怕黑',
    },
  ],
  count: 1,
  has_timeline: true,
})

const getCharacterStudioDocumentMock = vi.fn().mockResolvedValue(demoDocument)

const saveCharacterStudioDocumentMock = vi
  .fn()
  .mockImplementation(async (_docId: string, payload: Record<string, unknown>) => ({
    ...demoDocument,
    ...payload,
    updatedAt: new Date().toISOString(),
    meta: {
      ...demoDocument.meta,
      ...((payload.meta as Record<string, unknown> | undefined) || {}),
    },
  }))

const createCharacterStudioDocumentMock = vi.fn().mockResolvedValue(candidateDocument)
const deleteCharacterStudioDocumentMock = vi.fn().mockResolvedValue(undefined)
const generateCharacterStudioSectionMock = vi.fn()
const getCharacterStudioChatStateMock = vi.fn()
const createCharacterStudioChatSessionMock = vi.fn()
const switchCharacterStudioChatSessionMock = vi.fn()
const deleteCharacterStudioChatSessionMock = vi.fn()
const abortCharacterStudioChatOperationMock = vi.fn()
const streamCharacterStudioChatMessageMock = vi.fn()
const followStudioOperationMock = vi.fn()
const editCharacterStudioChatMessageMock = vi.fn()
const deleteCharacterStudioChatMessageMock = vi.fn()
const regenerateCharacterStudioChatMessageMock = vi.fn()
const summarizeCharacterStudioChatSessionMock = vi.fn()
const exportCharacterStudioChatSessionMock = vi.fn()
const importCharacterStudioChatSessionMock = vi.fn()
const getCharacterStudioChatPromptPreviewMock = vi.fn()
const importWorldbookIntoCharacterStudioDocumentMock = vi.fn()
const runCharacterStudioAgentMock = vi.fn()
const validateCharacterStudioDocumentMock = vi.fn()

const demoChatSession: CharacterStudioChatSession = {
  session_id: 'chat_alpha',
  doc_id: 'doc_alpha',
  index_revision: 2,
  revision: 4,
  generation: 1,
  title: '新对话',
  created_at: '2026-05-15T00:00:00',
  updated_at: '2026-05-15T00:00:00',
  archived_at: null,
  greeting_source: { type: 'first_message', index: 0 },
  summary_blocks: [],
  summary_through_message_id: null,
  messages: [
    {
      message_id: 'msg_opening',
      role: 'assistant',
      content: '我是阿尔法。',
      attachments: [],
      runtime_log: [],
      variables_snapshot: { trust_score: 20 },
      generation_meta: {},
      created_at: '2026-05-15T00:00:00',
      updated_at: '2026-05-15T00:00:00',
    },
  ],
  variables: { trust_score: 20 },
}

const conversationChatSession: CharacterStudioChatSession = {
  ...deepClone(demoChatSession),
  messages: [
    {
      ...deepClone(demoChatSession.messages[0]!),
      message_id: 'msg_opening',
      content: '我是阿尔法。',
      generation_meta: { kind: 'opening' },
    },
    {
      message_id: 'msg_user_1',
      role: 'user',
      content: '今天情况怎么样？',
      attachments: [],
      runtime_log: [],
      variables_snapshot: { trust_score: 20 },
      generation_meta: { original_content: '今天情况怎么样？' },
      created_at: '2026-05-15T00:01:00',
      updated_at: '2026-05-15T00:01:00',
    },
    {
      message_id: 'msg_assistant_1',
      role: 'assistant',
      content: '局势暂时稳定，但还需要继续观察。',
      attachments: [],
      runtime_log: [],
      variables_snapshot: { trust_score: 20 },
      generation_meta: {},
      created_at: '2026-05-15T00:01:05',
      updated_at: '2026-05-15T00:01:05',
    },
  ],
}

vi.mock('@/api/characterStudio', () => ({
  createCharacterStudioDocument: createCharacterStudioDocumentMock,
  deleteCharacterStudioDocument: deleteCharacterStudioDocumentMock,
  createCharacterStudioChatSession: createCharacterStudioChatSessionMock,
  switchCharacterStudioChatSession: switchCharacterStudioChatSessionMock,
  deleteCharacterStudioChatSession: deleteCharacterStudioChatSessionMock,
  abortCharacterStudioChatOperation: abortCharacterStudioChatOperationMock,
  getCharacterStudioChatState: getCharacterStudioChatStateMock,
  streamCharacterStudioChatMessage: streamCharacterStudioChatMessageMock,
  followStudioOperation: followStudioOperationMock,
  editCharacterStudioChatMessage: editCharacterStudioChatMessageMock,
  deleteCharacterStudioChatMessage: deleteCharacterStudioChatMessageMock,
  regenerateCharacterStudioChatMessage: regenerateCharacterStudioChatMessageMock,
  summarizeCharacterStudioChatSession: summarizeCharacterStudioChatSessionMock,
  exportCharacterStudioChatSession: exportCharacterStudioChatSessionMock,
  importCharacterStudioChatSession: importCharacterStudioChatSessionMock,
  getCharacterStudioChatPromptPreview: getCharacterStudioChatPromptPreviewMock,
  importWorldbookIntoCharacterStudioDocument: importWorldbookIntoCharacterStudioDocumentMock,
  runCharacterStudioAgent: runCharacterStudioAgentMock,
  validateCharacterStudioDocument: validateCharacterStudioDocumentMock,
  generateCharacterStudioSection: generateCharacterStudioSectionMock,
  getCharacterStudioIndex: getCharacterStudioIndexMock,
  getCharacterStudioDocument: getCharacterStudioDocumentMock,
  saveCharacterStudioDocument: saveCharacterStudioDocumentMock,
}))

describe('characterStudioStore', () => {
  it('saves and removes the current avatar without losing text edits', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    await store.loadWorkspace('book-demo')
    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(demoDocument))
    await store.openDocument('doc_alpha')
    store.currentDocument!.identity.description = '正在编辑的简介'
    vi.mocked(uploadV2StudioAsset).mockResolvedValueOnce({
      assetId: 'avatar-one', assetUrl: '/api/v2/assets/avatar-one',
      mimeType: 'image/png', byteSize: 20, width: 24, height: 32,
    })
    await store.updateAvatar(new File(['image'], 'avatar.png', { type: 'image/png' }))
    expect(store.currentDocument?.avatarAssetId).toBe('avatar-one')
    expect(store.currentDocument?.identity.description).toBe('正在编辑的简介')
    expect(store.documents[0]?.has_avatar).toBe(true)
    expect(store.hasUnsavedDocumentEdits).toBe(false)
    await store.updateAvatar(null)
    expect(store.currentDocument?.avatarUrl).toBeNull()
    expect(store.documents[0]?.has_avatar).toBe(false)
  })

  it('keeps the avatar when upload fails and does not apply late uploads to another character', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    await store.loadWorkspace('book-demo')
    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(demoDocument))
    await store.openDocument('doc_alpha')
    const file = new File(['image'], 'avatar.png', { type: 'image/png' })
    vi.mocked(uploadV2StudioAsset).mockRejectedValueOnce(new Error('上传失败'))
    await expect(store.updateAvatar(file)).rejects.toThrow('上传失败')
    expect(store.currentDocument?.avatarUrl).toBeNull()
    expect(store.isUploadingAvatar).toBe(false)
    const upload = deferred<Awaited<ReturnType<typeof uploadV2StudioAsset>>>()
    vi.mocked(uploadV2StudioAsset).mockReturnValueOnce(upload.promise)
    const pending = store.updateAvatar(file)
    store.currentDocument = { ...deepClone(demoDocument), id: 'another-character' }
    upload.resolve({
      assetId: 'late-avatar', assetUrl: '/api/v2/assets/late-avatar',
      mimeType: 'image/png', byteSize: 20, width: 24, height: 32,
    })
    await pending
    expect(store.currentDocument?.avatarAssetId).toBeNull()
  })

  it('ignores an old upload failure after reopening the character and starting a new upload', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    await store.loadWorkspace('book-demo')
    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(demoDocument))
    await store.openDocument('doc_alpha')
    const oldUpload = deferred<Awaited<ReturnType<typeof uploadV2StudioAsset>>>()
    vi.mocked(uploadV2StudioAsset).mockReturnValueOnce(oldUpload.promise)
    const file = new File(['image'], 'avatar.png', { type: 'image/png' })
    const oldAction = store.updateAvatar(file)
    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(demoDocument))
    await store.openDocument('doc_alpha')
    const newUpload = deferred<Awaited<ReturnType<typeof uploadV2StudioAsset>>>()
    vi.mocked(uploadV2StudioAsset).mockReturnValueOnce(newUpload.promise)
    const newAction = store.updateAvatar(file)
    oldUpload.reject(new Error('旧上传失败'))
    await oldAction
    expect(store.errorMessage).toBe('')
    expect(store.isUploadingAvatar).toBe(true)
    newUpload.resolve({
      assetId: 'new-avatar', assetUrl: '/api/v2/assets/new-avatar',
      mimeType: 'image/png', byteSize: 20, width: 24, height: 32,
    })
    await newAction
    expect(store.currentDocument?.avatarAssetId).toBe('new-avatar')
    expect(store.isUploadingAvatar).toBe(false)
  })

  it('keeps a new avatar when an earlier text save completes', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    await store.loadWorkspace('book-demo')
    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(demoDocument))
    await store.openDocument('doc_alpha')
    store.currentDocument!.identity.description = '并发保存的简介'
    const textSnapshot = deepClone(store.currentDocument!)
    const textSave = deferred<CharacterStudioDocument>()
    saveCharacterStudioDocumentMock.mockReturnValueOnce(textSave.promise)
    const saving = store.persistCurrentDocument()
    vi.mocked(uploadV2StudioAsset).mockResolvedValueOnce({
      assetId: 'concurrent-avatar', assetUrl: '/api/v2/assets/concurrent-avatar',
      mimeType: 'image/png', byteSize: 20, width: 24, height: 32,
    })
    const upload = store.updateAvatar(new File(['image'], 'avatar.png', { type: 'image/png' }))
    await Promise.resolve()
    textSave.resolve({ ...textSnapshot, revision: 2 })
    await Promise.all([saving, upload])
    expect(store.currentDocument?.avatarAssetId).toBe('concurrent-avatar')
    expect(store.currentDocument?.avatarUrl).toBe('/api/v2/assets/concurrent-avatar')
    expect(store.currentDocument?.identity.description).toBe('并发保存的简介')
    expect(store.hasUnsavedDocumentEdits).toBe(false)
  })

  beforeEach(() => {
    setActivePinia(createPinia())
    vi.useRealTimers()
    getCharacterStudioIndexMock.mockClear()
    getCharacterStudioDocumentMock.mockClear()
    saveCharacterStudioDocumentMock.mockClear()
    createCharacterStudioDocumentMock.mockClear()
    deleteCharacterStudioDocumentMock.mockClear()
    generateCharacterStudioSectionMock.mockReset()
    getCharacterStudioChatStateMock.mockReset()
    createCharacterStudioChatSessionMock.mockReset()
    switchCharacterStudioChatSessionMock.mockReset()
    deleteCharacterStudioChatSessionMock.mockReset()
    abortCharacterStudioChatOperationMock.mockReset()
    streamCharacterStudioChatMessageMock.mockReset()
    followStudioOperationMock.mockReset()
    editCharacterStudioChatMessageMock.mockReset()
    deleteCharacterStudioChatMessageMock.mockReset()
    regenerateCharacterStudioChatMessageMock.mockReset()
    summarizeCharacterStudioChatSessionMock.mockReset()
    exportCharacterStudioChatSessionMock.mockReset()
    importCharacterStudioChatSessionMock.mockReset()
    getCharacterStudioChatPromptPreviewMock.mockReset()
    importWorldbookIntoCharacterStudioDocumentMock.mockReset()
    runCharacterStudioAgentMock.mockReset()
    validateCharacterStudioDocumentMock.mockReset()
    getCharacterStudioIndexMock.mockResolvedValue({
      book_id: 'book-demo',
      documents: [
        {
          id: 'doc_alpha',
          title: '阿尔法',
          origin: 'manual',
          source_character: null,
          updated_at: '2026-05-15T00:00:00',
          tags: ['主角'],
          is_favorite: false,
          has_avatar: false,
        },
      ],
      candidates: [
        {
          id: 'candidate-alpha',
          name: '阿尔法',
          aliases: [],
          first_appearance_page: 1,
          key_moment_count: 2,
          related_page_count: 1,
          related_page_numbers: [1],
          profile: '怕黑',
        },
      ],
      count: 1,
      has_timeline: true,
    })
    getCharacterStudioDocumentMock.mockResolvedValue(demoDocument)
    getCharacterStudioChatStateMock.mockResolvedValue({
      doc_id: 'doc_alpha',
      index_revision: 2,
      active_session: demoChatSession,
      archived_sessions: [],
      available_greetings: [],
    })
  })

  it('keeps agent patch cloning on the shared clone helper', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioPatch.ts'),
      'utf8'
    )

    expect(source).toContain("import { deepClone } from '@/utils/deepClone'")
    expect(source).not.toContain('function cloneDocument')
    expect(source).not.toContain('function cloneValue')
    expect(source).not.toContain('JSON.parse(JSON.stringify')
  })

  it('applies agent set fields through an explicit document whitelist', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioPatch.ts'),
      'utf8'
    )

    expect(source).toContain('function applySetField')
    expect(source).not.toContain('type MutableCharacterStudioDocument')
    expect(source).not.toContain('function setByPath')
  })

  it('does not create missing records while traversing model-provided paths', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioPatch.ts'),
      'utf8'
    )

    expect(source).not.toContain('function ensurePathRecord')
    expect(source).not.toContain('current = current[key]')
  })

  it('keeps store snapshots on the shared clone helper', () => {
    const source = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioStore.ts'),
      'utf8'
    )

    expect(source).toContain("import { deepClone } from '@/utils/deepClone'")
    expect(source).not.toContain('function cloneDocument')
    expect(source).not.toContain('JSON.parse(JSON.stringify')
  })

  it('saves current documents without generic record payload casts', () => {
    const storeSource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioStore.ts'),
      'utf8'
    )
    const apiSource = readFileSync(resolve(process.cwd(), 'src/api/characterStudio.ts'), 'utf8')

    expect(storeSource).not.toContain('currentDocument.value as unknown as Record<string, unknown>')
    expect(apiSource).toContain('payload: CharacterStudioDocument')
  })

  it('keeps export download transport behind a Studio export helper', () => {
    const storeSource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioStore.ts'),
      'utf8'
    )
    const exportSource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioExports.ts'),
      'utf8'
    )

    expect(storeSource).toContain("from '@/stores/characterStudioExports'")
    expect(storeSource).not.toContain('downloadCharacterStudioExport')
    expect(storeSource).not.toContain('downloadCharacterStudioWorldbook')
    expect(storeSource).not.toContain('exportCharacterStudioChatSession')
    expect(storeSource).not.toContain("from '@/utils/browserDownload'")
    expect(exportSource).toContain("import { triggerBlobDownload } from '@/utils/browserDownload'")
  })

  it('keeps busy action copy behind a Studio activity helper', () => {
    const storeSource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioStore.ts'),
      'utf8'
    )
    const activitySource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioActivity.ts'),
      'utf8'
    )

    expect(storeSource).toContain("from '@/stores/characterStudioActivity'")
    expect(storeSource).toContain('getCharacterStudioActionLabel')
    expect(storeSource).toContain('hasCharacterStudioBusyAction')
    expect(storeSource).not.toContain('正在加载角色工坊')
    expect(storeSource).not.toContain('正在生成聊天回复')
    expect(storeSource).not.toContain('正在导出 V3 JSON')
    expect(activitySource).toContain('export function getCharacterStudioActionLabel')
  })

  it('keeps agent output parsing behind a Studio agent output helper', () => {
    const storeSource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioStore.ts'),
      'utf8'
    )
    const outputSource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioAgentOutput.ts'),
      'utf8'
    )

    expect(storeSource).toContain("from '@/stores/characterStudioAgentOutput'")
    expect(storeSource).toContain('parseCharacterStudioAgentOutput')
    expect(storeSource).not.toContain('```json:patch')
    expect(storeSource).not.toContain('```html')
    expect(storeSource).not.toContain('content.match')
    expect(outputSource).toContain('export function parseCharacterStudioAgentOutput')
  })

  it('rolls back the temporary agent message when the provider call fails', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    runCharacterStudioAgentMock.mockRejectedValueOnce(new Error('provider unavailable'))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    await expect(store.sendAgentMessage('请检查')).rejects.toThrow('provider unavailable')

    expect(store.agentMessages).toEqual([])
  })

  it('keeps the user and assistant agent messages after a successful reply', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    runCharacterStudioAgentMock.mockResolvedValueOnce('检查完成')

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    await store.sendAgentMessage('请检查')

    expect(store.agentMessages).toEqual([
      { role: 'user', content: '请检查' },
      { role: 'assistant', content: '检查完成' },
    ])
  })

  it('keeps chat stream message mutations behind a Studio chat session helper', () => {
    const storeSource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioStore.ts'),
      'utf8'
    )
    const chatWorkflowSource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudio/useCharacterStudioChat.ts'),
      'utf8'
    )
    const chatSessionSource = readFileSync(
      resolve(process.cwd(), 'src/stores/characterStudioChatSession.ts'),
      'utf8'
    )

    expect(storeSource).toContain("from './characterStudio/useCharacterStudioChat'")
    expect(chatWorkflowSource).toContain("from '@/stores/characterStudioChatSession'")
    expect(chatWorkflowSource).toContain('applyAssistantStreamContent')
    expect(chatWorkflowSource).toContain('findRegenerationUserMessageIndex')
    expect(chatWorkflowSource).not.toContain('lastMessage.content = event.content')
    expect(chatWorkflowSource).not.toContain('lastMessage.runtime_log = event.runtime_log')
    expect(chatWorkflowSource).not.toContain(
      'messages.findIndex(item => item.message_id === messageId)'
    )
    expect(chatSessionSource).toContain('export function applyAssistantStreamContent')
    expect(chatSessionSource).toContain('export function findRegenerationUserMessageIndex')
  })

  it('updates assistant stream content through the Studio chat session helper', async () => {
    const {
      applyAssistantStreamContent,
      findRegenerationUserMessageIndex,
    } = await import('@/stores/characterStudioChatSession')
    const session = deepClone(conversationChatSession)

    expect(applyAssistantStreamContent(session, '新的流式内容')).toBe(true)
    expect(session.messages.at(-1)?.content).toBe('新的流式内容')
    expect(findRegenerationUserMessageIndex(session.messages, 'msg_assistant_1')).toBe(1)
    expect(findRegenerationUserMessageIndex(session.messages, 'msg_user_1')).toBe(1)
    expect(findRegenerationUserMessageIndex(session.messages, 'missing')).toBe(-1)
  })

  it('loads index payload for a book', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')

    expect(store.bookId).toBe('book-demo')
    expect(store.documents).toHaveLength(1)
    expect(store.candidates).toHaveLength(1)
  })

  it('loads a document when selected', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    expect(store.currentDocument?.id).toBe('doc_alpha')
    expect(store.currentDocument?.identity.name).toBe('阿尔法')
  })

  it('rejects a document returned for a different book', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    getCharacterStudioDocumentMock.mockResolvedValueOnce({
      ...deepClone(demoDocument),
      id: 'doc_foreign',
      bookId: 'book-other',
    })

    await expect(store.openDocument('doc_foreign')).rejects.toThrow('角色文档不属于当前书籍')
    expect(store.currentDocument?.id).toBe('doc_alpha')
  })

  it('restores persisted diagnostics and invalidates them on document edits', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    const diagnosedDocument = deepClone(demoDocument) as CharacterStudioDocument
    diagnosedDocument.status.last_diagnostics = {
      valid: true,
      errors: [],
      warnings: ['待确认'],
      checks: { document: true },
    }
    diagnosedDocument.status.last_validated_at = '2026-07-01T00:00:00Z'
    getCharacterStudioDocumentMock.mockResolvedValueOnce(diagnosedDocument)

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    expect(store.diagnostics).toEqual(diagnosedDocument.status.last_diagnostics)

    store.updateCurrentDocument({
      ...store.currentDocument!,
      identity: {
        ...store.currentDocument!.identity,
        description: '诊断后发生编辑',
      },
    })
    expect(store.diagnostics).toBeNull()
    expect(store.currentDocument?.status.last_diagnostics).toBeNull()
    expect(store.currentDocument?.status.last_validated_at).toBeNull()
  })

  it('ignores stale workspace responses after a newer book load starts', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    let resolveFirst!: (value: Awaited<ReturnType<typeof getCharacterStudioIndexMock>>) => void

    getCharacterStudioIndexMock
      .mockImplementationOnce(
        () =>
          new Promise(resolve => {
            resolveFirst = resolve
          })
      )
      .mockResolvedValueOnce({
        book_id: 'book-beta',
        documents: [
          {
            id: 'doc_beta',
            title: '贝塔',
            origin: 'manual',
            source_character: null,
            updated_at: '2026-05-16T00:00:00',
            tags: [],
            is_favorite: false,
            has_avatar: false,
          },
        ],
        candidates: [],
        count: 1,
        has_timeline: true,
      })

    const firstLoad = store.loadWorkspace('book-alpha')
    const secondLoad = store.loadWorkspace('book-beta')
    await secondLoad

    resolveFirst({
      book_id: 'book-alpha',
      documents: [
        {
          id: 'doc_alpha',
          title: '阿尔法',
          origin: 'manual',
          source_character: null,
          updated_at: '2026-05-15T00:00:00',
          tags: [],
          is_favorite: false,
          has_avatar: false,
        },
      ],
      candidates: [],
      count: 1,
      has_timeline: true,
    })
    await firstLoad

    expect(store.bookId).toBe('book-beta')
    expect(store.documents.map(item => item.id)).toEqual(['doc_beta'])
  })

  it('ignores stale document responses after a newer document open starts', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    let resolveFirst!: (value: Awaited<ReturnType<typeof getCharacterStudioDocumentMock>>) => void
    const betaDocument: CharacterStudioDocument = {
      ...deepClone(demoDocument),
      id: 'doc_beta',
      meta: { ...demoDocument.meta, title: '贝塔' },
      identity: { ...demoDocument.identity, name: '贝塔' },
    }

    getCharacterStudioDocumentMock
      .mockImplementationOnce(
        () =>
          new Promise(resolve => {
            resolveFirst = resolve
          })
      )
      .mockResolvedValueOnce(betaDocument)

    await store.loadWorkspace('book-demo')
    const firstOpen = store.openDocument('doc_alpha')
    const secondOpen = store.openDocument('doc_beta')
    await secondOpen

    resolveFirst(deepClone(demoDocument))
    await firstOpen

    expect(store.currentDocument?.id).toBe('doc_beta')
    expect(store.currentDocument?.identity.name).toBe('贝塔')
  })

  it('loads active chat session when opening a document', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    expect(store.activeChatSession?.session_id).toBe('chat_alpha')
    expect(store.activeChatSession?.messages[0]?.content).toBe('我是阿尔法。')
    expect(store.activeChatSession?.variables.trust_score).toBe(20)
  })

  it('clears document and chat state after deleting the current document', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    getCharacterStudioIndexMock.mockResolvedValueOnce({
      book_id: 'book-demo',
      documents: [],
      candidates: [],
      count: 0,
      has_timeline: false,
    })

    await store.deleteCurrentDocument()

    expect(deleteCharacterStudioDocumentMock).toHaveBeenCalledWith('doc_alpha')
    expect(store.currentDocument).toBeNull()
    expect(store.activeChatSession).toBeNull()
    expect(store.chatIndexRevision).toBeNull()
    expect(store.archivedChatSessions).toEqual([])
  })

  it('does not start autosave loop immediately after opening a document', async () => {
    vi.useFakeTimers()
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    await vi.advanceTimersByTimeAsync(2500)

    expect(saveCharacterStudioDocumentMock).not.toHaveBeenCalled()
  })

  it('does not send an unchanged document when save is requested', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    await store.persistCurrentDocument()

    expect(saveCharacterStudioDocumentMock).not.toHaveBeenCalled()
    expect(store.isSaving).toBe(false)
  })

  it('flushes pending edits before switching documents and keeps the editor on save failure', async () => {
    vi.useFakeTimers()
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    const saving = deferred<CharacterStudioDocument>()
    const changed = deepClone(store.currentDocument!)
    changed.identity.name = '尚未自动保存的名称'
    store.updateCurrentDocument(changed)
    saveCharacterStudioDocumentMock.mockReturnValueOnce(saving.promise)
    getCharacterStudioDocumentMock.mockResolvedValueOnce({ ...deepClone(demoDocument), id: 'doc_beta' })
    getCharacterStudioChatStateMock.mockResolvedValueOnce({
      doc_id: 'doc_beta', active_session: null, archived_sessions: [], available_greetings: [],
    })
    const switched = store.openDocument('doc_beta')
    await Promise.resolve()
    await Promise.resolve()
    expect(store.currentDocument?.id).toBe('doc_alpha')
    expect(saveCharacterStudioDocumentMock).toHaveBeenCalledWith('doc_alpha', changed)
    saving.resolve({ ...changed, revision: 2 })
    await switched
    expect(store.currentDocument?.id).toBe('doc_beta')
    const second = deepClone(store.currentDocument!)
    second.identity.description = '保存失败时也要保留的内容'
    store.updateCurrentDocument(second)
    saveCharacterStudioDocumentMock.mockRejectedValueOnce(new Error('保存失败'))
    await expect(store.openDocument('doc_alpha')).rejects.toThrow('保存失败')
    expect(store.currentDocument?.id).toBe('doc_beta')
    expect(store.currentDocument?.identity.description).toBe(second.identity.description)
    expect(store.hasUnsavedDocumentEdits).toBe(true)
    await store.persistCurrentDocument()
  })

  it.each(['doc_alpha', 'doc_beta'])('keeps edits made while document %s is loading', async nextId => {
    vi.useFakeTimers()
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    const loading = deferred<CharacterStudioDocument>()
    getCharacterStudioDocumentMock.mockReturnValueOnce(loading.promise)
    getCharacterStudioChatStateMock.mockResolvedValueOnce({
      doc_id: nextId, active_session: null, archived_sessions: [], available_greetings: [],
    })
    const switching = store.openDocument(nextId)
    const draft = deepClone(store.currentDocument!)
    draft.identity.description = '切换加载期间继续输入的内容'
    store.updateCurrentDocument(draft)
    saveCharacterStudioDocumentMock.mockResolvedValueOnce({ ...draft, revision: 2 })
    loading.resolve({ ...deepClone(demoDocument), id: nextId })
    await switching
    expect(saveCharacterStudioDocumentMock).toHaveBeenCalledWith('doc_alpha', draft)
    expect(store.currentDocument?.id).toBe(nextId)
    if (nextId === 'doc_alpha') expect(store.currentDocument?.identity.description).toBe(draft.identity.description)
  })

  it('autosaves user edits only once instead of re-saving server-updated document metadata', async () => {
    vi.useFakeTimers()
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    if (!store.currentDocument) {
      throw new Error('currentDocument missing in test setup')
    }

    store.updateCurrentDocument({
      ...store.currentDocument,
      identity: {
        ...store.currentDocument.identity,
        description: '新的角色描述',
      },
    })
    getCharacterStudioIndexMock.mockClear()
    getCharacterStudioChatStateMock.mockClear()
    await vi.advanceTimersByTimeAsync(3000)

    expect(saveCharacterStudioDocumentMock).toHaveBeenCalledTimes(1)
    expect(getCharacterStudioIndexMock).not.toHaveBeenCalled()
    expect(getCharacterStudioChatStateMock).not.toHaveBeenCalled()
  })

  it('updates the library summary from the save response without reloading the workspace', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    if (!store.currentDocument) throw new Error('currentDocument missing in test setup')

    store.updateCurrentDocument({
      ...store.currentDocument,
      meta: {
        ...store.currentDocument.meta,
        title: '更新后的阿尔法',
        tags: ['主角', '已更新'],
      },
      status: {
        ...store.currentDocument.status,
        is_favorite: true,
      },
    })
    getCharacterStudioIndexMock.mockClear()

    await store.persistCurrentDocument()

    expect(getCharacterStudioIndexMock).not.toHaveBeenCalled()
    expect(store.documents[0]).toMatchObject({
      id: 'doc_alpha',
      title: '更新后的阿尔法',
      tags: ['主角', '已更新'],
      is_favorite: true,
    })
  })

  it('manual save cancels any queued autosave request', async () => {
    vi.useFakeTimers()
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    if (!store.currentDocument) {
      throw new Error('currentDocument missing in test setup')
    }

    store.updateCurrentDocument({
      ...store.currentDocument,
      identity: {
        ...store.currentDocument.identity,
        description: '准备手动保存',
      },
    })

    await store.persistCurrentDocument()
    await vi.advanceTimersByTimeAsync(2000)

    expect(saveCharacterStudioDocumentMock).toHaveBeenCalledTimes(1)
  })

  it('preserves edits made during a save and drains them through a follow-up revision', async () => {
    const firstSave = deferred<CharacterStudioDocument>()
    const secondSave = deferred<CharacterStudioDocument>()
    saveCharacterStudioDocumentMock
      .mockReset()
      .mockReturnValueOnce(firstSave.promise)
      .mockReturnValueOnce(secondSave.promise)

    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    if (!store.currentDocument) throw new Error('currentDocument missing in test setup')

    store.updateCurrentDocument({
      ...store.currentDocument,
      revision: 1,
      identity: {
        ...store.currentDocument.identity,
        description: '第一次保存的内容',
      },
    })
    const saving = store.persistCurrentDocument()
    expect(saveCharacterStudioDocumentMock).toHaveBeenCalledTimes(1)

    if (!store.currentDocument) throw new Error('currentDocument disappeared during save')
    store.updateCurrentDocument({
      ...store.currentDocument,
      identity: {
        ...store.currentDocument.identity,
        description: '保存期间继续输入的内容',
      },
    })

    const firstPayload = deepClone(
      saveCharacterStudioDocumentMock.mock.calls[0]![1] as CharacterStudioDocument
    )
    firstSave.resolve({
      ...firstPayload,
      revision: 2,
      updatedAt: '2026-05-15T00:01:00',
    })

    await vi.waitFor(() => expect(saveCharacterStudioDocumentMock).toHaveBeenCalledTimes(2))
    const secondPayload = deepClone(
      saveCharacterStudioDocumentMock.mock.calls[1]![1] as CharacterStudioDocument
    )
    expect(secondPayload.identity.description).toBe('保存期间继续输入的内容')
    expect(secondPayload.revision).toBe(2)

    secondSave.resolve({
      ...secondPayload,
      revision: 3,
      updatedAt: '2026-05-15T00:02:00',
    })
    await saving

    expect(store.currentDocument?.identity.description).toBe('保存期间继续输入的内容')
    expect(store.currentDocument?.revision).toBe(3)
    expect(store.isSaving).toBe(false)
  })

  it('saves edits made while chat state is rehydrating without leaving a stale autosave timer', async () => {
    vi.useFakeTimers()
    const chatRefresh = deferred<{
      doc_id: string
      index_revision: number
      active_session: CharacterStudioChatSession
      archived_sessions: never[]
      available_greetings: never[]
    }>()
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    if (!store.currentDocument) throw new Error('currentDocument missing in test setup')

    getCharacterStudioChatStateMock
      .mockReset()
      .mockReturnValueOnce(chatRefresh.promise)
      .mockResolvedValue({
        doc_id: 'doc_alpha',
        index_revision: 2,
        active_session: deepClone(demoChatSession),
        archived_sessions: [],
        available_greetings: [],
      })
    saveCharacterStudioDocumentMock
      .mockReset()
      .mockImplementation(async (_docId: string, payload: CharacterStudioDocument) => ({
        ...deepClone(payload),
        revision: (payload.revision || 0) + 1,
      }))

    store.updateCurrentDocument({
      ...store.currentDocument,
      coreMessages: {
        ...store.currentDocument.coreMessages,
        first_message: '保存后需要刷新聊天的开场白',
      },
    })
    const saving = store.persistCurrentDocument()
    await vi.waitFor(() => expect(getCharacterStudioChatStateMock).toHaveBeenCalledTimes(1))

    if (!store.currentDocument) throw new Error('currentDocument disappeared during rehydrate')
    store.updateCurrentDocument({
      ...store.currentDocument,
      identity: {
        ...store.currentDocument.identity,
        description: '聊天状态刷新期间继续输入的内容',
      },
    })
    chatRefresh.resolve({
      doc_id: 'doc_alpha',
      index_revision: 2,
      active_session: deepClone(demoChatSession),
      archived_sessions: [],
      available_greetings: [],
    })
    await saving
    await vi.advanceTimersByTimeAsync(1000)

    expect(saveCharacterStudioDocumentMock).toHaveBeenCalledTimes(2)
    expect(getCharacterStudioChatStateMock).toHaveBeenCalledTimes(1)
    expect(store.currentDocument?.identity.description).toBe('聊天状态刷新期间继续输入的内容')
  })

  it('clears stale document state when loading a different book workspace', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    getCharacterStudioIndexMock.mockResolvedValueOnce({
      book_id: 'book-other',
      documents: [],
      candidates: [],
      count: 0,
      has_timeline: false,
    })

    await store.loadWorkspace('book-other')

    expect(store.bookId).toBe('book-other')
    expect(store.currentDocument).toBeNull()
    expect(store.activeChatSession).toBeNull()
    expect(store.archivedChatSessions).toEqual([])
    expect(store.diagnostics).toBeNull()
    expect(store.agentMessages).toEqual([])
    expect(store.pendingAgentPatch).toBeNull()
  })

  it('does not leave the previous book lists visible when a new workspace fails', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    expect(store.documents).toHaveLength(1)
    expect(store.candidates).toHaveLength(1)
    getCharacterStudioIndexMock.mockRejectedValueOnce(new Error('加载失败'))

    await store.loadWorkspace('book-broken')

    expect(store.bookId).toBe('book-broken')
    expect(store.documents).toEqual([])
    expect(store.candidates).toEqual([])
    expect(store.hasTimeline).toBe(false)
    expect(store.errorMessage).toBe('加载失败')
  })

  it('creates a fresh active session when starting a new conversation', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    createCharacterStudioChatSessionMock.mockResolvedValueOnce({
      doc_id: 'doc_alpha',
      index_revision: 3,
      active_session: {
        ...demoChatSession,
        session_id: 'chat_beta',
        index_revision: 3,
        messages: [
          {
            ...demoChatSession.messages[0],
            message_id: 'msg_beta',
            content: '新的开场白',
          },
        ],
      },
      archived_sessions: [
        {
          session_id: 'chat_alpha',
          title: '新对话',
          revision: 4,
          generation: 1,
          message_count: 1,
          updated_at: '2026-05-15T00:00:00',
          archived_at: '2026-05-15T00:00:00',
          last_message_excerpt: '我是阿尔法。',
        },
      ],
      available_greetings: [],
    })

    await store.createChatSession()

    expect(createCharacterStudioChatSessionMock).toHaveBeenCalledWith('doc_alpha', 2, undefined)
    expect(store.activeChatSession?.session_id).toBe('chat_beta')
    expect(store.activeChatSession?.messages[0]?.content).toBe('新的开场白')
    expect(store.archivedChatSessions[0]?.session_id).toBe('chat_alpha')
  })

  it('applies an explicit empty active session from a full chat state', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    switchCharacterStudioChatSessionMock.mockResolvedValueOnce({
      doc_id: 'doc_alpha',
      index_revision: 3,
      active_session: null,
      archived_sessions: [],
      available_greetings: [],
    })

    await store.switchChatSession('chat_archived')

    expect(switchCharacterStudioChatSessionMock).toHaveBeenCalledWith(
      'doc_alpha',
      'chat_archived',
      2
    )
    expect(store.chatIndexRevision).toBe(3)
    expect(store.activeChatSession).toBeNull()
  })

  it('creates a candidate document without prefilled card content', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioIndexMock
      .mockResolvedValueOnce({
        book_id: 'book-demo',
        documents: [],
        candidates: [
          {
            id: 'candidate-role',
            name: '候选角色',
            aliases: [],
            first_appearance_page: 1,
            key_moment_count: 2,
            related_page_count: 1,
            related_page_numbers: [1],
            profile: '怕黑',
          },
        ],
        count: 0,
        has_timeline: true,
      })
      .mockResolvedValueOnce({
        book_id: 'book-demo',
        documents: [
          {
            id: 'doc_candidate',
            title: '候选角色',
            origin: 'analysis',
            source_character: '候选角色',
            updated_at: '2026-05-15T00:00:00',
            tags: [],
            is_favorite: false,
            has_avatar: false,
          },
        ],
        candidates: [],
        count: 1,
        has_timeline: true,
      })
    getCharacterStudioDocumentMock.mockResolvedValueOnce(candidateDocument)

    await store.loadWorkspace('book-demo')
    const design = { kind: 'story', nameMode: 'original', setting: '', playerRole: '', direction: '', usePages: true } as const
    const id = await store.createDocumentFromCandidate({ candidateId: 'candidate-role', design })

    expect(createCharacterStudioDocumentMock).toHaveBeenCalledWith('book-demo', {
      candidate_id: 'candidate-role',
      design,
    })
    expect(id).toBe(candidateDocument.id)
    expect(store.currentDocument?.identity.name).toBe('候选角色')
    expect(store.currentDocument?.identity.description).toBe('')
    expect(store.currentDocument?.coreMessages.first_message).toBe('')
    expect(store.currentDocument?.lorebook.entries).toEqual([])
  })

  it('shows dedicated progress copy for full card generation', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    generateCharacterStudioSectionMock.mockImplementationOnce(async () => new Promise(() => {}))
    void store.generateSection('full')
    await Promise.resolve()

    expect(store.activeActionLabel).toBe('正在补全整张角色卡')
  })

  it('flushes pending edits before generation and sends the saved revision', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    const edited = deepClone(store.currentDocument!)
    edited.identity.description = '生成前保存的描述'
    store.updateCurrentDocument(edited)
    saveCharacterStudioDocumentMock.mockResolvedValueOnce({
      ...edited,
      revision: 2,
      updatedAt: '2026-05-15T00:01:00',
    })
    generateCharacterStudioSectionMock.mockResolvedValueOnce({
      ...edited,
      revision: 3,
    })

    await store.generateSection('identity')

    expect(generateCharacterStudioSectionMock).toHaveBeenCalledWith('doc_alpha', 2, 'identity')
    expect(saveCharacterStudioDocumentMock.mock.invocationCallOrder[0]).toBeLessThan(
      generateCharacterStudioSectionMock.mock.invocationCallOrder[0]!
    )
  })

  it('preserves backend validation messages when section generation fails', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const { ApiClientError } = await import('@/api/client')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    generateCharacterStudioSectionMock.mockRejectedValueOnce(
      new ApiClientError({
        code: 'ERR_BAD_REQUEST',
        message: 'AI 生成结果缺少 identity。',
        status: 400,
        details: { section: 'full' },
      })
    )

    await expect(store.generateSection('full')).rejects.toThrow('AI 生成结果缺少 identity。')
    expect(store.errorMessage).toBe('AI 生成结果缺少 identity。')
  })

  it('uses the backend-regenerated session returned by a durable user-message edit', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioChatStateMock.mockResolvedValueOnce({
      doc_id: 'doc_alpha',
      active_session: deepClone(conversationChatSession),
      archived_sessions: [],
      available_greetings: [],
    })

    const editedSession = {
      ...deepClone(conversationChatSession),
      messages: [
        deepClone(conversationChatSession.messages[0]!),
        {
          ...deepClone(conversationChatSession.messages[1]!),
          content: '编辑后的用户消息',
          generation_meta: { original_content: '编辑后的用户消息' },
        },
        {
          ...deepClone(conversationChatSession.messages[2]!),
          message_id: 'msg_assistant_regenerated',
          content: '新的回答',
        },
      ],
    }
    editCharacterStudioChatMessageMock.mockImplementationOnce(
      async (_session, _revision, _message, _content, onEvent, _signal, onAccepted) => {
        onAccepted?.('edit-op')
        onEvent({ type: 'assistant_delta', delta: '新的回答', content: '新的回答' })
        onEvent({ type: 'state', session: editedSession })
      }
    )

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    await store.editChatMessage('msg_user_1', '编辑后的用户消息')

    expect(editCharacterStudioChatMessageMock).toHaveBeenCalledWith(
      'chat_alpha',
      4,
      'msg_user_1',
      '编辑后的用户消息',
      expect.any(Function),
      expect.any(AbortSignal),
      expect.any(Function),
    )
    expect(regenerateCharacterStudioChatMessageMock).not.toHaveBeenCalled()
    expect(store.activeChatSession?.messages.map(item => item.content)).toEqual([
      '我是阿尔法。',
      '编辑后的用户消息',
      '新的回答',
    ])
  })

  it.each(['send', 'rewrite'])('resumes a pending %s without resubmitting or overwriting a saved reply', async kind => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    const saved = deepClone(conversationChatSession)
    if (kind === 'send') saved.messages.pop()
    getCharacterStudioChatStateMock.mockResolvedValueOnce({
      doc_id: 'doc_alpha', active_session: saved, active_chat_operation_id: 'pending-chat',
      archived_sessions: [], available_greetings: [],
    })
    const finished = deferred<void>()
    const updated = deepClone(conversationChatSession)
    updated.messages[2]!.content = '已保存的完整回复'
    followStudioOperationMock.mockImplementationOnce(async (_id, _session, onEvent) => {
      onEvent({ type: 'assistant_delta', delta: '部分回复', content: '部分回复' })
      await finished.promise
      onEvent({ type: 'state', session: updated })
    })
    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    expect(followStudioOperationMock).toHaveBeenCalledWith(
      'pending-chat', saved.session_id, expect.any(Function), expect.any(AbortSignal),
    )
    expect(store.activeChatOperationId).toBe('pending-chat')
    expect(store.isChatStreaming).toBe(true)
    expect(store.activeChatSession?.messages).toHaveLength(3)
    expect(store.activeChatSession?.messages[2]?.content).toBe(
      kind === 'send' ? '部分回复' : saved.messages[2]!.content,
    )
    await store.sendChatMessage('不能重复提交')
    expect(streamCharacterStudioChatMessageMock).not.toHaveBeenCalled()
    finished.resolve()
    await vi.waitFor(() => expect(store.isChatStreaming).toBe(false))
    expect(store.activeChatOperationId).toBeNull()
    expect(store.activeChatSession?.messages).toEqual(updated.messages)
  })

  it('streams user-message edits with the same busy and abort state as ordinary chat', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    const generation = deferred<void>()
    getCharacterStudioChatStateMock.mockResolvedValueOnce({
      doc_id: 'doc_alpha', active_session: deepClone(conversationChatSession), archived_sessions: [], available_greetings: [],
    })
    editCharacterStudioChatMessageMock.mockImplementationOnce(
      async (_session, _revision, _message, _content, onEvent, _signal, onAccepted) => {
        onAccepted('edit-op')
        onEvent({ type: 'assistant_delta', delta: '流式', content: '流式' })
        await generation.promise
      }
    )
    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    const edit = store.editChatMessage('msg_user_1', '修改后的问题')
    await Promise.resolve()
    await Promise.resolve()
    expect(store.isChatStreaming).toBe(true)
    expect(store.activeChatOperationId).toBe('edit-op')
    expect(store.activeChatSession?.messages.at(-1)?.content).toBe('流式')
    await store.sendChatMessage('重复发送')
    await store.regenerateChatMessage('msg_assistant_1')
    expect(streamCharacterStudioChatMessageMock).not.toHaveBeenCalled()
    expect(regenerateCharacterStudioChatMessageMock).not.toHaveBeenCalled()
    abortCharacterStudioChatOperationMock.mockResolvedValueOnce(deepClone(conversationChatSession))
    await store.abortActiveChatOperation()
    generation.resolve()
    await edit
    expect(store.isChatStreaming).toBe(false)
    expect(store.activeChatSession?.messages).toEqual(conversationChatSession.messages)
  })

  it('aborts the durable chat operation before disconnecting the local stream', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    const abortedSession = {
      ...deepClone(demoChatSession),
      revision: 3,
      generation: 2,
      messages: [
        ...deepClone(demoChatSession.messages),
        {
          ...deepClone(demoChatSession.messages[0]!),
          message_id: 'msg_user_abort',
          role: 'user' as const,
          content: '保留这条用户消息',
        },
      ],
    }
    abortCharacterStudioChatOperationMock.mockResolvedValueOnce(abortedSession)
    streamCharacterStudioChatMessageMock.mockImplementationOnce(
      async (options: { onAccepted?: (operationId: string) => void; signal: AbortSignal }) =>
        new Promise<void>((_resolve, reject) => {
          options.onAccepted?.('chat-op-abort')
          options.signal.addEventListener('abort', () => reject(new Error('aborted')))
        })
    )

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    const sendPromise = store.sendChatMessage('保留这条用户消息')
    await Promise.resolve()

    expect(store.activeChatOperationId).toBe('chat-op-abort')
    await store.abortActiveChatOperation()
    await sendPromise

    expect(abortCharacterStudioChatOperationMock).toHaveBeenCalledWith(
      'chat_alpha',
      'chat-op-abort'
    )
    expect(store.isChatStreaming).toBe(false)
    expect(store.activeChatOperationId).toBeNull()
    expect(store.activeChatSession?.messages.at(-1)?.content).toBe('保留这条用户消息')
  })

  it('reloads the persisted user message when an accepted provider operation fails', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    const persistedAfterFailure = deepClone(demoChatSession)
    persistedAfterFailure.revision += 1
    persistedAfterFailure.generation += 1
    persistedAfterFailure.messages.push({
      message_id: 'msg-provider-failed-user',
      role: 'user',
      content: '服务商失败也已持久化',
      attachments: [],
      runtime_log: [],
      variables_snapshot: { trust_score: 20 },
      generation_meta: {},
      created_at: '2026-05-15T00:02:00',
      updated_at: '2026-05-15T00:02:00',
    })
    getCharacterStudioChatStateMock
      .mockResolvedValueOnce({
        doc_id: 'doc_alpha',
        index_revision: 2,
        active_session: demoChatSession,
        archived_sessions: [],
        available_greetings: [],
      })
      .mockResolvedValueOnce({
        doc_id: 'doc_alpha',
        index_revision: 2,
        active_session: persistedAfterFailure,
        archived_sessions: [],
        available_greetings: [],
      })
    streamCharacterStudioChatMessageMock.mockImplementationOnce(
      async (options: { onAccepted?: (operationId: string) => void }) => {
        options.onAccepted?.('provider-failed-operation')
        throw new Error('provider unavailable')
      }
    )

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    await expect(store.sendChatMessage('服务商失败也已持久化')).rejects.toThrow(
      'provider unavailable'
    )

    expect(getCharacterStudioChatStateMock).toHaveBeenCalledTimes(2)
    expect(store.activeChatSession?.messages.at(-1)?.content).toBe(
      '服务商失败也已持久化'
    )
  })

  it('rolls back an unaccepted chat send without reloading the session', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    streamCharacterStudioChatMessageMock.mockRejectedValueOnce(
      new Error('attachment upload failed')
    )

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    await expect(store.sendChatMessage('尚未写入')).rejects.toThrow(
      'attachment upload failed'
    )

    expect(getCharacterStudioChatStateMock).toHaveBeenCalledTimes(1)
    expect(store.activeChatSession).toEqual(demoChatSession)
  })

  it('permanently deletes an archived session with its current revision', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    getCharacterStudioChatStateMock.mockResolvedValueOnce({
      doc_id: 'doc_alpha',
      active_session: deepClone(demoChatSession),
      archived_sessions: [
        {
          session_id: 'chat_archived',
          title: '旧会话',
          updated_at: '2026-05-14T00:00:00',
          message_count: 3,
          revision: 7,
          generation: 1,
        },
      ],
      available_greetings: [],
    })
    deleteCharacterStudioChatSessionMock.mockResolvedValueOnce({
      doc_id: 'doc_alpha',
      active_session: deepClone(demoChatSession),
      archived_sessions: [],
      available_greetings: [],
    })

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    await store.deleteArchivedChatSession('chat_archived', 7)

    expect(deleteCharacterStudioChatSessionMock).toHaveBeenCalledWith(
      'doc_alpha',
      'chat_archived',
      7
    )
    expect(store.archivedChatSessions).toEqual([])
  })

  it('rehydrates chat state after full generation so opening and greetings refresh immediately', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioChatStateMock
      .mockResolvedValueOnce({
        doc_id: 'doc_alpha',
        active_session: {
          ...demoChatSession,
          messages: [],
        },
        archived_sessions: [],
        available_greetings: [],
      })
      .mockResolvedValueOnce({
        doc_id: 'doc_alpha',
        active_session: {
          ...demoChatSession,
          messages: [
            {
              ...demoChatSession.messages[0],
              content: '新的默认开场白',
            },
          ],
        },
        archived_sessions: [],
        available_greetings: [
          {
            greeting_id: 'first_message',
            label: '主问候',
            content: '新的默认开场白',
            source: { type: 'first_message', index: 0 },
          },
          {
            greeting_id: 'alternate_1',
            label: '备用问候 1',
            content: '备用问候',
            source: { type: 'alternate_greeting', index: 0 },
          },
        ],
      })

    generateCharacterStudioSectionMock.mockResolvedValueOnce({
      ...deepClone(demoDocument),
      coreMessages: {
        ...deepClone(demoDocument.coreMessages),
        first_message: '新的默认开场白',
        alternate_greetings: ['备用问候'],
      },
    })

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    await store.generateSection('full')

    expect(getCharacterStudioChatStateMock).toHaveBeenCalledTimes(2)
    expect(store.activeChatSession?.messages[0]?.content).toBe('新的默认开场白')
    expect(buildCharacterStudioGreetingOptions(store.currentDocument)).toHaveLength(2)
  })

  it('defers chat rehydrate until streaming finishes when document save happens mid-chat', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    let resolveStream: (() => void) | null = null
    streamCharacterStudioChatMessageMock.mockImplementationOnce(
      async () =>
        new Promise<void>(resolve => {
          resolveStream = resolve
        })
    )

    getCharacterStudioChatStateMock
      .mockResolvedValueOnce({
        doc_id: 'doc_alpha',
        active_session: deepClone(demoChatSession),
        archived_sessions: [],
        available_greetings: [
          {
            greeting_id: 'first_message',
            label: '主问候',
            content: '我是阿尔法。',
            source: { type: 'first_message', index: 0 },
          },
        ],
      })
      .mockResolvedValueOnce({
        doc_id: 'doc_alpha',
        active_session: {
          ...deepClone(demoChatSession),
          messages: [
            {
              ...deepClone(demoChatSession.messages[0]!),
              content: '保存后同步的新开场',
            },
          ],
        },
        archived_sessions: [],
        available_greetings: [
          {
            greeting_id: 'first_message',
            label: '主问候',
            content: '保存后同步的新开场',
            source: { type: 'first_message', index: 0 },
          },
        ],
      })

    saveCharacterStudioDocumentMock.mockResolvedValueOnce({
      ...deepClone(demoDocument),
      coreMessages: {
        ...deepClone(demoDocument.coreMessages),
        first_message: '保存后同步的新开场',
      },
    })

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const sendPromise = store.sendChatMessage('先别刷新我')
    await Promise.resolve()

    expect(store.isChatStreaming).toBe(true)

    const editedDocument = deepClone(store.currentDocument!)
    editedDocument.coreMessages.first_message = '保存后同步的新开场'
    store.updateCurrentDocument(editedDocument)
    await store.persistCurrentDocument()

    expect(getCharacterStudioChatStateMock).toHaveBeenCalledTimes(1)

    if (resolveStream) {
      resolveStream()
    }
    await sendPromise

    expect(getCharacterStudioChatStateMock).toHaveBeenCalledTimes(2)
    expect(store.activeChatSession?.messages[0]?.content).toBe('保存后同步的新开场')
  })

  it('freezes optimistic chat message variable snapshots while sending', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    const loadedSession = deepClone(demoChatSession)
    loadedSession.variables = {
      trust_score: 20,
      mood: { intensity: 1 },
    }
    let resolveStream: (() => void) | null = null

    getCharacterStudioChatStateMock.mockResolvedValueOnce({
      doc_id: 'doc_alpha',
      active_session: loadedSession,
      archived_sessions: [],
      available_greetings: [],
    })
    streamCharacterStudioChatMessageMock.mockImplementationOnce(
      async () =>
        new Promise<void>(resolve => {
          resolveStream = resolve
        })
    )

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const sourceVariables = store.activeChatSession?.variables as {
      trust_score: number
      mood: { intensity: number }
    }
    const sendPromise = store.sendChatMessage('记录当前变量')
    await Promise.resolve()

    sourceVariables.trust_score = 77
    sourceVariables.mood.intensity = 9

    const optimisticMessages = store.activeChatSession?.messages.slice(-2) || []
    expect(optimisticMessages[0]?.variables_snapshot).toEqual({
      trust_score: 20,
      mood: { intensity: 1 },
    })
    expect(optimisticMessages[1]?.variables_snapshot).toEqual({
      trust_score: 20,
      mood: { intensity: 1 },
    })

    resolveStream?.()
    await sendPromise
  })

  it('releases optimistic attachment URLs when workspace reset aborts streaming chat', async () => {
    const createObjectURLSpy = vi
      .spyOn(URL, 'createObjectURL')
      .mockImplementation(file => `blob:${(file as File).name}`)
    const revokeObjectURLSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {})
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    streamCharacterStudioChatMessageMock.mockImplementationOnce(
      async (options: { signal: AbortSignal }) =>
        new Promise<void>((_resolve, reject) => {
          options.signal.addEventListener('abort', () => reject(new Error('aborted')))
        })
    )

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const file = new File(['image'], 'panel.png', { type: 'image/png' })
    const sendPromise = store.sendChatMessage('看这张图', [file])
    await Promise.resolve()

    expect(createObjectURLSpy).toHaveBeenCalledWith(file)

    getCharacterStudioIndexMock.mockResolvedValueOnce({
      book_id: 'book-other',
      documents: [],
      candidates: [],
      count: 0,
      has_timeline: false,
    })

    await store.loadWorkspace('book-other')
    await sendPromise

    expect(store.activeChatSession).toBeNull()
    expect(revokeObjectURLSpy).toHaveBeenCalledWith('blob:panel.png')

    createObjectURLSpy.mockRestore()
    revokeObjectURLSpy.mockRestore()
  })

  it('ignores a second send while an active chat operation is streaming', async () => {
    const createObjectURLSpy = vi
      .spyOn(URL, 'createObjectURL')
      .mockImplementation(file => `blob:${(file as File).name}`)
    const revokeObjectURLSpy = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {})
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    streamCharacterStudioChatMessageMock.mockImplementationOnce(
      async (options: { signal: AbortSignal }) =>
        new Promise<void>((_resolve, reject) => {
          options.signal.addEventListener('abort', () => reject(new Error('aborted')))
        })
    )

    try {
      await store.loadWorkspace('book-demo')
      await store.openDocument('doc_alpha')

      const file = new File(['image'], 'superseded.png', { type: 'image/png' })
      const firstSend = store.sendChatMessage('第一条带图消息', [file])
      await Promise.resolve()

      await store.sendChatMessage('第二条消息')
      await Promise.resolve()

      expect(streamCharacterStudioChatMessageMock).toHaveBeenCalledTimes(1)
      expect(streamCharacterStudioChatMessageMock).toHaveBeenCalledWith(
        expect.objectContaining({
          sessionId: 'chat_alpha',
          baseSessionRevision: 4,
          content: '第一条带图消息',
        })
      )
      expect(
        store.activeChatSession?.messages.some(message => message.content === '第二条消息')
      ).toBe(false)

      getCharacterStudioIndexMock.mockResolvedValueOnce({
        book_id: 'book-other',
        documents: [],
        candidates: [],
        count: 0,
        has_timeline: false,
      })
      await store.loadWorkspace('book-other')
      await firstSend

      expect(revokeObjectURLSpy).toHaveBeenCalledWith('blob:superseded.png')
    } finally {
      createObjectURLSpy.mockRestore()
      revokeObjectURLSpy.mockRestore()
    }
  })

  it('ignores late chat stream state events after the workspace changes', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    let emitStaleEvent: ((event: CharacterStudioChatStreamEvent) => void) | null = null
    let resolveStream: (() => void) | null = null

    streamCharacterStudioChatMessageMock.mockImplementationOnce(
      async (options: {
        onEvent: (event: CharacterStudioChatStreamEvent) => void
        signal: AbortSignal
      }) =>
        new Promise<void>(resolve => {
          emitStaleEvent = options.onEvent
          resolveStream = resolve
          options.signal.addEventListener('abort', () => {})
        })
    )

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const sendPromise = store.sendChatMessage('这条流会过期')
    await Promise.resolve()

    getCharacterStudioIndexMock.mockResolvedValueOnce({
      book_id: 'book-other',
      documents: [],
      candidates: [],
      count: 0,
      has_timeline: false,
    })

    await store.loadWorkspace('book-other')

    expect(store.bookId).toBe('book-other')
    expect(store.activeChatSession).toBeNull()

    emitStaleEvent?.({
      type: 'state',
      session: {
        ...deepClone(demoChatSession),
        messages: [
          {
            ...deepClone(demoChatSession.messages[0]!),
            content: '不应该写回的新状态',
          },
        ],
      },
    })
    resolveStream?.()
    await sendPromise

    expect(store.bookId).toBe('book-other')
    expect(store.activeChatSession).toBeNull()
  })

  it('updates locally derived greeting options and clears stale diagnostics/prompt preview on document edits', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    store.diagnostics = {
      valid: true,
      errors: [],
      warnings: [],
      checks: {},
    }
    store.chatPromptPreview = '过期提示词缓存'
    store.chatPromptPreviewError = '过期错误'

    if (!store.currentDocument) {
      throw new Error('currentDocument missing in test setup')
    }

    store.updateCurrentDocument({
      ...store.currentDocument,
      coreMessages: {
        ...store.currentDocument.coreMessages,
        first_message: '本地立即可见的主问候',
        alternate_greetings: ['备用问候 A'],
      },
    })

    expect(
      buildCharacterStudioGreetingOptions(store.currentDocument).map(item => item.content)
    ).toEqual(['本地立即可见的主问候', '备用问候 A'])
    expect(store.diagnostics).toBeNull()
    expect(store.chatPromptPreview).toBe('')
    expect(store.chatPromptPreviewError).toBe('')
  })

  it('keeps document title in sync when an agent patch changes identity.name', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    store.pendingAgentPatch = {
      set: {
        'identity.name': '新名字',
      },
    }

    store.applyPendingPatch()

    expect(store.currentDocument?.identity.name).toBe('新名字')
    expect(store.currentDocument?.meta.title).toBe('新名字')
  })

  it('updates a worldbook root entry by id via agent patch', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    store.pendingAgentPatch = {
      worldbook_update: {
        id: 'entry_root',
        changes: {
          content: '更新后的根条目内容',
          priority: 250,
        },
      },
    }

    store.applyPendingPatch()

    expect(store.currentDocument?.lorebook.entries[0]?.content).toBe('更新后的根条目内容')
    expect(store.currentDocument?.lorebook.entries[0]?.priority).toBe(250)
    expect(store.pendingAgentPatch).toBeNull()
  })

  it('updates and deletes nested worldbook entries by id via agent patch', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    store.pendingAgentPatch = {
      worldbook_update: {
        id: 'entry_child',
        changes: {
          content: '更新后的子条目内容',
          keys: ['测试', '支线'],
        },
      },
    }

    store.applyPendingPatch()

    expect(store.currentDocument?.lorebook.entries[0]?.children[0]?.content).toBe(
      '更新后的子条目内容'
    )
    expect(store.currentDocument?.lorebook.entries[0]?.children[0]?.keys).toEqual(['测试', '支线'])

    store.pendingAgentPatch = {
      worldbook_delete: {
        id: 'entry_child',
      },
    }

    store.applyPendingPatch()

    expect(store.currentDocument?.lorebook.entries[0]?.children).toEqual([])
  })

  it('updates and deletes regex and task entries by id via agent patch', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    store.pendingAgentPatch = {
      regex_update: {
        id: 'regex_alpha',
        changes: {
          replaceString: '更新后的替换内容',
          placement: [1, 2],
        },
      },
      task_update: {
        id: 'task_alpha',
        changes: {
          interval: 3,
          commands: "<<taskjs>>\nawait STscript('/setvar key=trust_score 40');\n<</taskjs>>",
        },
      },
    }

    store.applyPendingPatch()

    expect(store.currentDocument?.regexScripts[0]?.replaceString).toBe('更新后的替换内容')
    expect(store.currentDocument?.regexScripts[0]?.placement).toEqual([1, 2])
    expect(store.currentDocument?.stateTasks[0]?.interval).toBe(3)
    expect(store.currentDocument?.stateTasks[0]?.commands).toContain('trust_score 40')

    store.pendingAgentPatch = {
      regex_delete: { id: 'regex_alpha' },
      task_delete: { id: 'task_alpha' },
    }

    store.applyPendingPatch()

    expect(store.currentDocument?.regexScripts).toEqual([])
    expect(store.currentDocument?.stateTasks).toEqual([])
  })

  it('keeps pending patch and document state unchanged when patch target id does not exist', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const before = deepClone(store.currentDocument)

    const missingPatch: CharacterStudioAgentPatchV2 = {
      regex_update: {
        id: 'regex_missing',
        changes: {
          replaceString: '不会生效',
        },
      },
    }

    store.pendingAgentPatch = missingPatch
    store.applyPendingPatch()

    expect(store.currentDocument).toEqual(before)
    expect(store.pendingAgentPatch).toEqual(missingPatch)
    expect(store.errorMessage).toContain('regex_missing')
  })

  it('rejects unsupported patch top-level fields instead of silently ignoring them', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const unsupportedPatch = {
      worldbook_move: {
        id: 'entry_root',
      },
    }

    const before = deepClone(store.currentDocument)
    store.pendingAgentPatch = unsupportedPatch as unknown as CharacterStudioAgentPatchV2
    store.applyPendingPatch()

    expect(store.currentDocument).toEqual(before)
    expect(store.pendingAgentPatch).toEqual(unsupportedPatch)
    expect(store.errorMessage).toContain('不支持的 patch 顶层字段')
  })

  it('rejects set paths that try to mutate collection entries directly', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const before = deepClone(store.currentDocument)
    const invalidSetPatch: CharacterStudioAgentPatchV2 = {
      set: {
        'regexScripts.0.disabled': true,
      },
    }

    store.pendingAgentPatch = invalidSetPatch
    store.applyPendingPatch()

    expect(store.currentDocument).toEqual(before)
    expect(store.pendingAgentPatch).toEqual(invalidSetPatch)
    expect(store.errorMessage).toContain('set 不允许直接修改集合字段')
  })

  it('rejects regex placements outside the runtime-supported range', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const invalidRegexPatch: CharacterStudioAgentPatchV2 = {
      regex_update: {
        id: 'regex_alpha',
        changes: {
          placement: [3],
        },
      },
    }

    const before = deepClone(store.currentDocument)
    store.pendingAgentPatch = invalidRegexPatch
    store.applyPendingPatch()

    expect(store.currentDocument).toEqual(before)
    expect(store.pendingAgentPatch).toEqual(invalidRegexPatch)
    expect(store.errorMessage).toContain('只能使用 1 或 2')
  })

  it('rejects unsupported lorebook positions so prompt rules stay aligned with runtime behavior', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const invalidWorldbookPatch: CharacterStudioAgentPatchV2 = {
      worldbook_update: {
        id: 'entry_root',
        changes: {
          position: 'top_an',
        },
      },
    }

    const before = deepClone(store.currentDocument)
    store.pendingAgentPatch = invalidWorldbookPatch
    store.applyPendingPatch()

    expect(store.currentDocument).toEqual(before)
    expect(store.pendingAgentPatch).toEqual(invalidWorldbookPatch)
    expect(store.errorMessage).toContain('before_char、at_depth、after_char')
  })

  it('rejects unknown set paths instead of creating arbitrary document fields', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))
    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    const before = deepClone(store.currentDocument)
    const patch = { set: { 'identity.legacy_field': '旧字段' } }
    store.pendingAgentPatch = patch as unknown as CharacterStudioAgentPatchV2
    store.applyPendingPatch()

    expect(store.currentDocument).toEqual(before)
    expect(store.pendingAgentPatch).toEqual(patch)
    expect(store.errorMessage).toContain('set 不支持字段路径')
  })

  it('rejects scalar coercion and unknown fields in agent collection patches', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))
    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    const before = deepClone(store.currentDocument)

    for (const patch of [
      { regex_add: { scriptName: 42 } },
      { regex_add: { placement: 1 } },
      { task_add: { interval: '3' } },
      { worldbook_add: { legacy_field: true } },
    ]) {
      store.pendingAgentPatch = patch as unknown as CharacterStudioAgentPatchV2
      store.applyPendingPatch()
      expect(store.currentDocument).toEqual(before)
      expect(store.pendingAgentPatch).toEqual(patch)
      expect(store.errorMessage).not.toBe('')
    }
  })

  it('skips frozen section operations while applying other valid patch ops', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    const frozenDocument = deepClone(structuredDocument)
    frozenDocument.status.frozen_sections = ['lorebook']

    getCharacterStudioDocumentMock.mockResolvedValueOnce(frozenDocument)

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    store.pendingAgentPatch = {
      worldbook_update: {
        id: 'entry_root',
        changes: {
          content: '不应更新',
        },
      },
      regex_update: {
        id: 'regex_alpha',
        changes: {
          disabled: true,
        },
      },
    }

    store.applyPendingPatch()

    expect(store.currentDocument?.lorebook.entries[0]?.content).toBe('根条目内容')
    expect(store.currentDocument?.regexScripts[0]?.disabled).toBe(true)
  })

  it('can undo a v2 agent patch after applying it', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    getCharacterStudioDocumentMock.mockResolvedValueOnce(deepClone(structuredDocument))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    store.pendingAgentPatch = {
      task_delete: {
        id: 'task_alpha',
      },
    }

    store.applyPendingPatch()
    expect(store.currentDocument?.stateTasks).toEqual([])

    store.diagnostics = {
      valid: true,
      errors: [],
      warnings: [],
      checks: {
        document: true,
        v3_export: true,
        v2_export: true,
      },
    }
    store.chatPromptPreview = '过期提示词缓存'
    store.chatPromptPreviewError = '过期错误'

    store.undoLastPatch()
    expect(store.currentDocument?.stateTasks[0]?.id).toBe('task_alpha')
    expect(store.diagnostics).toBeNull()
    expect(store.chatPromptPreview).toBe('')
    expect(store.chatPromptPreviewError).toBe('')
  })

  it('keeps the latest server revision when undoing an already-autosaved agent patch', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    const versionedDocument = {
      ...deepClone(structuredDocument),
      revision: 1,
    }
    getCharacterStudioDocumentMock.mockResolvedValueOnce(versionedDocument)
    saveCharacterStudioDocumentMock
      .mockReset()
      .mockImplementation(async (_docId: string, payload: CharacterStudioDocument) => ({
        ...deepClone(payload),
        revision: payload.revision + 1,
      }))

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    store.pendingAgentPatch = {
      set: {
        'identity.description': 'patch 修改后的描述',
      },
    }
    store.applyPendingPatch()
    await store.persistCurrentDocument()

    expect(saveCharacterStudioDocumentMock).toHaveBeenCalledTimes(1)
    expect(store.currentDocument?.revision).toBe(2)
    expect(store.currentDocument?.identity.description).toBe('patch 修改后的描述')

    store.undoLastPatch()
    expect(store.currentDocument?.revision).toBe(2)
    expect(store.currentDocument?.identity.description).toBe('测试角色')
    await store.persistCurrentDocument()

    expect(saveCharacterStudioDocumentMock).toHaveBeenCalledTimes(2)
    expect(
      (saveCharacterStudioDocumentMock.mock.calls[1]![1] as CharacterStudioDocument).revision
    ).toBe(2)
    expect(store.currentDocument?.revision).toBe(3)
  })

  it.each(['generation', 'summary', 'agent', 'validation', 'worldbook', 'chat-import', 'session-create', 'message-delete'])(
    'ignores late %s results and errors after selecting another character', async (action) => {
      const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
      for (const failed of [false, true]) {
        setActivePinia(createPinia())
        const store = useCharacterStudioStore()
        const beta = { ...deepClone(demoDocument), id: 'doc_beta', meta: { title: '贝塔', tags: [] } }
        beta.identity.name = '贝塔'
        getCharacterStudioDocumentMock.mockImplementation(async id => deepClone(id === 'doc_beta' ? beta : demoDocument))
        getCharacterStudioChatStateMock.mockImplementation(async id => ({
          doc_id: id, index_revision: 2,
          active_session: { ...deepClone(demoChatSession), doc_id: id, session_id: id === 'doc_beta' ? 'chat_beta' : 'chat_alpha' },
          archived_sessions: [], available_greetings: [],
        }))
        await store.loadWorkspace('book-demo')
        await store.openDocument('doc_alpha')
        const pending = deferred<unknown>()
        const actions: Record<string, { mock: typeof generateCharacterStudioSectionMock; start: () => Promise<void>; result: unknown }> = {
          generation: { mock: generateCharacterStudioSectionMock, start: () => store.generateSection('full'), result: { ...deepClone(demoDocument), revision: 2 } },
          summary: { mock: summarizeCharacterStudioChatSessionMock, start: () => store.summarizeChatSession(), result: { ...deepClone(demoChatSession), summary_blocks: [{ summary: '旧角色摘要' }] } },
          agent: { mock: runCharacterStudioAgentMock, start: () => store.sendAgentMessage('旧角色请求'), result: '```json:patch\n{"set":{"identity.scenario":"旧角色场景"}}\n```' },
          validation: { mock: validateCharacterStudioDocumentMock, start: () => store.validateCurrentDocument(), result: { valid: true, errors: [], warnings: [], checks: {}, document: deepClone(demoDocument) } },
          worldbook: { mock: importWorldbookIntoCharacterStudioDocumentMock, start: () => store.importWorldbook(new File(['{}'], 'worldbook.json')), result: deepClone(demoDocument) },
          'chat-import': { mock: importCharacterStudioChatSessionMock, start: () => store.importChatSession(new File(['{}'], 'chat.json')), result: { active_session: deepClone(demoChatSession), archived_sessions: [] } },
          'session-create': { mock: createCharacterStudioChatSessionMock, start: () => store.createChatSession(), result: { active_session: deepClone(demoChatSession), archived_sessions: [] } },
          'message-delete': { mock: deleteCharacterStudioChatMessageMock, start: () => store.deleteChatMessage('msg_opening'), result: deepClone(demoChatSession) },
        }
        const selected = actions[action]!
        selected.mock.mockImplementationOnce(() => pending.promise)
        const operation = selected.start()
        await Promise.resolve()
        await store.openDocument('doc_beta')
        if (failed) pending.reject(new Error('旧角色失败'))
        else pending.resolve(selected.result)
        await expect(operation).resolves.toBeUndefined()
        expect(store.currentDocument?.id).toBe('doc_beta')
        expect(store.activeChatSession?.session_id).toBe('chat_beta')
        expect(store.activeChatSession?.summary_blocks).toEqual([])
        expect(store.agentMessages).toEqual([])
        expect(store.pendingAgentPatch).toBeNull()
        expect(store.errorMessage).toBe('')
      }
    }
  )

  it.each(['generation', 'summary', 'agent'])(
    'ignores a late %s reply even after switching back to its character', async (action) => {
      const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
      const store = useCharacterStudioStore()
      getCharacterStudioDocumentMock.mockImplementation(async id => ({ ...deepClone(demoDocument), id }))
      getCharacterStudioChatStateMock.mockImplementation(async id => ({
        doc_id: id, index_revision: 2, active_session: { ...deepClone(demoChatSession), doc_id: id },
        archived_sessions: [], available_greetings: [],
      }))
      await store.loadWorkspace('book-demo')
      await store.openDocument('doc_alpha')
      const pending = deferred<unknown>()
      generateCharacterStudioSectionMock.mockImplementationOnce(() => pending.promise)
      summarizeCharacterStudioChatSessionMock.mockImplementationOnce(() => pending.promise)
      runCharacterStudioAgentMock.mockImplementationOnce(() => pending.promise)
      const operation = action === 'generation' ? store.generateSection('full')
        : action === 'summary' ? store.summarizeChatSession() : store.sendAgentMessage('旧请求')
      await Promise.resolve()
      await store.openDocument('doc_beta')
      await store.openDocument('doc_alpha')
      pending.resolve(action === 'generation' ? { ...deepClone(demoDocument), revision: 99 }
        : action === 'summary' ? { ...deepClone(demoChatSession), summary_blocks: [{ summary: '已过期' }] }
          : '```json:patch\n{"set":{"identity.scenario":"已过期"}}\n```')
      await operation
      expect(store.currentDocument?.revision).toBe(1)
      expect(store.activeChatSession?.summary_blocks).toEqual([])
      expect(store.pendingAgentPatch).toBeNull()
    }
  )

  it.each(['generation', 'summary', 'agent'])(
    'keeps a new character’s %s action busy when the previous action finishes', async (action) => {
      const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
      const store = useCharacterStudioStore()
      const index = await getCharacterStudioIndexMock()
      getCharacterStudioIndexMock.mockResolvedValue({ ...index, documents: [...index.documents, { ...index.documents[0], id: 'doc_beta' }] })
      getCharacterStudioDocumentMock.mockImplementation(async id => ({ ...deepClone(demoDocument), id }))
      getCharacterStudioChatStateMock.mockImplementation(async id => ({
        doc_id: id, index_revision: 2,
        active_session: { ...deepClone(demoChatSession), doc_id: id, session_id: id },
        archived_sessions: [], available_greetings: [],
      }))
      await store.loadWorkspace('book-demo')
      await store.openDocument('doc_alpha')
      const oldRequest = deferred<unknown>()
      const newRequest = deferred<unknown>()
      const mock = action === 'generation' ? generateCharacterStudioSectionMock
        : action === 'summary' ? summarizeCharacterStudioChatSessionMock : runCharacterStudioAgentMock
      mock.mockImplementationOnce(() => oldRequest.promise).mockImplementationOnce(() => newRequest.promise)
      const start = () => action === 'generation' ? store.generateSection('full')
        : action === 'summary' ? store.summarizeChatSession() : store.sendAgentMessage('请求')
      const result = (id: string) => action === 'generation' ? { ...deepClone(demoDocument), id, revision: 2 }
        : action === 'summary' ? { ...deepClone(demoChatSession), doc_id: id, session_id: id }
          : '助手回复'
      const oldOperation = start()
      await Promise.resolve()
      await store.openDocument('doc_beta')
      expect(store.hasBusyAction).toBe(false)
      const newOperation = start()
      await Promise.resolve()
      expect(mock).toHaveBeenCalledTimes(2)
      oldRequest.resolve(result('doc_alpha'))
      await oldOperation
      expect(store.hasBusyAction).toBe(true)
      expect(store.currentDocument?.id).toBe('doc_beta')
      newRequest.resolve(result('doc_beta'))
      await newOperation
      expect(store.hasBusyAction).toBe(false)
    }
  )

  it.each(['isChatLoading', 'isDocumentLoading', 'isChatStreaming', 'isChatMutating', 'isChatSummarizing', 'isChatImporting', 'isChatExporting'] as const)(
    'blocks conflicting chat actions while %s is active', async (busyFlag) => {
      const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
      const store = useCharacterStudioStore()
      await store.loadWorkspace('book-demo')
      await store.openDocument('doc_alpha')
      expect(store.isChatBusy).toBe(false)
      store[busyFlag] = true
      expect(store.isChatBusy).toBe(true)
      await store.createChatSession()
      await store.switchChatSession('another-session')
      await store.deleteArchivedChatSession('another-session', 1)
      await store.deleteChatMessage('msg_opening')
      await store.summarizeChatSession()
      await store.importChatSession(new File(['{}'], 'chat.json'))
      await store.exportChatSession()
      await store.sendChatMessage('另一条消息')
      await store.editChatMessage('msg_user_1', '修改消息')
      await store.regenerateChatMessage('msg_assistant_1')
      for (const mock of [createCharacterStudioChatSessionMock, switchCharacterStudioChatSessionMock,
        deleteCharacterStudioChatSessionMock, deleteCharacterStudioChatMessageMock, summarizeCharacterStudioChatSessionMock,
        importCharacterStudioChatSessionMock, exportCharacterStudioChatSessionMock, streamCharacterStudioChatMessageMock,
        editCharacterStudioChatMessageMock, regenerateCharacterStudioChatMessageMock]) {
        expect(mock).not.toHaveBeenCalled()
      }
      store[busyFlag] = false
      expect(store.isChatBusy).toBe(false)
    }
  )

  it('skips summaries without pending messages and enables them again after new messages', async () => {
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()
    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')
    store.activeChatSession = { ...deepClone(demoChatSession), messages: [] }
    await store.summarizeChatSession()
    expect(summarizeCharacterStudioChatSessionMock).not.toHaveBeenCalled()

    const summarized = { ...deepClone(demoChatSession), summary_blocks: [{ summary: '已有摘要' }], summary_through_message_id: 'msg_opening' }
    store.activeChatSession = summarized
    await store.summarizeChatSession()
    expect(summarizeCharacterStudioChatSessionMock).not.toHaveBeenCalled()

    store.activeChatSession.messages.push({ ...deepClone(demoChatSession.messages[0]!), message_id: 'msg_new', role: 'user', content: '新消息' })
    summarizeCharacterStudioChatSessionMock.mockResolvedValueOnce({ ...deepClone(store.activeChatSession), summary_through_message_id: 'msg_new' })
    await store.summarizeChatSession()
    expect(summarizeCharacterStudioChatSessionMock).toHaveBeenCalledOnce()
    expect(store.isChatSummarizing).toBe(false)
    await store.summarizeChatSession()
    expect(summarizeCharacterStudioChatSessionMock).toHaveBeenCalledOnce()
  })

  it('clears a no-op frozen patch without creating undo state or autosaving', async () => {
    vi.useFakeTimers()
    const { useCharacterStudioStore } = await import('@/stores/characterStudioStore')
    const store = useCharacterStudioStore()

    const frozenDocument = deepClone(structuredDocument)
    frozenDocument.status.frozen_sections = ['lorebook']

    getCharacterStudioDocumentMock.mockResolvedValueOnce(frozenDocument)

    await store.loadWorkspace('book-demo')
    await store.openDocument('doc_alpha')

    store.pendingAgentPatch = {
      worldbook_update: {
        id: 'entry_root',
        changes: {
          content: '不会生效',
        },
      },
    }

    store.applyPendingPatch()
    await vi.advanceTimersByTimeAsync(1500)

    expect(store.pendingAgentPatch).toBeNull()
    expect(store.canUndoPatch).toBe(false)
    expect(saveCharacterStudioDocumentMock).not.toHaveBeenCalled()
  })
})
