import { execFileSync } from 'node:child_process'
import { resolve } from 'node:path'
import { readFileSync } from 'node:fs'
import { chromium, expect, test, type Browser, type Page, type Route } from '@playwright/test'

import type { components } from '../../src/api/generated/v2'

type V2Schema<Name extends keyof components['schemas']> = components['schemas'][Name]

const jsonHeaders = {
  'content-type': 'application/json; charset=utf-8',
}

function parseCssColorToRgb(value: string): [number, number, number] {
  const rgbMatch = value.match(/^rgb\((\d+),\s*(\d+),\s*(\d+)\)$/)
  if (rgbMatch) {
    return [Number(rgbMatch[1]), Number(rgbMatch[2]), Number(rgbMatch[3])]
  }

  const rgbaMatch = value.match(/^rgba\((\d+),\s*(\d+),\s*(\d+),\s*[\d.]+\)$/)
  if (rgbaMatch) {
    return [Number(rgbaMatch[1]), Number(rgbaMatch[2]), Number(rgbaMatch[3])]
  }

  const srgbMatch = value.match(/^color\(srgb\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\)$/)
  if (srgbMatch) {
    return [
      Math.round(Number(srgbMatch[1]) * 255),
      Math.round(Number(srgbMatch[2]) * 255),
      Math.round(Number(srgbMatch[3]) * 255),
    ]
  }

  throw new Error(`Unsupported CSS color format: ${value}`)
}

function expectCssColorNear(value: string, expected: [number, number, number], tolerance = 1) {
  const actual = parseCssColorToRgb(value)
  actual.forEach((channel, index) => {
    expect(Math.abs(channel - expected[index]!)).toBeLessThanOrEqual(tolerance)
  })
}

async function enableDarkTheme(page: Page) {
  await page.addInitScript(() => {
    window.localStorage.setItem('theme', 'dark')
  })
}

async function expectDarkThemeSurface(page: Page, selector: string) {
  await expect(page.locator(selector)).toBeVisible()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await expect(page.locator('body')).toHaveAttribute('data-theme', 'dark')

  await expect
    .poll(async () => {
      const colors = await page.evaluate(() => {
        const bodyStyle = window.getComputedStyle(document.body)
        return {
          background: bodyStyle.backgroundColor,
          text: bodyStyle.color,
        }
      })
      const background = parseCssColorToRgb(colors.background)
      const text = parseCssColorToRgb(colors.text)
      return {
        ...colors,
        isDarkStable: Math.max(...background) < 80 && Math.min(...text) > 180,
      }
    })
    .toMatchObject({ isDarkStable: true })

  const bodyColors = await page.evaluate(() => {
    const bodyStyle = window.getComputedStyle(document.body)
    return {
      background: bodyStyle.backgroundColor,
      text: bodyStyle.color,
    }
  })
  const background = parseCssColorToRgb(bodyColors.background)
  const text = parseCssColorToRgb(bodyColors.text)

  expect(Math.max(...background)).toBeLessThan(80)
  expect(Math.min(...text)).toBeGreaterThan(180)
}

const demoPageSvg = `
<svg xmlns="http://www.w3.org/2000/svg" width="900" height="1280" viewBox="0 0 900 1280">
  <rect width="900" height="1280" fill="#f7f4ed"/>
  <rect x="80" y="80" width="740" height="1120" rx="18" fill="#ffffff" stroke="#24324a" stroke-width="8"/>
  <rect x="140" y="150" width="620" height="360" rx="12" fill="#e8edf5" stroke="#24324a" stroke-width="5"/>
  <circle cx="330" cy="330" r="88" fill="#8da0bd"/>
  <circle cx="570" cy="330" r="88" fill="#c9a56c"/>
  <rect x="150" y="580" width="260" height="130" rx="60" fill="#ffffff" stroke="#24324a" stroke-width="5"/>
  <rect x="490" y="580" width="260" height="130" rx="60" fill="#ffffff" stroke="#24324a" stroke-width="5"/>
  <rect x="150" y="790" width="600" height="38" rx="19" fill="#2f3f5c"/>
  <rect x="150" y="870" width="520" height="38" rx="19" fill="#2f3f5c"/>
  <rect x="150" y="950" width="580" height="38" rx="19" fill="#2f3f5c"/>
</svg>`

const demoBubbleState = {
  originalText: '原文',
  translatedText: '测试译文',
  textboxText: '',
  coords: [150, 580, 410, 710],
  polygon: [],
  fontSize: 28,
  textDirection: 'horizontal',
  autoTextDirection: 'horizontal',
  textColor: '#000000',
  fillColor: '#ffffff',
  rotationAngle: 0,
  position: { x: 0, y: 0 },
  strokeEnabled: true,
  strokeColor: '#ffffff',
  strokeWidth: 3,
  lineSpacing: 1.2,
  inlineAlign: 'center',
  blockAlign: 'center',
  inpaintMethod: 'solid',
  autoFgColor: null,
  autoBgColor: null,
  colorConfidence: 0,
  textlines: [],
  ocrResult: null,
} satisfies V2Schema<'BubblePayload'>

const demoStudioDocument = {
  id: 'demo-doc',
  bookId: 'demo-book',
  origin: {
    type: 'analysis',
    source_character: '绫濑澪',
  },
  status: {
    is_favorite: true,
    frozen_sections: ['identity'],
    last_diagnostics: null,
    last_validated_at: '2026-01-01T00:00:00Z',
  },
  meta: {
    title: '绫濑澪',
    tags: ['主角', '视觉回归'],
  },
  identity: {
    name: '绫濑澪',
    aliases: ['澪', '学生会长'],
    description: '冷静、敏锐，擅长在混乱场面里快速整理线索。',
    personality: '外表克制，内心有很强的责任感；说话直接但会照顾同伴的情绪。',
    scenario: '故事进入校园祭前夜，角色需要在紧迫时间内找出异常事件的源头。',
  },
  coreMessages: {
    first_message: '你也注意到走廊尽头的灯光不对劲了吗？先别靠近，我来确认路线。',
    message_example: '<START>\n{{char}}: 我会记录所有细节，哪怕只是一次停顿。',
    alternate_greetings: [
      '现在不是犹豫的时候。你负责观察，我负责判断。',
      '把你刚才看到的顺序再说一遍，我会从里面找出矛盾。',
    ],
    system_prompt: '保持角色冷静、敏锐、具备推理倾向。',
    post_history_instructions: '回复时优先推进调查，并保留角色的克制语气。',
    creator_notes: '视觉回归 fixture，用于覆盖角色工坊编辑态。',
    character_version: '2.0.0',
  },
  lorebook: {
    name: '绫濑澪世界书',
    entries: [
      {
        id: 'entry-campus',
        comment: '校园祭异常',
        keys: ['校园祭', '旧校舍'],
        secondary_keys: ['灯光', '广播'],
        content: '校园祭前夜旧校舍出现异常灯光，广播会重复播放三年前的节目片段。',
        enabled: true,
        constant: false,
        selective: true,
        priority: 120,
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
            id: 'entry-clubroom',
            comment: '资料室',
            keys: ['资料室'],
            secondary_keys: [],
            content: '资料室保存着三年前舞台事故的排练记录。',
            enabled: true,
            constant: false,
            selective: true,
            priority: 90,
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
      id: 'regex-state',
      scriptName: '隐藏状态块',
      findRegex: '<state>[\\s\\S]*?</state>',
      replaceString: '',
      placement: [2],
      markdownOnly: false,
      promptOnly: false,
      runOnEdit: true,
      disabled: false,
    },
  ],
  stateTasks: [
    {
      id: 'task-trust',
      name: '初始化信任值',
      triggerTiming: 'initialization',
      interval: 0,
      commands: '<<taskjs>>\nawait STscript("/setvar key=trust_score 20");\n<</taskjs>>',
      disabled: false,
    },
  ],
  exportArtifacts: {
    last_review: {
      summary: '角色设定完整，已有可用的世界书与运行时资源。',
      issues: ['备用问候仍可继续丰富场景差异。'],
      suggestions: ['可以补充与学生会成员的关系条目。'],
    },
  },
  revision: 1,
  avatarAssetId: null,
  avatarUrl: null,
  createdAt: '2026-01-01T00:00:00Z',
  updatedAt: '2026-01-01T00:00:00Z',
}

const demoStudioChatSession = {
  session_id: 'demo-session',
  doc_id: 'demo-doc',
  index_revision: 1,
  title: '视觉回归会话',
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
  archived_at: null,
  greeting_source: { type: 'first_message' },
  summary_blocks: [
    {
      summary: '用户和角色正在排查旧校舍灯光异常。',
    },
  ],
  messages: [
    {
      message_id: 'msg-user-1',
      role: 'user',
      content: '我们现在应该先去哪里？',
      attachments: [],
      runtime_log: [],
      variables_snapshot: { trust_score: 20 },
      generation_meta: {},
      created_at: '2026-01-01T00:00:00Z',
      updated_at: '2026-01-01T00:00:00Z',
    },
    {
      message_id: 'msg-assistant-1',
      role: 'assistant',
      content: '先去资料室。异常广播的时间点和三年前的排练记录可能有关。',
      attachments: [],
      runtime_log: [],
      variables_snapshot: { trust_score: 21 },
      generation_meta: { model: 'visual-fixture' },
      created_at: '2026-01-01T00:00:00Z',
      updated_at: '2026-01-01T00:00:00Z',
    },
  ],
  variables: { trust_score: 21 },
  revision: 1,
  generation: 1,
}

const fixtureTimestamp = '2026-01-01T00:00:00Z'
const demoV2Chapter = {
  id: 'demo-chapter',
  bookId: 'demo-book',
  ordinal: 1,
  title: 'Chapter 1',
  pageCount: 2,
  pageOrderRevision: 1,
} satisfies V2Schema<'Chapter'>
const demoV2Book = {
  id: 'demo-book',
  title: 'Demo Manga',
  chapterOrderRevision: 1,
  coverAssetUrl: '/api/v2/assets/demo-cover',
  chapterCount: 1,
  pageCount: 2,
  tags: [],
  createdAt: fixtureTimestamp,
  updatedAt: fixtureTimestamp,
  chapters: [demoV2Chapter],
} satisfies V2Schema<'BookDetail'>
function createDemoV2Pages(pageCount: number) {
  return Array.from({ length: pageCount }, (_, index) => {
    const ordinal = index + 1
    return {
      id: `demo-page-${ordinal}`,
      chapterId: 'demo-chapter',
      ordinal,
      logicalSourcePath: `${String(ordinal).padStart(3, '0')}.svg`,
      sourceRevision: 1,
      documentRevision: 1,
      renderedRevision: 1,
      renderStatus: 'ready',
      detectionState: 'ready',
      sourceUrl: `/api/v2/assets/demo-source-${ordinal}`,
      thumbnailSourceUrl: `/api/v2/assets/demo-source-thumb-${ordinal}`,
      cleanUrl: `/api/v2/assets/demo-clean-${ordinal}`,
      translatedUrl: `/api/v2/assets/demo-rendered-${ordinal}`,
      width: 900,
      height: 1280,
    }
  })
}

const demoV2Pages = createDemoV2Pages(2)

const fixtureTextStyle = {
  fontSize: 26,
  autoFontSize: true,
  fontFamily: 'fonts/思源黑体SourceHanSansK-Bold.TTF',
  layoutDirection: 'auto',
  textColor: '#000000',
  fillColor: '#FFFFFF',
  inpaintMethod: 'solid',
  useAutoTextColor: false,
  strokeEnabled: true,
  strokeColor: '#FFFFFF',
  strokeWidth: 3,
  lineSpacing: 1,
  inlineAlign: 'start',
  blockAlign: 'start',
}

function fixtureOpenAiOptions(useStream: boolean, rpmLimit = 0) {
  return {
    request: { forceJsonOutput: false },
    execution: {
      useStream,
      rpmLimit,
      transportRetries: 1,
      businessRetries: 3,
    },
  }
}

function createFixtureSettings() {
  return {
    textStyle: { ...fixtureTextStyle },
    ocrEngine: 'manga_ocr',
    textDetector: 'default',
    minTextBlockAreaPercent: 0.05,
    enableAuxYoloDetection: false,
    auxYoloConfThreshold: 0.4,
    auxYoloOverlapThreshold: 0.1,
    enableSaberYoloRefine: true,
    saberYoloRefineOverlapThreshold: 50,
    baiduOcr: {
      apiKey: '',
      secretKey: '',
      version: 'standard',
      sourceLanguage: 'JAP',
    },
    paddleOcrVl: { sourceLanguage: 'japanese' },
    aiVisionOcr: {
      provider: 'gemini',
      apiKey: '',
      modelName: '',
      prompt: '识别图像中的文字。',
      promptMode: 'normal',
      customBaseUrl: '',
      openaiOptions: fixtureOpenAiOptions(false),
      minImageSize: 32,
    },
    hybridOcr: {
      enabled: false,
      secondaryEngine: '48px_ocr',
      confidenceThreshold: 0.2,
    },
    translation: {
      provider: 'siliconflow',
      apiKey: '',
      modelName: '',
      customBaseUrl: '',
      openaiOptions: fixtureOpenAiOptions(true, 7),
      translationMode: 'batch',
      batchNormalPrompt: '翻译漫画文本。',
      batchJsonPrompt: '以 JSON 翻译漫画文本。',
      singleNormalPrompt: '翻译单个文本框。',
      singleJsonPrompt: '以 JSON 翻译单个文本框。',
    },
    targetLanguage: 'zh',
    translatePrompt: '翻译漫画文本。',
    useTextboxPrompt: false,
    textboxPrompt: '',
    hqTranslation: {
      provider: 'siliconflow',
      apiKey: '',
      modelName: '',
      customBaseUrl: '',
      openaiOptions: fixtureOpenAiOptions(true, 7),
      batchSize: 3,
      prompt: '高质量翻译漫画文本。',
    },
    pluginAgent: {
      provider: 'siliconflow',
      apiKey: '',
      modelName: '',
      customBaseUrl: '',
      openaiOptions: fixtureOpenAiOptions(true),
    },
    proofreading: {
      enabled: false,
      rounds: [],
    },
    boxExpand: {
      ratio: 0,
      top: 0,
      bottom: 0,
      left: 0,
      right: 0,
    },
    preciseMask: {
      dilateSize: 10,
      boxExpandRatio: 20,
    },
    showDetectionDebug: false,
    parallel: {
      enabled: false,
      deepLearningLockSize: 1,
    },
    removeTextWithOcr: false,
    aiLineBreaks: false,
    compressVisionImages: true,
    lamaDisableResize: false,
    lamaRegionalInpainting: false,
  }
}

function fixtureSettingsDocument() {
  const settings = createFixtureSettings()
  const custom = { id: 'visual-custom', provider: 'custom', baseUrl: 'https://example.invalid/v1' }
  const gemini = { id: 'visual-gemini', provider: 'gemini', baseUrl: '' }
  const siliconflow = { id: 'visual-siliconflow', provider: 'siliconflow', baseUrl: '' }
  return {
    settings: [
      {
        domain: 'translation',
        payload: settings,
        revision: 1,
      },
      {
        domain: 'online_models',
        payload: {
          providerDefaults: { custom, gemini, siliconflow },
          models: [
            { id: 'visual-chat', connection: custom, modelName: 'gpt-4o-mini', operation: 'vision', extraBody: {} },
            { id: 'visual-flash', connection: gemini, modelName: 'gemini-2.5-flash', operation: 'vision', extraBody: {} },
            { id: 'visual-qwen', connection: siliconflow, modelName: 'Qwen/Qwen2.5-VL-32B-Instruct', operation: 'vision', extraBody: {} },
            { id: 'visual-embedding', connection: siliconflow, modelName: 'BAAI/bge-m3', operation: 'embedding', extraBody: {} },
          ],
        },
        revision: 1,
      },
      {
        domain: 'text_style_defaults',
        payload: settings.textStyle,
        revision: 1,
      },
      {
        domain: 'workflow_preferences',
        payload: {
          rememberWorkflowModeEnabled: true,
          lastWorkflowMode: 'translate-current',
        },
        revision: 1,
      },
      {
        domain: 'export_preferences',
        payload: { preserveOriginalFilenames: false },
        revision: 1,
      },
      {
        domain: 'web_import',
        payload: {
          firecrawl: {},
          agent: {
            provider: 'openai',
            customBaseUrl: '',
            modelName: 'gpt-4o-mini',
            useStream: false,
            forceJsonOutput: true,
            maxRetries: 3,
            timeout: 120,
          },
          extraction: {
            prompt: '提取网页中的漫画图片。',
            maxIterations: 10,
          },
          download: {
            concurrency: 3,
            timeout: 30,
            retries: 3,
            delay: 100,
            useReferer: true,
          },
          imagePreprocess: {
            enabled: false,
            autoRotate: true,
            compression: {
              enabled: false,
              quality: 85,
              maxWidth: 0,
              maxHeight: 0,
            },
            formatConvert: {
              enabled: false,
              targetFormat: 'original',
            },
          },
          advanced: {
            bypassProxy: false,
          },
          ui: {
            showAgentLogs: true,
            autoImport: false,
          },
        },
        revision: 1,
      },
    ],
    bookSettings: [],
    providerSettings: [],
    credentials: [],
  }
}

function fixtureTranslationBootstrap(loaded: boolean, pages = demoV2Pages) {
  const bookId = loaded ? 'demo-book' : 'quick-workspace'
  const chapterId = loaded ? 'demo-chapter' : 'quick-chapter'
  return {
    activeJobs: [],
    activeWebImportDraft: null,
    book: {
      id: bookId,
      title: loaded ? 'Demo Manga' : '快速翻译',
      kind: loaded ? 'library' : 'quick_workspace',
    },
    chapter: {
      id: chapterId,
      title: loaded ? 'Chapter 1' : '快速翻译',
      pageOrderRevision: 1,
      settingsMemory: {},
      settingsMemoryRevision: 1,
    },
    constraints: {
      payload: { glossary: {}, nonTranslate: {} },
      revision: 1,
    },
    navigation: {
      lastVisitedPageId: null,
      revision: 1,
    },
    pages: {
      items: loaded ? pages : [],
      nextCursor: null,
      pageOrderRevision: 1,
    },
    settings: fixtureSettingsDocument(),
    fonts: [
      {
        id: 'font-source-han',
        displayName: '思源黑体',
        scope: 'shared',
        isDefault: true,
      },
    ],
    prompts: [],
  }
}

const demoV2StudioDocument = {
  ...demoStudioDocument,
  status: {
    ...demoStudioDocument.status,
    last_diagnostics: null,
  },
  meta: {
    title: demoStudioDocument.meta.title,
    tags: demoStudioDocument.meta.tags,
  },
  title: demoStudioDocument.meta.title,
  revision: 3,
  avatarAssetId: null,
  avatarUrl: null,
  createdAt: fixtureTimestamp,
  updatedAt: fixtureTimestamp,
} satisfies V2Schema<'StudioDocument'>

const demoV2StudioSession = {
  sessionId: 'demo-session',
  documentId: 'demo-doc',
  indexRevision: 2,
  revision: 4,
  generation: 1,
  archived: false,
  archivedAt: null,
  title: demoStudioChatSession.title,
  createdAt: fixtureTimestamp,
  updatedAt: fixtureTimestamp,
  greetingSource: { type: 'first_message' },
  summaryBlocks: demoStudioChatSession.summary_blocks.map(block => ({
    summary: block.summary,
  })),
  summaryThroughMessageId: null,
  summaryGeneration: 0,
  runtimeState: {},
  messages: demoStudioChatSession.messages.map((message, index) => ({
    messageId: message.message_id,
    ordinal: index + 1,
    role: message.role,
    content: message.content,
    attachments: [],
    runtimeLog: message.runtime_log,
    variablesSnapshot: message.variables_snapshot,
    generationMeta: message.generation_meta,
    createdAt: message.created_at,
    updatedAt: message.updated_at,
  })),
  variables: demoStudioChatSession.variables,
} satisfies V2Schema<'StudioChatSession'>

const demoContinuationProject = {
  bookId: 'demo-book',
  characters: [
    {
      aliases: ['D'],
      characterId: 'demo-character',
      enabled: true,
      name: 'Demo',
      payload: { description: 'Visual fixture character' },
      projectId: 'demo-project',
      revision: 1,
    },
  ],
  config: {
    direction: '',
    pageCount: 12,
    styleReferencePages: 3,
  },
  pages: [],
  projectId: 'demo-project',
  referenceAssets: [],
  revision: 1,
  script: null,
  sourceRunId: 'demo-run',
} satisfies V2Schema<'ContinuationProject'>

interface VisualFixtureOptions {
  bookshelfHasBook?: boolean
  insightHasBook?: boolean
  studioDocuments?: boolean
  editBubbles?: boolean
  fontLabel?: string
  pages?: typeof demoV2Pages
}

async function mockApi(route: Route, options: VisualFixtureOptions = {}) {
  const requestUrl = new URL(route.request().url())
  const path = requestUrl.pathname
  const method = route.request().method()
  const loadedTranslation =
    requestUrl.searchParams.get('bookId') === 'demo-book' &&
    requestUrl.searchParams.get('chapterId') === 'demo-chapter'
  const fixturePages = options.pages ?? demoV2Pages
  const fixtureChapter = {
    ...demoV2Chapter,
    pageCount: fixturePages.length,
  }
  const fixtureBook = {
    ...demoV2Book,
    chapters: [fixtureChapter],
    pageCount: fixturePages.length,
  }
  const fulfillJson = async (body: unknown, status = 200) => {
    await route.fulfill({
      status,
      headers: jsonHeaders,
      body: JSON.stringify(body),
    })
  }

  if (path === '/api/v2/jobs/events') {
    await route.fulfill({
      headers: {
        'cache-control': 'no-cache',
        'content-type': 'text/event-stream; charset=utf-8',
      },
      body: '',
    })
    return
  }

  if (path === '/api/v2/jobs') {
    await fulfillJson({ items: [], queuePaused: false, eventCursor: 0, workerOnline: true, executorBusy: false, waitingReason: null })
    return
  }

  if (path === '/api/v2/system/capabilities') {
    await fulfillJson({
      installedModels: [],
      profile: 'local',
      requiresAuth: false,
      browserCredentials: false,
      registrationRequiresInvite: false,
      publicUserPolicy: {
        features: {
          translation: true,
          insight: true,
          characterStudio: true,
          editMode: true,
        },
        models: {
          detector_default: true,
          detector_ctd: true,
          detector_yolo: true,
          aux_ysg_yolo: true,
          saber_yolo: true,
          manga_ocr: true,
          ocr_48px: true,
          paddle_ocr: true,
          paddleocr_vl: true,
          lama_mpe: true,
          litelama: true,
          lama_manga: true,
          flux3: true,
        },
        settings: {
          lamaDisableResize: { editable: true, value: false },
          parallel: { allowed: true },
        },
      },
      scheduling: { maxDeepLearningConcurrency: null },
      features: { plugins: true, webImport: true, localProviders: true },
    } satisfies V2Schema<'RuntimeCapabilities'>)
    return
  }

  if (path === '/api/v2/system/server-info') {
    await fulfillJson({
      host: '0.0.0.0',
      hostname: 'visual-fixture',
      lanUrl: 'http://192.168.1.100:5000',
      port: 5000,
    })
    return
  }

  if (path === '/api/v2/system/models') {
    await fulfillJson({
      directory: 'C:/Saber-Translator/models',
      sources: [
        { id: 'auto', label: '自动（优先魔搭，失败后使用 GitHub）', configured: true },
        { id: 'modelscope', label: '魔搭社区', configured: true },
        { id: 'github', label: 'GitHub', configured: true },
      ],
      models: [{
        id: 'valen_08b', label: 'Valen-0.8B', description: '字体匹配专用模型',
        sizeBytes: 3437344256, installed: false, directory: 'C:/Saber-Translator/models/Valen-0.8B',
        partialBytes: 0, optional: true,
      }],
      task: { status: 'idle', modelIds: [], results: {} },
    } satisfies V2Schema<'LocalModelCatalog'>)
    return
  }

  if (path === '/api/v2/translation/bootstrap') {
    await fulfillJson(fixtureTranslationBootstrap(loadedTranslation, fixturePages))
    return
  }

  if (path.startsWith('/api/v2/assets/')) {
    await route.fulfill({
      headers: {
        'cache-control': 'public, max-age=31536000, immutable',
        'content-type': 'image/svg+xml',
      },
      body: demoPageSvg,
    })
    return
  }

  if (/^\/api\/v2\/pages\/demo-page-\d+\/document$/.test(path)) {
    const pageId = path.split('/').at(-2) || 'demo-page-1'
    const bubble =
      options.editBubbles && pageId === 'demo-page-1'
        ? [
            {
              bubbleId: 'demo-bubble-1',
              ordinal: 1,
              fontId: 'font-source-han',
              payload: demoBubbleState,
            },
          ]
        : []
    const document = {
      pageId,
      chapterId: 'demo-chapter',
      documentRevision: 1,
      defaultFontId: 'font-source-han',
      pageStyleDefaults: fixtureTextStyle,
      renderStatus: 'not_rendered',
      bubbles: bubble,
    }
    if (route.request().method() === 'PATCH') {
      const command = route.request().postDataJSON() as {
        mutations: Array<{
          bubbleId?: string
          clientMutationId: string
          op: 'create' | 'delete' | 'patch' | 'reset'
        }>
      }
      await fulfillJson({
        document: {
          ...document,
          documentRevision: 2,
        },
        mutationResults: command.mutations.map(mutation => ({
          bubbleId: mutation.bubbleId ?? `created-${mutation.clientMutationId}`,
          clientMutationId: mutation.clientMutationId,
          op: mutation.op,
        })),
      })
    } else {
      await fulfillJson(document)
    }
    return
  }

  if (/^\/api\/v2\/pages\/demo-page-\d+$/.test(path)) {
    const pageNumber = Number(path.split('-').at(-1) || 1)
    await fulfillJson(fixturePages[pageNumber - 1] ?? fixturePages[0])
    return
  }

  if (path === '/api/v2/books') {
    await fulfillJson({
      items: options.bookshelfHasBook ? [fixtureBook] : [],
    })
    return
  }

  if (path === '/api/v2/books/demo-book') {
    await fulfillJson(fixtureBook)
    return
  }

  if (path === '/api/v2/books/demo-book/translation-constraints') {
    await fulfillJson({
      bookId: 'demo-book',
      revision: 1,
      payload: { glossary: {}, nonTranslate: {} },
    })
    return
  }

  if (method === 'PATCH' && path === '/api/v2/chapters/demo-chapter/last-visited-page') {
    const { pageId } = route.request().postDataJSON() as V2Schema<'LastVisitedPageCommand'>
    await fulfillJson({ chapterId: 'demo-chapter', lastVisitedPageId: pageId, revision: 1 })
    return
  }

  if (path === '/api/v2/chapters/demo-chapter/pages') {
    await fulfillJson({
      items: fixturePages,
      nextCursor: null,
      pageOrderRevision: 1,
    })
    return
  }

  if (path === '/api/v2/tags') {
    await fulfillJson({ items: [] })
    return
  }

  if (path === '/api/v2/settings') {
    await fulfillJson(fixtureSettingsDocument())
    return
  }

  if (path === '/api/v2/editor/layer-styles' && method === 'GET') {
    await fulfillJson({ groups: [] })
    return
  }

  if (path === '/api/v2/settings/workflow-preferences' && method === 'PATCH') {
    const body = route.request().postDataJSON() as {
      payload?: Record<string, unknown>
    }
    await fulfillJson({
      domain: 'workflow_preferences',
      payload: body.payload ?? {},
      revision: 2,
    })
    return
  }

  if (path === '/api/v2/font-matching/configuration') {
    await fulfillJson({ ready: false, message: '请先选择本地 Valen 或在线决策模型' })
    return
  }

  if (path === '/api/v2/fonts') {
    await fulfillJson({
      items: [
        {
          id: 'font-source-han',
          displayName: '思源黑体',
          scope: 'shared',
          isDefault: true,
        },
      ],
    })
    return
  }

  if (path === '/api/v2/editor/fonts') {
    await fulfillJson({ items: [{ id: 'font-source-han', displayName: options.fontLabel ?? '思源黑体', scope: 'shared', isDefault: true,
      url: '/api/v2/editor/fonts/font-source-han', style: { font_family: 'Source Han Sans K', font_style: 'Bold',
        postscript_name: 'SourceHanSansKBold-Bold', weight: 700, italic: false } }] })
    return
  }
  if (path === '/api/v2/editor/fonts/font-source-han') {
    await route.fulfill({ contentType: 'font/ttf', body: readFileSync(resolve('../src/backend_v2/resources/fonts/思源黑体SourceHanSansK-Bold.TTF')) })
    return
  }
  if (/^\/api\/v2\/pages\/demo-page-\d+\/editor-document$/.test(path)) {
    await route.fulfill({ contentType: 'application/x-photocraft', headers: { 'X-Document-Revision': '1' }, body: Buffer.from('visual-history-fixture') })
    return
  }

  if (path === '/api/v2/prompts') {
    await fulfillJson({ items: [] })
    return
  }

  if (path === '/api/v2/plugins') {
    await fulfillJson({
      items: [
        {
          pluginId: 'demo-plugin',
          displayName: 'Demo Plugin',
          author: 'Visual Fixture',
          description: 'Visual fixture plugin',
          state: 'enabled',
          defaultEnabled: true,
          runtimeEnabled: true,
          config: { replacement: '导师' },
          configRevision: 1,
          errorMessage: null,
          pluginVersionId: 'demo-plugin-version',
          packageVersion: '1.0.0',
          currentRevision: 1,
          manifest: {
            schema_version: 3,
            plugin_id: 'demo-plugin',
            display_name: 'Demo Plugin',
            package_version: '1.0.0',
            entrypoint: 'plugin.py:Plugin',
            hooks: ['after_translate'],
            supported_steps: ['translate'],
            supported_modes: ['standard'],
            priority: 100,
            failure_policy: 'continue',
            author: 'Visual Fixture',
            description: 'Visual fixture plugin',
            default_enabled: true,
            config_schema: {
              replacement: { type: 'text', default: '导师' },
            },
          },
          configSchema: {
            replacement: { type: 'text', default: '导师' },
          },
        },
      ],
    })
    return
  }

  if (path === '/api/v2/web-import/support-checks') {
    await fulfillJson({
      sourceUrl: 'https://example.com/chapter-1',
      galleryDlAvailable: true,
      galleryDlSupported: true,
      recommendedEngine: 'gallery-dl',
    })
    return
  }

  if (path === '/api/v2/web-import/drafts' && method === 'POST') {
    await fulfillJson(
      {
        batchId: 'demo-web-import-batch',
        draftId: 'demo-web-import-draft',
        jobIds: ['demo-web-import-job'],
        status: 'queued',
      },
      202
    )
    return
  }

  if (path === '/api/v2/web-import/drafts/demo-web-import-draft') {
    await fulfillJson({
      actualEngine: 'ai-agent',
      candidateCount: 2,
      chapterId: 'quick-chapter',
      expiresAt: '2026-01-02T00:00:00Z',
      failedCount: 0,
      id: 'demo-web-import-draft',
      jobs: [{ id: 'demo-web-import-job', kind: 'web_import_extract', status: 'completed' }],
      requestedEngine: 'auto',
      revision: 1,
      selectedCount: 2,
      sourceUrl: 'https://example.com/chapter-1',
      status: 'ready',
    })
    return
  }

  if (path === '/api/v2/web-import/drafts/demo-web-import-draft/pages') {
    await fulfillJson({
      items: [1, 2].map(ordinal => ({
        checksum: `checksum-${ordinal}`,
        error: null,
        id: `demo-draft-page-${ordinal}`,
        ordinal,
        selected: true,
        sourceMediaUrl: `/api/v2/assets/demo-web-source-${ordinal}`,
        sourceUrl: `https://example.com/page-${ordinal}.jpg`,
        thumbnailUrl: `/api/v2/assets/demo-web-thumb-${ordinal}`,
      })),
      nextCursor: null,
    })
    return
  }

  if (path === '/api/v2/insight/bootstrap') {
    await fulfillJson({
      activeJobs: [],
      books:
        options.insightHasBook === false
          ? []
          : [
              {
                activeRun: {
                  publishedAt: fixtureTimestamp,
                  runId: 'demo-run',
                  status: 'completed',
                },
                analyzedPageCount: fixturePages.length,
                bookId: 'demo-book',
                coverUrl: '/api/v2/assets/demo-cover',
                pageCount: fixturePages.length,
                title: 'Demo Manga',
              },
            ],
      qa: { available: true, reason: '' },
    })
    return
  }

  if (path === '/api/v2/insight/books/demo-book/chapters') {
    await fulfillJson({
      items: [
        {
          analysisCounts: {
            ready: fixturePages.length,
            stale: 0,
            failed: 0,
            running: 0,
          },
          chapterId: 'demo-chapter',
          ordinal: 1,
          pageCount: fixturePages.length,
          title: 'Chapter 1',
        },
      ],
    })
    return
  }

  if (path === '/api/v2/insight/books/demo-book/pages') {
    await fulfillJson({
      items: fixturePages.map((page, index) => ({
        activeAnalysisId: `demo-analysis-${index + 1}`,
        analysisState: 'ready',
        chapterId: page.chapterId,
        displayPageNumber: index + 1,
        pageId: page.id,
        sourceAssetId: `demo-source-${index + 1}`,
        thumbnailUrl: page.thumbnailSourceUrl,
      })),
      nextCursor: null,
    })
    return
  }

  if (/^\/api\/v2\/insight\/pages\/demo-page-\d+$/.test(path)) {
    const pageNumber = Number(path.split('-').at(-1) || 1)
    await fulfillJson({
      analysis: {
        page_num: pageNumber,
        summary: `第 ${pageNumber} 页的视觉回归分析`,
        dialogues: [],
        characters: [],
      },
      analysisState: 'ready',
      bookId: 'demo-book',
      chapterId: 'demo-chapter',
      chapterTitle: 'Chapter 1',
      displayPageNumber: pageNumber,
      generatedAt: fixtureTimestamp,
      pageId: `demo-page-${pageNumber}`,
      preview: false,
      runId: 'demo-run',
      sourceAssetId: `demo-source-${pageNumber}`,
      sourceUrl: `/api/v2/assets/demo-source-${pageNumber}`,
      staleReasons: [],
    })
    return
  }

  if (path === '/api/v2/insight/notes') {
    await fulfillJson({ items: [], nextCursor: null })
    return
  }

  if (path === '/api/v2/insight/artifacts/overviews') {
    await fulfillJson({ items: ['no_spoiler', 'story_summary', 'character_guide'] })
    return
  }

  if (path.startsWith('/api/v2/insight/artifacts/overviews/')) {
    const template = decodeURIComponent(path.split('/').at(-1) || 'story_summary')
    await fulfillJson({
      artifactId: `demo-overview-${template}`,
      bookId: 'demo-book',
      kind: 'overview',
      payload: {
        title: `视觉回归概览：${template}`,
        content:
          template === 'story_summary'
            ? '这是用于视觉回归的故事概览。'
            : template === 'no_spoiler'
              ? '这是用于视觉回归的无剧透概览。'
              : `已生成的 ${template} 概览。`,
      },
      revision: 1,
      runId: 'demo-run',
      status: 'ready',
      template,
    })
    return
  }

  if (path === '/api/v2/insight/books/demo-book/recent-page-analyses') {
    await fulfillJson({
      items: [
        {
          pageId: 'demo-page-2',
          displayPageNumber: 2,
          summary: '主角在雨夜发现了新的线索。',
          generatedAt: '2026-08-08T08:00:00Z',
        },
        {
          pageId: 'demo-page-1',
          displayPageNumber: 1,
          summary: '故事从安静的街道展开。',
          generatedAt: '2026-08-08T07:00:00Z',
        },
      ],
    })
    return
  }

  if (path === '/api/v2/insight/timeline') {
    await fulfillJson({
      mode: 'enhanced',
      content: {},
      events: [],
      characters: [],
    })
    return
  }

  if (path === '/api/v2/insight/qa/status') {
    await fulfillJson({
      available: true,
      reason: null,
      generation: 1,
      coverage: {
        pages: fixturePages.length,
        events: 0,
      },
    })
    return
  }

  if (path === '/api/v2/insight/books/demo-book/qa') {
    await route.fulfill({
      headers: { 'content-type': 'text/event-stream; charset=utf-8' },
      body: [
        'event: status\n',
        `data: ${JSON.stringify({ requestId: 'visual-qa-request', status: 'retrieving' })}\n\n`,
        'event: context\n',
        `data: ${JSON.stringify({
          mode: 'exact',
          citations: [
            {
              pageId: 'demo-page-1',
              pageNumber: 1,
              excerpt: '视觉回归证据',
              score: 0.9,
            },
          ],
        })}\n\n`,
        'event: chunk\n',
        `data: ${JSON.stringify({ text: '这是一个用于视觉回归的回答，包含稳定的排版和引用。' })}\n\n`,
        'event: done\n',
        'data: {}\n\n',
      ].join(''),
    })
    return
  }

  if (path === '/api/v2/insight/books/demo-book/continuation') {
    await fulfillJson({
      activeRunId: 'demo-run',
      bookId: 'demo-book',
      missing: [],
      project: demoContinuationProject,
      ready: true,
    })
    return
  }

  if (path === '/api/v2/insight/continuation/projects/demo-project/forms') {
    await fulfillJson({
      items: [
        {
          adoptedAssetId: null,
          characterId: 'demo-character',
          formId: 'demo-form',
          imageVersions: [],
          name: '默认',
          payload: {
            description: '默认形态',
            enabled: true,
          },
          referenceAssetId: null,
          referenceAssetUrl: null,
          referenceThumbnailUrl: null,
          revision: 1,
        },
      ],
      nextCursor: null,
    })
    return
  }

  if (path === '/api/v2/studio/books/demo-book/index') {
    await fulfillJson({
      bookId: 'demo-book',
      candidateStatus: { available: true, reason: null },
      documents: options.studioDocuments
        ? [
            {
              avatarAssetId: null,
              documentId: 'demo-doc',
              hasAvatar: false,
              isFavorite: true,
              kind: 'analysis',
              revision: 3,
              sourceCharacter: '绫濑澪',
              tags: ['主角', '视觉回归'],
              title: '绫濑澪',
              updatedAt: fixtureTimestamp,
            },
          ]
        : [],
    })
    return
  }

  if (path === '/api/v2/studio/books/demo-book/candidates') {
    await fulfillJson({ available: true, reason: null, items: [] })
    return
  }

  if (path === '/api/v2/studio/documents/demo-doc') {
    await fulfillJson(demoV2StudioDocument)
    return
  }

  if (path === '/api/v2/studio/documents/demo-doc/chat') {
    await fulfillJson({
      activeSession: demoV2StudioSession,
      activeChatOperationId: null,
      availableGreetings: [
        {
          greetingId: 'first_message',
          label: '主问候',
          content: demoStudioDocument.coreMessages.first_message,
          source: { type: 'first_message' },
        },
      ],
      documentId: 'demo-doc',
      indexRevision: 2,
      sessions: [
        {
          sessionId: 'demo-session',
          title: '视觉回归会话',
          revision: 4,
          generation: 1,
          archived: false,
          archivedAt: null,
          messageCount: demoV2StudioSession.messages.length,
          lastMessageExcerpt: demoV2StudioSession.messages.at(-1)?.content || '',
          updatedAt: fixtureTimestamp,
        },
      ],
    } satisfies V2Schema<'StudioChatState'>)
    return
  }

  if (path.startsWith('/api/v2/')) {
    await fulfillJson(
      {
        error: {
          code: 'visual_fixture_missing',
          message: `Missing visual fixture for ${method} ${path}`,
        },
      },
      501
    )
    return
  }

  await fulfillJson(
    {
      error: {
        code: 'visual_fixture_missing',
        message: `Unexpected non-v2 API request: ${method} ${path}`,
      },
    },
    501
  )
}

async function prepareVisualPage(page: Page, options: VisualFixtureOptions = {}) {
  await page.route('**/*', async route => {
    const requestUrl = new URL(route.request().url())
    if (requestUrl.pathname.startsWith('/api/')) {
      await mockApi(route, options)
      return
    }
    await route.continue()
  })
  await page.addInitScript(() => {
    window.localStorage.clear()
    window.localStorage.setItem('webImportDisclaimerAccepted', 'true')
    window.localStorage.setItem('saber_translator_dismiss_setup_reminder', 'true')
  })
  page.on('console', message => {
    if (message.type() === 'error') {
      console.log(`[browser:${message.type()}] ${message.text()}`)
    }
  })
  page.on('pageerror', error => {
    console.log(`[browser:pageerror] ${error.message}`)
  })
  page.on('response', response => {
    if (response.status() >= 400) {
      console.log(
        `[browser:http-${response.status()}] ${response.request().method()} ${response.url()}`
      )
    }
  })
}

test.beforeEach(async ({ page }) => {
  await prepareVisualPage(page)
})

interface BrowserMemorySnapshot {
  privateBytes: number
  workingSetBytes: number
}

const processMemoryScript = `
import json
import psutil
import sys

private_bytes = 0
working_set_bytes = 0
for raw_pid in sys.argv[1].split(","):
    if not raw_pid:
        continue
    try:
        info = psutil.Process(int(raw_pid)).memory_info()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        continue
    private_bytes += int(getattr(info, "private", getattr(info, "rss", 0)))
    working_set_bytes += int(info.rss)

print(json.dumps({
    "privateBytes": private_bytes,
    "workingSetBytes": working_set_bytes,
}))
`

async function sampleBrowserMemory(browser: Browser): Promise<BrowserMemorySnapshot> {
  const session = await browser.newBrowserCDPSession()
  try {
    const result = (await session.send('SystemInfo.getProcessInfo')) as {
      processInfo: Array<{ id: number }>
    }
    const processIds = result.processInfo.map(process => process.id)
    const pythonExecutable = resolve(process.cwd(), '..', 'venv', 'Scripts', 'python.exe')
    return JSON.parse(
      execFileSync(pythonExecutable, ['-c', processMemoryScript, processIds.join(',')], {
        encoding: 'utf8',
        timeout: 10_000,
      })
    ) as BrowserMemorySnapshot
  } finally {
    await session.detach()
  }
}

test('100/500/1000-page reader keeps requests, DOM, heap, and process memory bounded', async ({ baseURL }) => {
  test.setTimeout(120_000)
  const measurements: Array<{
    domNodes: number
    imageRequests: number
    jsHeapMb: number
    maxRenderedImages: number
    pageCount: number
    privateDeltaMb: number
    thumbnailRequests: number
    workingSetDeltaMb: number
  }> = []

  for (const pageCount of [100, 500, 1000]) {
    const browser = await chromium.launch({
      args: ['--enable-precise-memory-info', '--js-flags=--expose-gc'],
      headless: true,
    })
    try {
      const context = await browser.newContext({
        baseURL,
        viewport: { width: 1440, height: 1000 },
      })
      const page = await context.newPage()
      await page.goto('about:blank')
      const baseline = await sampleBrowserMemory(browser)
      const sourceRequests = new Set<string>()
      const thumbnailRequests = new Set<string>()

      page.on('request', request => {
        const path = new URL(request.url()).pathname
        if (/^\/api\/v2\/assets\/demo-source-\d+$/.test(path)) {
          sourceRequests.add(path)
        }
        if (/^\/api\/v2\/assets\/demo-(?:source|rendered)-thumb-\d+$/.test(path)) {
          thumbnailRequests.add(path)
        }
      })
      await prepareVisualPage(page, {
        pages: createDemoV2Pages(pageCount),
      })

      const pageSession = await context.newCDPSession(page)
      await pageSession.send('Performance.enable')
      await page.goto('/reader?book=demo-book&chapter=demo-chapter')
      await expect(page.locator('.reader-canvas__stream')).toBeVisible({ timeout: 15_000 })

      const stream = page.locator('.virtual-page-stream')
      const renderedCounts = [await page.locator('.virtual-page-stream__image').count()]
      for (const ratio of [0.5, 1]) {
        await stream.evaluate((element, nextRatio) => {
          element.scrollTop = (element.scrollHeight - element.clientHeight) * nextRatio
          element.dispatchEvent(new Event('scroll'))
        }, ratio)
        await page.waitForTimeout(250)
        renderedCounts.push(await page.locator('.virtual-page-stream__image').count())
      }

      await page.evaluate(() => {
        const collectGarbage = (
          globalThis as typeof globalThis & {
            gc?: () => void
          }
        ).gc
        collectGarbage?.()
      })
      const performance = (await pageSession.send('Performance.getMetrics')) as {
        metrics: Array<{ name: string; value: number }>
      }
      const dom = (await pageSession.send('Memory.getDOMCounters')) as {
        nodes: number
      }
      const current = await sampleBrowserMemory(browser)
      const heapBytes =
        performance.metrics.find(metric => metric.name === 'JSHeapUsedSize')?.value ?? 0
      const toMb = (bytes: number) => bytes / 1024 / 1024

      measurements.push({
        domNodes: dom.nodes,
        imageRequests: sourceRequests.size,
        jsHeapMb: toMb(heapBytes),
        maxRenderedImages: Math.max(...renderedCounts),
        pageCount,
        privateDeltaMb: Math.max(0, toMb(current.privateBytes - baseline.privateBytes)),
        thumbnailRequests: thumbnailRequests.size,
        workingSetDeltaMb: Math.max(0, toMb(current.workingSetBytes - baseline.workingSetBytes)),
      })
    } finally {
      await browser.close()
    }
  }

  for (const measurement of measurements) {
    expect(measurement.maxRenderedImages).toBeLessThanOrEqual(8)
    expect(measurement.imageRequests).toBeLessThanOrEqual(24)
    expect(measurement.thumbnailRequests).toBe(0)
    expect(measurement.domNodes).toBeLessThan(5000)
    expect(measurement.jsHeapMb).toBeLessThan(100)
    expect(measurement.privateDeltaMb).toBeLessThan(300)
    expect(measurement.workingSetDeltaMb).toBeLessThan(300)
  }

  const fiveHundred = measurements.find(item => item.pageCount === 500)!
  const oneThousand = measurements.find(item => item.pageCount === 1000)!
  expect(oneThousand.jsHeapMb - fiveHundred.jsHeapMb).toBeLessThan(15)
  expect(oneThousand.privateDeltaMb - fiveHundred.privateDeltaMb).toBeLessThan(80)
  expect(oneThousand.workingSetDeltaMb - fiveHundred.workingSetDeltaMb).toBeLessThan(80)

  await test.info().attach('reader-memory-trend.json', {
    body: Buffer.from(JSON.stringify(measurements, null, 2)),
    contentType: 'application/json',
  })
})

test('100/500/1000-page thumbnail surfaces keep DOM and process memory bounded', async ({ baseURL }) => {
  test.setTimeout(process.env.PW_MEMORY_SURFACE ? 90_000 : 360_000)
  type Surface = {
    name: string
    setup: (page: Page) => Promise<{
      horizontal?: boolean
      itemSelector: string
      viewportSelector: string
    }>
  }
  type Measurement = {
    domNodes: number
    imageRequests: number
    jsHeapMb: number
    maxRenderedItems: number
    pageCount: number
    privateDeltaMb: number
    surface: string
    thumbnailRequests: number
    viewportHeight: number
    viewportScrollHeight: number
    workingSetDeltaMb: number
  }

  const surfaces: Surface[] = [
    {
      name: 'translate-sidebar',
      setup: async page => {
        await page.goto('/translate?book=demo-book&chapter=demo-chapter')
        await expect(page.getByTestId('translation-result-display')).toBeVisible()
        return {
          itemSelector: '[data-product-thumbnail-id]',
          viewportSelector: '.thumbnail-sidebar .virtual-thumbnail-list',
        }
      },
    },
    {
      name: 'translate-edit-sidebar',
      setup: async page => {
        await page.goto('/translate?book=demo-book&chapter=demo-chapter')
        await expect(page.getByTestId('translation-result-display')).toBeVisible()
        await page.getByRole('button', { name: '切换编辑模式' }).click()
        await expect(page.locator('.edit-workspace')).toBeVisible()
        await page
          .getByRole('button', {
            name: '显示或隐藏缩略图',
          })
          .first()
          .click()
        return {
          horizontal: true,
          itemSelector: '.edit-thumbnails-panel__item',
          viewportSelector: '.edit-thumbnails-panel__viewport',
        }
      },
    },
    {
      name: 'page-selection',
      setup: async page => {
        await page.goto('/translate?book=demo-book&chapter=demo-chapter')
        await expect(page.getByTestId('translation-result-display')).toBeVisible()
        await page.locator('#workflowModeSelect').click()
        await page
          .getByRole('option', {
            name: '翻译所有图片',
          })
          .click()
        await page.locator('.page-selection-section .product-collapsible-section__header').click()
        const selectionSwitch = page.getByRole('switch', {
          name: '启用指定翻译页码',
        })
        await expect(selectionSwitch).toBeEnabled()
        await selectionSwitch.click()
        await page.getByRole('button', { name: '选择页码' }).click()
        await expect(page.locator('.page-selection-modal')).toBeVisible()
        return {
          itemSelector: '[data-product-thumbnail-id]',
          viewportSelector: '.page-selection-modal .virtual-thumbnail-grid',
        }
      },
    },
    {
      name: 'insight-pages-tree',
      setup: async page => {
        await page.goto('/insight?book=demo-book')
        await expect(page.locator('.pages-tree-panel')).toBeVisible()
        return {
          itemSelector: '[data-product-thumbnail-id]',
          viewportSelector: '.pages-tree-panel__pages-grid.virtual-thumbnail-grid',
        }
      },
    },
  ]
  const measurements: Measurement[] = []
  const selectedSurfaces = process.env.PW_MEMORY_SURFACE
    ? surfaces.filter(surface => surface.name === process.env.PW_MEMORY_SURFACE)
    : surfaces

  for (const surface of selectedSurfaces) {
    for (const pageCount of [100, 500, 1000]) {
      const browser = await chromium.launch({
        args: ['--enable-precise-memory-info', '--js-flags=--expose-gc'],
        headless: true,
      })
      try {
        const context = await browser.newContext({
          baseURL,
          viewport: { width: 1440, height: 1000 },
        })
        const page = await context.newPage()
        await page.goto('about:blank')
        const baseline = await sampleBrowserMemory(browser)
        const imageRequests = new Set<string>()
        const thumbnailRequests = new Set<string>()
        page.on('request', request => {
          const path = new URL(request.url()).pathname
          if (/^\/api\/v2\/assets\/demo-(?:source|clean|rendered)-\d+$/.test(path)) {
            imageRequests.add(path)
          }
          if (/^\/api\/v2\/assets\/demo-(?:source|rendered)-thumb-\d+$/.test(path)) {
            thumbnailRequests.add(path)
          }
        })
        await prepareVisualPage(page, {
          pages: createDemoV2Pages(pageCount),
        })
        const surfaceState = await surface.setup(page)
        const viewport = page.locator(surfaceState.viewportSelector)
        await expect(viewport).toBeAttached()
        const viewportGeometry = await viewport.evaluate(element => ({
          height: element.clientHeight,
          scrollHeight: element.scrollHeight,
        }))

        const renderedCounts = [await viewport.locator(surfaceState.itemSelector).count()]
        for (const ratio of [0.5, 1]) {
          await viewport.evaluate(
            (element, state) => {
              if (state.horizontal) {
                element.scrollLeft = (element.scrollWidth - element.clientWidth) * state.ratio
              } else {
                element.scrollTop = (element.scrollHeight - element.clientHeight) * state.ratio
              }
              element.dispatchEvent(new Event('scroll'))
            },
            {
              horizontal: Boolean(surfaceState.horizontal),
              ratio,
            }
          )
          await page.waitForTimeout(250)
          renderedCounts.push(await viewport.locator(surfaceState.itemSelector).count())
        }
        await page.evaluate(() => {
          const collectGarbage = (
            globalThis as typeof globalThis & {
              gc?: () => void
            }
          ).gc
          collectGarbage?.()
        })
        const pageSession = await context.newCDPSession(page)
        await pageSession.send('Performance.enable')
        const performance = (await pageSession.send('Performance.getMetrics')) as {
          metrics: Array<{ name: string; value: number }>
        }
        const dom = (await pageSession.send('Memory.getDOMCounters')) as {
          nodes: number
        }
        await pageSession.detach()
        const current = await sampleBrowserMemory(browser)
        const heapBytes =
          performance.metrics.find(metric => metric.name === 'JSHeapUsedSize')?.value ?? 0
        const toMb = (bytes: number) => bytes / 1024 / 1024
        measurements.push({
          domNodes: dom.nodes,
          imageRequests: imageRequests.size,
          jsHeapMb: toMb(heapBytes),
          maxRenderedItems: Math.max(...renderedCounts),
          pageCount,
          privateDeltaMb: Math.max(0, toMb(current.privateBytes - baseline.privateBytes)),
          surface: surface.name,
          thumbnailRequests: thumbnailRequests.size,
          viewportHeight: viewportGeometry.height,
          viewportScrollHeight: viewportGeometry.scrollHeight,
          workingSetDeltaMb: Math.max(0, toMb(current.workingSetBytes - baseline.workingSetBytes)),
        })
      } finally {
        await browser.close()
      }
    }
  }

  for (const measurement of measurements) {
    expect(measurement.maxRenderedItems, JSON.stringify(measurement)).toBeLessThanOrEqual(64)
    expect(measurement.imageRequests).toBeLessThanOrEqual(12)
    expect(measurement.thumbnailRequests).toBeLessThanOrEqual(128)
    expect(measurement.domNodes).toBeLessThan(7000)
    expect(measurement.jsHeapMb).toBeLessThan(140)
    expect(measurement.privateDeltaMb).toBeLessThan(300)
    expect(measurement.workingSetDeltaMb).toBeLessThan(300)
  }
  for (const surface of selectedSurfaces) {
    const fiveHundred = measurements.find(
      item => item.surface === surface.name && item.pageCount === 500
    )!
    const oneThousand = measurements.find(
      item => item.surface === surface.name && item.pageCount === 1000
    )!
    expect(oneThousand.jsHeapMb - fiveHundred.jsHeapMb).toBeLessThan(25)
    expect(oneThousand.privateDeltaMb - fiveHundred.privateDeltaMb).toBeLessThan(100)
    expect(oneThousand.workingSetDeltaMb - fiveHundred.workingSetDeltaMb).toBeLessThan(100)
  }

  await test.info().attach('thumbnail-surfaces-memory-trend.json', {
    body: Buffer.from(JSON.stringify(measurements, null, 2)),
    contentType: 'application/json',
  })
})

test('dark theme reaches every primary route surface without local overrides', async ({ page }) => {
  await enableDarkTheme(page)

  const routes = [
    { path: '/', selector: '.bookshelf-page' },
    { path: '/translate', selector: '.translate-page' },
    { path: '/insight?book=demo-book', selector: '.insight-page' },
    { path: '/reader?book=demo-book&chapter=demo-chapter', selector: '.reader-page' },
    { path: '/insight/character-studio?book=demo-book', selector: '.studio-page' },
  ]

  for (const route of routes) {
    await page.goto(route.path)
    await expectDarkThemeSurface(page, route.selector)
  }
})

test('dark theme keeps selector primitives readable through one visual contract', async ({
  page,
}) => {
  await enableDarkTheme(page)
  await page.goto('/translate?book=demo-book&chapter=demo-chapter')
  await expect(page.locator('.text-style-section')).toBeVisible()
  const fontSelector = page
    .locator('.text-style-section__field')
    .filter({ hasText: '文本字体' })
    .getByRole('combobox')
  const layoutSelector = page
    .locator('.text-style-section__field')
    .filter({ hasText: '排版方向' })
    .getByRole('combobox')
  await expect(fontSelector).toBeVisible()
  await expect(layoutSelector).toBeVisible()

  const readSelectorStyle = async (locator: typeof fontSelector) =>
    locator.evaluate(element => {
      const style = window.getComputedStyle(element)
      return {
        background: style.backgroundColor,
        text: style.color,
        borderRadius: style.borderRadius,
      }
    })

  const selectorSamples = {
    combobox: await readSelectorStyle(fontSelector),
    select: await readSelectorStyle(layoutSelector),
  }

  for (const sample of [selectorSamples.combobox, selectorSamples.select]) {
    const background = parseCssColorToRgb(sample.background)
    const text = parseCssColorToRgb(sample.text)
    expect(Math.max(...background)).toBeLessThan(80)
    expect(Math.min(...text)).toBeGreaterThan(180)
  }

  expect(selectorSamples.select.text).toBe(selectorSamples.combobox.text)
  expect(selectorSamples.select.background).toBe(selectorSamples.combobox.background)
  expect(selectorSamples.select.borderRadius).toBe(selectorSamples.combobox.borderRadius)
})

test('selector dropdown layers keep an opaque surface above surrounding fields', async ({
  page,
}) => {
  const verifyDropdowns = async () => {
    await page.goto('/translate?book=demo-book&chapter=demo-chapter')
    await expect(page.locator('.text-style-section')).toBeVisible()

    const selectors = [
      {
        trigger: page
          .locator('.text-style-section__field')
          .filter({ hasText: '文本字体' })
          .getByRole('combobox'),
        dropdown: page.locator('.ui-combobox-dropdown'),
      },
      {
        trigger: page
          .locator('.text-style-section__field')
          .filter({ hasText: '排版方向' })
          .getByRole('combobox'),
        dropdown: page.locator('.ui-select-dropdown'),
      },
    ]

    for (const selector of selectors) {
      await selector.trigger.click()
      await expect(selector.dropdown).toBeVisible()
      const surface = await selector.dropdown.evaluate(element => {
        const style = window.getComputedStyle(element)
        return {
          background: style.backgroundColor,
          borderStyle: style.borderStyle,
          position: style.position,
        }
      })
      expect(surface.background).not.toBe('rgba(0, 0, 0, 0)')
      expect(surface.borderStyle).toBe('solid')
      expect(surface.position).toBe('fixed')
      await page.keyboard.press('Escape')
    }
  }

  await verifyDropdowns()
  await enableDarkTheme(page)
  await verifyDropdowns()
})

test('bookshelf empty state keeps its layout contract', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: '我的书架' })).toBeVisible()
  await expect(page.locator('.bookshelf-toolbar__title')).toHaveCSS('color', 'rgb(51, 51, 51)')
  await expect(page).toHaveScreenshot('bookshelf-empty.png', {
    fullPage: true,
    animations: 'disabled',
  })
})

test('book detail modal keeps nested chapter form styling contract', async ({ page }) => {
  await page.unroute('**/*')
  await prepareVisualPage(page, { bookshelfHasBook: true })
  await page.goto('/')
  await page.getByText('Demo Manga').click()
  await expect(page.locator('.book-detail-container')).toBeVisible()
  await page.getByRole('button', { name: /新建章节/ }).click()

  const chapterLabel = page.locator('label[for="chapterTitleInput"]')
  const chapterInput = page.locator('#chapterTitleInput')
  await expect(chapterInput).toBeVisible()
  await expect(chapterLabel).toHaveCSS('display', 'block')
  await expect(chapterInput).toHaveCSS('border-radius', '8px')
  const chapterInputLayout = await chapterInput.evaluate(element => {
    const field = element.closest('.chapter-form-content__field')
    const inputBox = element.getBoundingClientRect()
    const fieldBox = field?.getBoundingClientRect()
    return {
      inputWidth: inputBox.width,
      fieldWidth: fieldBox?.width ?? 0,
    }
  })
  expect(chapterInputLayout.inputWidth).toBeGreaterThan(300)
  expect(Math.abs(chapterInputLayout.inputWidth - chapterInputLayout.fieldWidth)).toBeLessThan(1)
})

test('bookshelf create edit and tag modals keep their form contracts', async ({ page }) => {
  await page.unroute('**/*')
  await prepareVisualPage(page, { bookshelfHasBook: true })
  await page.goto('/')

  await page.getByRole('button', { name: '新建书籍' }).click()
  const createBookModal = page
    .locator('[data-testid="base-dialog-container"]')
    .filter({ hasText: '新建书籍' })
  await expect(createBookModal).toBeVisible()
  await expect(createBookModal.getByLabel('书籍名称')).toHaveCSS('border-radius', '8px')
  await expect(createBookModal).toHaveScreenshot('bookshelf-create-book-modal.png', {
    animations: 'disabled',
  })
  await page.keyboard.press('Escape')

  await page.getByRole('button', { name: /管理标签/ }).click()
  const tagModal = page
    .locator('[data-testid="base-dialog-container"]')
    .filter({ hasText: '标签管理' })
  await expect(tagModal).toBeVisible()
  await expect(tagModal).toHaveScreenshot('bookshelf-tag-manage-modal.png', {
    animations: 'disabled',
  })
  await page.keyboard.press('Escape')

  await page.getByText('Demo Manga').click()
  await page.getByRole('button', { name: '编辑书籍' }).click()
  const editBookModal = page
    .locator('[data-testid="base-dialog-container"]')
    .filter({ hasText: '编辑书籍' })
  await expect(editBookModal).toBeVisible()
  await expect(editBookModal.getByLabel('书籍名称')).toHaveCSS('border-radius', '8px')
  await expect(editBookModal).toHaveScreenshot('bookshelf-edit-book-modal.png', {
    animations: 'disabled',
  })
})

test('book detail delete confirmation keeps BaseModal styling contract', async ({ page }) => {
  await page.unroute('**/*')
  await prepareVisualPage(page, { bookshelfHasBook: true })
  await page.goto('/')
  await page.getByText('Demo Manga').click()
  await page.getByRole('button', { name: '删除书籍' }).click()

  const confirmModal = page.locator('.confirm-modal')
  await expect(confirmModal).toBeVisible()
  await expect(confirmModal.locator('[data-testid="base-dialog-body"]')).toHaveCSS(
    'padding-top',
    '20px'
  )
  await expect(confirmModal).toHaveScreenshot('book-detail-delete-confirm.png', {
    animations: 'disabled',
  })
})

test('translate workspace empty state keeps its layout contract', async ({ page }) => {
  await page.goto('/translate')
  await expect(page.locator('.translate-page')).toBeVisible()
  await expect(page).toHaveScreenshot('translate-empty.png', {
    fullPage: true,
    animations: 'disabled',
  })
})

test('translate loaded workspace keeps fixed sidebar sizing contract', async ({ page }) => {
  await page.goto('/translate?book=demo-book&chapter=demo-chapter')
  await expect(page.getByTestId('translation-result-display')).toBeVisible()
  await expect(
    page.locator('.thumbnail-sidebar').getByRole('button', { name: /选择图片 \d+:/ })
  ).toHaveCount(2)
  await expect(page.locator('.settings-sidebar')).toHaveCSS('width', '300px')
  await expect(page.locator('.settings-sidebar')).toHaveCSS('padding-left', '20px')
  await expect(page.locator('.settings-sidebar')).toHaveCSS('padding-right', '20px')
  await expect(page.locator('.thumbnail-sidebar')).toHaveCSS('width', '230px')
  await expect(page.locator('.thumbnail-sidebar')).toHaveCSS('padding-top', '20px')
  await expect(page.locator('.thumbnail-sidebar')).toHaveCSS('padding-left', '0px')
  await expect(page.locator('.thumbnail-sidebar')).toHaveCSS('padding-right', '0px')
  await expect(page.locator('.thumbnail-sidebar__title')).toHaveCSS('color', 'rgb(44, 62, 80)')
  await expect(page.locator('.translate-shell__main')).toHaveCSS('margin-left', '340px')
  await expect(page.locator('.translate-shell__main')).toHaveCSS('margin-right', '240px')
  await expect(page).toHaveScreenshot('translate-loaded.png', {
    fullPage: true,
    animations: 'disabled',
  })
})

test('translate header keeps enlarged controls inside its surface', async ({ page }) => {
  await page.setViewportSize({ width: 1180, height: 900 })
  await page.goto('/translate?book=demo-book&chapter=demo-chapter')
  await expect(page.getByTestId('translation-result-display')).toBeVisible()

  await page.evaluate(() => {
    document.documentElement.style.fontSize = '200%'
  })

  const surface = page.locator('.product-page-header__content')
  await expect(surface).toBeVisible()
  const surfaceBounds = await surface.boundingBox()
  expect(surfaceBounds).not.toBeNull()

  const visibleRegions = surface.locator(
    '.product-page-header__brand, .product-page-header__nav, .product-page-header__actions'
  )
  const regionCount = await visibleRegions.count()
  for (let index = 0; index < regionCount; index += 1) {
    const bounds = await visibleRegions.nth(index).boundingBox()
    expect(bounds).not.toBeNull()
    expect(bounds!.x).toBeGreaterThanOrEqual(surfaceBounds!.x - 1)
    expect(bounds!.y).toBeGreaterThanOrEqual(surfaceBounds!.y - 1)
    expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(
      surfaceBounds!.x + surfaceBounds!.width + 1
    )
    expect(bounds!.y + bounds!.height).toBeLessThanOrEqual(
      surfaceBounds!.y + surfaceBounds!.height + 1
    )
  }
})

test('translate edit workspace keeps dark editor shell contract', async ({ page }) => {
  await page.goto('/translate?book=demo-book&chapter=demo-chapter')
  await expect(page.getByTestId('translation-result-display')).toBeVisible()
  await page.getByRole('button', { name: '切换编辑模式' }).click()

  const workspace = page.locator('.edit-workspace')
  const toolbar = page.locator('.edit-toolbar')
  await expect(workspace).toBeVisible()
  await expect(toolbar).toBeVisible()
  const workspaceBackground = await workspace.evaluate(
    element => getComputedStyle(element).backgroundColor
  )
  expectCssColorNear(workspaceBackground, [26, 26, 46], 2)
  await expect(toolbar).toHaveCSS('background-image', /linear-gradient/)
  await expect(page).toHaveScreenshot('translate-edit-workspace.png', {
    fullPage: true,
    animations: 'disabled',
  })
})

test('translate edit workspace selected bubble keeps editor panel contract', async ({ page }) => {
  await page.unroute('**/*')
  await prepareVisualPage(page, { editBubbles: true })
  await page.goto('/translate?book=demo-book&chapter=demo-chapter')
  await expect(page.getByTestId('translation-result-display')).toBeVisible()
  await page.getByRole('button', { name: '切换编辑模式' }).click()

  const workspace = page.locator('.edit-workspace')
  const toolbar = page.locator('.edit-toolbar')
  const bubble = page.locator('.bubble-overlay__highlight-box').first()
  await expect(workspace).toBeVisible()
  await expect(toolbar).toBeVisible()
  await expect(bubble).toBeVisible()
  await bubble.click()
  await expect(bubble).toHaveClass(/bubble-overlay__highlight-box--selected/)
  expect(await page.locator('.bubble-overlay__resize-handle').count()).toBeGreaterThanOrEqual(8)
  await expect(page.getByRole('textbox', { name: '译文富文本', exact: true })).toBeVisible()
  await expect(page.locator('.bubble-editor')).toBeVisible()
  await expect(page.getByRole('heading', { name: '文字样式', exact: true })).toBeVisible()
  const colorPicker = page.locator('.bubble-editor__toolbar-color-picker').first()
  await expect(colorPicker.getByRole('button', { name: '文字颜色', exact: true })).toBeVisible()
  await expect(workspace.locator('input[type="color"]')).toHaveCount(0)
  const workspaceBackground = await workspace.evaluate(
    element => getComputedStyle(element).backgroundColor
  )
  expectCssColorNear(workspaceBackground, [26, 26, 46], 2)
  await expect(toolbar).toHaveCSS('background-image', /linear-gradient/)
  await expect(page).toHaveScreenshot('translate-edit-workspace-selected-bubble.png', {
    fullPage: true,
    animations: 'disabled',
  })
  await page.getByRole('button', { name: '修复笔刷', exact: true }).click()
  const shape = page.getByRole('combobox', { name: '修复绘制方式', exact: true })
  await expect(shape).toBeVisible()
  const shapeBounds = await shape.boundingBox()
  const brushBounds = await page.getByRole('button', { name: '修复笔刷', exact: true }).boundingBox()
  expect(shapeBounds!.width).toBeLessThan(160)
  expect(Math.abs(shapeBounds!.y - brushBounds!.y)).toBeLessThan(4)
  expectCssColorNear(await shape.evaluate(element => getComputedStyle(element).color), [255, 255, 255], 3)
  await shape.click()
  await page.getByRole('option', { name: '套索选区', exact: true }).click()
  await expect(shape).toHaveText('套索选区')
})

async function prepareEditorColorPage(page: Page, options: VisualFixtureOptions = {}) {
  await page.unroute('**/*')
  await prepareVisualPage(page, { ...options, editBubbles: true })
  const document = {
    pageId: 'demo-page-1', chapterId: 'demo-chapter', documentRevision: 1,
    defaultFontId: 'font-source-han', pageStyleDefaults: fixtureTextStyle,
    bubbles: [0, 1].map(index => ({
      bubbleId: `demo-bubble-${index + 1}`, ordinal: index + 1, fontId: 'font-source-han',
      payload: { ...demoBubbleState, coords: index ? [150, 800, 410, 930] : demoBubbleState.coords,
        textColor: '#abcdef', fillColor: '#abcdef', strokeColor: '#abcdef' },
    })),
  }
  const mutations: Array<{ op: string; bubbleId?: string; fields?: Record<string, unknown> }> = []
  await page.route('**/api/v2/assets/*', route => route.fulfill({
    contentType: 'image/svg+xml',
    body: `<svg xmlns="http://www.w3.org/2000/svg" width="900" height="1280"><rect width="900" height="1280" fill="white"/><rect x="200" y="600" width="80" height="80" fill="${route.request().url().includes('rendered') ? '#224466' : '#000000'}"/><rect x="350" y="650" width="1" height="1" fill="#887766"/></svg>`,
  }))
  await page.route('**/api/v2/pages/demo-page-1/document', async route => {
    if (route.request().method() === 'PATCH') {
      const command = route.request().postDataJSON()
      mutations.push(...command.mutations)
      for (const mutation of command.mutations) {
        const bubble = document.bubbles.find(item => item.bubbleId === mutation.bubbleId)
        if (bubble && mutation.fields) {
          const { fontId, ...payload } = mutation.fields
          if (typeof fontId === 'string') bubble.fontId = fontId
          Object.assign(bubble.payload, payload)
          // This fixture models the native first-run projection; real engine
          // roundtrips and output pixels are covered by native/UI integration.
          const run = (payload.richText as { runs?: { style: { size_pt: number; color: { c: number[] } } }[] } | undefined)?.runs?.[0]
          if (run) {
            bubble.payload.fontSize = Math.round(run.style.size_pt)
            bubble.payload.textColor = '#' + run.style.color.c.slice(0, 3).map(c => Math.round(c * 255).toString(16).padStart(2, '0')).join('')
          }
        }
      }
      document.documentRevision += 1
      await route.fulfill({ json: { document, mutationResults: command.mutations.map((mutation: { bubbleId: string; clientMutationId: string; op: string }) => ({
        bubbleId: mutation.bubbleId, clientMutationId: mutation.clientMutationId, op: mutation.op,
      })) } })
    } else await route.fulfill({ json: document })
  })
  await page.route('**/api/v2/pages/demo-page-1/render-status', route => route.fulfill({ json: {
    pageId: document.pageId, documentRevision: document.documentRevision, renderedRevision: document.documentRevision,
    renderStatus: 'ready', translatedUrl: '/api/v2/assets/demo-rendered-1',
  } }))
  await page.route('**/api/v2/pages/demo-page-1/editor-document', route => route.fulfill({
    contentType: 'application/x-photocraft', headers: { 'X-Document-Revision': String(document.documentRevision) }, body: Buffer.from('visual-history-fixture'),
  }))
  await page.goto('/translate?book=demo-book&chapter=demo-chapter')
  await expect(page.getByTestId('translation-result-display')).toBeVisible()
  await page.getByRole('button', { name: '切换编辑模式' }).click()
  await expect(page.locator('.bubble-overlay__highlight-box')).toHaveCount(4)
  await expect(page.getByRole('button', { name: '文字颜色', exact: true })).toBeEnabled()
  return { document, mutations }
}

test('reading order keeps the number field clear of the text and saves the displayed order', async ({ page }) => {
  const { document } = await prepareEditorColorPage(page)
  await page.getByTitle('调整本页文本框的阅读顺序').click()
  const panel = page.getByRole('region', { name: '文本框阅读顺序' })
  const rows = panel.getByRole('listitem')
  await expect(rows).toHaveCount(2)
  for (const width of [1600, 1280, 1024]) {
    await page.setViewportSize({ width, height: 900 })
    const gaps = await rows.evaluateAll(items => items.map(row => {
      const field = row.querySelector('input')!.getBoundingClientRect()
      const text = row.querySelector('.reading-order-panel__text')!.getBoundingClientRect()
      return text.left - field.right
    }))
    expect(Math.min(...gaps), `sidebar at ${width}px`).toBeGreaterThan(0)
  }

  const boxes = page.locator('.bubble-overlay').first().locator('.bubble-overlay__highlight-box')
  const labels = boxes.locator('.bubble-overlay__index')
  await boxes.nth(1).click()
  await expect(labels).toHaveText(['2', '1'])
  await rows.first().getByTitle('拖动排序').dragTo(rows.last())
  await expect(labels).toHaveText(['1', '2'])
  await rows.last().getByRole('spinbutton').fill('1')
  const saved = page.waitForRequest(request =>
    request.method() === 'PATCH' && request.url().endsWith('/pages/demo-page-1/document'))
  await panel.getByRole('button', { name: '保存顺序' }).click()
  expect((await saved).postDataJSON()).toMatchObject({
    baseRevision: 1,
    mutations: [],
    readingOrder: document.bubbles.map(bubble => bubble.bubbleId).reverse(),
  })
})

test('ordinary editor expanded sections stay aligned in a narrow sidebar', async ({ page }, testInfo) => {
  const fontLabel = '[toolbox]黑体-简繁-ExtraLight(v2.4)'
  const fixture = await prepareEditorColorPage(page, { fontLabel })
  const checkControls = async () => {
    const picker = page.getByRole('combobox', { name: '字体', exact: true })
    const value = picker.locator('.ui-combobox-value')
    const font = (await picker.boundingBox())!
    const sizeInput = page.getByRole('spinbutton', { name: '字号', exact: true })
    const size = (await sizeInput.boundingBox())!
    await expect(picker).toHaveAttribute('title', fontLabel)
    await expect(value).toHaveText(fontLabel)
    await expect(value).toHaveCSS('white-space', 'nowrap')
    expect(await value.evaluate(el => el.scrollWidth <= el.clientWidth && el.scrollHeight <= el.clientHeight)).toBe(true)
    expect(size.width).toBeGreaterThanOrEqual(64)
    expect(size.width).toBeLessThanOrEqual(80)
    expect(size.height).toBe(36)
    expect(font.height).toBe(size.height)
    if (font.x < size.x) expect(font.y).toBe(size.y)
    else expect(font.y + font.height).toBeLessThan(size.y)
    for (const name of ['行间距', '字距', '字宽', '字高', '旋转角度', '描边宽度']) {
      const field = (await page.getByRole('spinbutton', { name, exact: true }).boundingBox())!
      expect(field.height).toBe(size.height)
    }
    expect(await page.locator('.bubble-editor').evaluate(element => element.scrollWidth <= element.clientWidth)).toBe(true)
  }
  await expect(page.getByRole('heading', { name: '文字样式', exact: true })).toBeVisible()
  await checkControls()
  await page.screenshot({ path: testInfo.outputPath('current-sidebar-default.png') })
  await page.setViewportSize({ width: 1280, height: 800 })
  await expect(page.getByText('更多排版', { exact: true })).toHaveCount(0)
  await expect(page.getByRole('spinbutton', { name: '字宽', exact: true })).toBeVisible()
  await expect(page.getByRole('spinbutton', { name: '字高', exact: true })).toBeVisible()
  for (const title of ['常用样式', '字号预设']) await page.getByText(title, { exact: true }).click()
  const divider = (await page.locator('.edit-image-comparison__editor-resize-handle--vertical').boundingBox())!
  await page.mouse.move(divider.x + divider.width / 2, divider.y + 200)
  await page.mouse.down()
  await page.mouse.move(1270, divider.y + 200)
  await page.mouse.up()
  const editor = page.locator('.bubble-editor')
  const panel = page.locator('.edit-image-comparison__editor-panel')
  await expect.poll(async () => Math.round((await panel.boundingBox())!.width)).toBe(300)
  await checkControls()
  expect(await editor.evaluate(element => element.scrollWidth <= element.clientWidth)).toBe(true)
  for (const selector of ['.bubble-editor__toolbar-row--actions', '.bubble-editor__toolbar-row--typography']) {
    const fields = await page.locator(selector).evaluate(element => Array.from(element.children).map(child => {
      const rect = child.getBoundingClientRect()
      return { left: rect.left, right: rect.right, top: rect.top }
    }))
    for (let i = 1; i < fields.length; i++) {
      if (Math.abs(fields[i]!.top - fields[i - 1]!.top) < 2) expect(fields[i]!.left - fields[i - 1]!.right).toBeGreaterThanOrEqual(6)
      else expect(fields[i]!.top).toBeGreaterThan(fields[i - 1]!.top)
    }
  }
  await page.getByRole('textbox', { name: '样式名称', exact: true }).scrollIntoViewIfNeeded()
  for (const row of await page.locator('.bubble-editor__favorite-row').all()) {
    expect(await row.evaluate(element => element.scrollWidth <= element.clientWidth)).toBe(true)
    const children = await row.evaluate(element => Array.from(element.children).map(child => child.getBoundingClientRect().top))
    expect(Math.max(...children) - Math.min(...children)).toBeLessThan(3)
  }
  await expect(panel).toHaveScreenshot('ordinary-editor-expanded-sidebar.png', { animations: 'disabled' })
  await page.route('**/api/v2/chapters/demo-chapter/text-export?*', route => route.fulfill({ json: { pages: [{
    page_id: 'demo-page-2', page_number: 2, document_revision: 1,
    bubbles: [{ bubble_id: 'search-long-text', translated_text: '这是用于检查长译文结果的对白。'.repeat(20) }],
  }] } }))
  await page.getByRole('button', { name: '章节查找替换', exact: true }).click()
  await page.getByRole('textbox', { name: '查找译文', exact: true }).fill('检查长译文')
  await expect(page.locator('.chapter-text-search__result')).toHaveCount(1)
  expect(await page.locator('.chapter-text-search').evaluate(element => element.scrollWidth <= element.clientWidth)).toBe(true)
  await expect(panel).toHaveScreenshot('ordinary-editor-search-sidebar.png', { animations: 'disabled' })
  expect(fixture.mutations).toHaveLength(0)
})

test('selected characters stay visible while ordinary editor style controls own focus', async ({ page }, testInfo) => {
  const fixture = await prepareEditorColorPage(page)
  const input = page.getByRole('textbox', { name: '译文富文本', exact: true })
  const editor = page.locator('.rich-text-input')
  const highlighted = editor.locator('.rich-text-input__selection')
  await input.fill('甲乙丙丁戊己')
  await expect.poll(() => fixture.document.bubbles[0]!.payload.translatedText).toBe('甲乙丙丁戊己')
  await page.getByRole('button', { name: '已自动保存', exact: true }).waitFor()
  const writesBeforeSelection = fixture.mutations.length
  await input.press('Control+End')
  for (let i = 0; i < 4; i++) await input.press('Shift+ArrowLeft')
  await expect(page.locator('.bubble-editor__text-scope')).toHaveText('已选 4 个字')
  await expect(highlighted).toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  expect(await page.evaluate(() => window.getSelection()?.toString())).toBe('丙丁戊己')
  const size = page.getByRole('spinbutton', { name: '字号', exact: true })
  await size.click()
  await expect(size).toBeFocused()
  await expect(highlighted).not.toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  expect(fixture.mutations).toHaveLength(writesBeforeSelection)
  await size.fill('77')
  await size.press('ArrowUp')
  await expect(size).toBeFocused()
  await expect(size).toHaveValue('79')
  await expect(highlighted).toHaveText('丙丁戊己')
  await expect(input.locator('[data-saber-run]').filter({ hasText: '丙丁戊己' })).toHaveCSS('font-size', '24px')
  await expect.poll(() => (fixture.document.bubbles[0]!.payload as {
    richText?: { runs: { len: number; style: { size_pt: number } }[] }
  }).richText?.runs.map(run => [run.len, run.style.size_pt])).toEqual([[6, 28], [12, 79]])
  expect(JSON.stringify(fixture.document)).not.toContain('rich-text-input__selection')
  await page.evaluate(() => {
    const scope = window as unknown as { copiedEditorText: string }
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
      writeText: async (text: string) => { scope.copiedEditorText = text },
    } })
  })
  await page.getByRole('button', { name: '复制选中', exact: true }).click()
  expect(await page.evaluate(() => (window as unknown as { copiedEditorText: string }).copiedEditorText)).toBe('丙丁戊己')
  const font = page.getByRole('combobox', { name: '字体', exact: true })
  await font.click()
  await expect(page.getByRole('listbox')).toBeVisible()
  await expect(highlighted).not.toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: '文字颜色', exact: true }).click()
  const hex = page.getByRole('dialog', { name: '文字颜色', exact: true }).getByRole('textbox', { name: 'HEX 色值' })
  await hex.click()
  await expect(hex).toBeFocused()
  await expect(highlighted).toHaveText('丙丁戊己')
  await expect(highlighted).not.toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  await page.keyboard.press('Escape')
  await page.screenshot({ path: testInfo.outputPath('retained-selection-style-control.png') })
  await input.focus()
  await expect.poll(() => page.evaluate(() => window.getSelection()?.toString())).toBe('丙丁戊己')
  await input.press('Control+End')
  await expect.poll(() => page.evaluate(() => window.getSelection()?.isCollapsed)).toBe(true)
  await expect(page.locator('.bubble-editor__text-scope')).toHaveText('整框文字')
  for (let i = 1; i <= 2; i++) {
    await input.press('Shift+ArrowLeft')
    await expect(page.locator('.bubble-editor__text-scope')).toHaveText(`已选 ${i} 个字`)
  }
  await expect(page.locator('.bubble-editor__text-scope')).toHaveText('已选 2 个字')
  await expect(highlighted).toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  expect(await page.evaluate(() => window.getSelection()?.toString())).toBe('戊己')
  await size.click()
  await expect(highlighted).toHaveText('戊己')
  await expect(highlighted).not.toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  await page.locator('.edit-image-comparison__image-panel--original').click({ position: { x: 15, y: 70 } })
  await expect(page.locator('.bubble-editor__text-scope')).toHaveText('整框文字')
  await expect(highlighted).toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  await page.getByRole('button', { name: '复制整框', exact: true }).click()
  expect(await page.evaluate(() => (window as unknown as { copiedEditorText: string }).copiedEditorText)).toBe('甲乙丙丁戊己')
  await page.getByLabel('气泡 2', { exact: true }).first().click()
  await expect(editor.locator('.rich-text-input__selection')).toHaveCount(0)
  await page.getByRole('button', { name: '下一张图片', exact: true }).click()
  await expect(page.locator('.rich-text-input[data-selection-active]')).toHaveCount(0)
})

test('retained selection crosses paragraphs and mixed character styles without changing content', async ({ page }) => {
  const fixture = await prepareEditorColorPage(page)
  const input = page.getByRole('textbox', { name: '译文富文本', exact: true })
  await input.fill('甲乙\n丙😀丁戊')
  await expect.poll(() => fixture.document.bubbles[0]!.payload.translatedText).toBe('甲乙\n丙😀丁戊')
  await input.press('Control+End')
  for (let i = 0; i < 6; i++) await input.press('Shift+ArrowLeft')
  await expect(page.locator('.bubble-editor__text-scope')).toHaveText('已选 6 个字')
  const selected = await page.evaluate(() => window.getSelection()?.toString().replace(/\n+/g, '\n'))
  expect(selected).toBe('乙\n丙😀丁戊')
  const tracking = page.getByRole('spinbutton', { name: '字距', exact: true })
  await tracking.fill('5')
  await expect(tracking).toBeFocused()
  const highlighted = page.locator('.rich-text-input__selection')
  expect((await highlighted.allTextContents()).join('')).toBe(selected!.replaceAll('\n', ''))
  for (const part of await highlighted.all()) await expect(part).not.toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
  await expect(page.locator('.bubble-editor__text-scope')).toHaveText('已选 6 个字')
  await page.getByRole('button', { name: '加粗', exact: true }).click()
  expect((await highlighted.allTextContents()).join('')).toBe('乙丙😀丁戊')
  await expect.poll(() => fixture.document.bubbles[0]!.payload.translatedText).toBe('甲乙\n丙😀丁戊')
})

test('mixed character percentages step from their normal values and survive reload', async ({ page }, testInfo) => {
  const fixture = await prepareEditorColorPage(page)
  const input = page.getByRole('textbox', { name: '译文富文本', exact: true })
  const otherFrames = JSON.stringify(fixture.document.bubbles.slice(1))
  const coords = [...fixture.document.bubbles[0]!.payload.coords]
  await input.fill('甲乙丙丁')
  await input.press('Control+End')
  await input.press('Shift+ArrowLeft')
  await input.press('Shift+ArrowLeft')
  await expect(page.locator('.bubble-editor__text-scope')).toHaveText('已选 2 个字')
  const width = page.getByRole('spinbutton', { name: '字宽', exact: true })
  const height = page.getByRole('spinbutton', { name: '字高', exact: true })
  const tracking = page.getByRole('spinbutton', { name: '字距', exact: true })
  await width.fill('110')
  await height.fill('120')
  await tracking.fill('5')
  await input.press('Control+A')
  await expect(page.locator('.bubble-editor__text-scope')).toHaveText('已选 4 个字')
  await expect(width).toHaveValue('')
  await expect(height).toHaveValue('')
  await expect(tracking).toHaveValue('')
  await width.press('ArrowUp')
  await expect(width).toHaveValue('101')
  await height.press('ArrowDown')
  await expect(height).toHaveValue('99')
  await tracking.press('ArrowUp')
  await expect(tracking).toHaveValue('1')
  const styles = () => (fixture.document.bubbles[0]!.payload.richText as {
    runs: { style: Record<string, unknown> }[]
  } | undefined)?.runs.map(run => run.style) ?? []
  await expect.poll(() => styles().length > 0 && styles().every(style => style.horizontal_scale === 1.01
    && style.vertical_scale === 0.99 && style.tracking === 10)).toBe(true)
  expect(fixture.document.bubbles[0]!.payload.coords).toEqual(coords)
  expect(JSON.stringify(fixture.document.bubbles.slice(1))).toBe(otherFrames)
  await page.getByRole('button', { name: '已自动保存', exact: true }).waitFor()
  await page.reload()
  await page.getByRole('button', { name: '切换编辑模式', exact: true }).click()
  await expect(width).toHaveValue('101')
  await expect(height).toHaveValue('99')
  await expect(tracking).toHaveValue('1')
  await expect(input).toHaveText('甲乙丙丁')
  await page.screenshot({ path: testInfo.outputPath('mixed-percentages-reloaded.png') })
})

test('Escape closes shortcut help before leaving the ordinary editor', async ({ page }) => {
  await prepareEditorColorPage(page)
  const help = page.getByRole('button', { name: '快捷键', exact: true })
  const tooltip = page.getByRole('tooltip')
  await help.click()
  await expect(tooltip).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(tooltip).not.toBeVisible()
  await expect(page.getByRole('textbox', { name: '译文富文本', exact: true })).toBeVisible()
  await help.click()
  await expect(tooltip).toBeVisible()
  await page.keyboard.press('Escape')
  await page.keyboard.press('Escape')
  await expect(page.locator('.edit-workspace')).not.toBeVisible()
})

test('scrolling over a focused typography number scrolls the sidebar without editing its value', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 720 })
  const fixture = await prepareEditorColorPage(page)
  const height = page.getByRole('spinbutton', { name: '字高', exact: true })
  await height.fill('110')
  await height.press('Tab')
  await page.getByRole('button', { name: '已自动保存', exact: true }).waitFor()
  await height.click()
  const panel = page.locator('.bubble-editor')
  const top = await panel.evaluate(element => element.scrollTop)
  const writes = fixture.mutations.length
  await height.hover()
  await page.mouse.wheel(0, 300)
  await expect(height).toHaveValue('110')
  await expect.poll(() => panel.evaluate(element => element.scrollTop)).toBeGreaterThan(top)
  expect(fixture.mutations).toHaveLength(writes)
  await height.click()
  await height.press('ArrowUp')
  await expect(height).toHaveValue('111')
})

test('view controls retain menu focus so Escape does not exit editing', async ({ page }) => {
  await prepareEditorColorPage(page)
  await page.locator('.edit-toolbar__comparison summary').click()
  await page.getByRole('button', { name: '切换布局', exact: true }).click()
  await page.keyboard.press('Escape')
  await expect(page.locator('.edit-toolbar__comparison')).not.toHaveAttribute('open')
  await expect(page.getByRole('textbox', { name: '译文富文本', exact: true })).toBeVisible()
})

test('editor preserves decimal stroke widths through keyboard steps and reload', async ({ page }) => {
  const { document } = await prepareEditorColorPage(page)
  const width = page.getByRole('spinbutton', { name: '描边宽度', exact: true })
  await expect(width).toHaveAttribute('step', '0.1')
  await width.fill('')
  await width.pressSequentially('1.2')
  await expect.poll(() => document.bubbles[0]!.payload.strokeWidth).toBe(1.2)
  await width.press('ArrowUp')
  await expect(width).toHaveValue('2.2')
  await expect.poll(() => document.bubbles[0]!.payload.strokeWidth).toBe(2.2)
  await width.press('ArrowDown')
  await expect(width).toHaveValue('1.2')
  await expect.poll(() => document.bubbles[0]!.payload.strokeWidth).toBe(1.2)

  await page.reload()
  await page.getByRole('button', { name: '切换编辑模式' }).click()
  await expect(width).toHaveValue('1.2')
  await width.fill('0')
  await width.press('ArrowDown')
  await expect(width).toHaveValue('0')
  await expect.poll(() => document.bubbles[0]!.payload.strokeWidth).toBe(0)
})

test('brush shortcuts release after focus moves into stroke and color controls', async ({ page }) => {
  await prepareEditorColorPage(page)
  for (const [key, label] of [['r', '修复笔刷'], ['u', '还原笔刷']] as const) {
    const brush = page.getByRole('button', { name: label, exact: true })
    for (const target of ['input', 'popover', 'slider']) {
      await page.locator('.edit-workspace').focus()
      await page.keyboard.down(key)
      await expect(brush).toHaveAttribute('aria-pressed', 'true')
      if (target === 'input') await page.getByRole('spinbutton', { name: '描边宽度', exact: true }).click()
      else {
        await page.getByRole('button', { name: '描边颜色', exact: true }).click()
        if (target === 'slider') await page.getByRole('slider', { name: '色盘', exact: true }).focus()
      }
      await page.keyboard.up(key)
      await expect(brush).toHaveAttribute('aria-pressed', 'false')
      if (target !== 'input') {
        await expect(page.getByRole('dialog', { name: '描边颜色', exact: true })).toBeVisible()
        await page.keyboard.press('Escape')
      }
    }
    await brush.click()
    await page.getByRole('spinbutton', { name: '描边宽度', exact: true }).focus()
    await page.keyboard.down(key)
    await page.locator('.edit-workspace').focus()
    await page.keyboard.up(key)
    await expect(brush).toHaveAttribute('aria-pressed', 'true')
    await brush.click()
  }
})

for (const target of ['palette', 'image picker']) {
  test(`saving a stroke width keeps the active ${target} open`, async ({ page }) => {
    const { document } = await prepareEditorColorPage(page)
    let releaseSave!: () => void
    const saving = new Promise<void>(resolve => { releaseSave = resolve })
    await page.route('**/api/v2/pages/demo-page-1/document', async route => {
      if (route.request().method() === 'PATCH') await saving
      await route.fallback()
    })
    const saved = page.waitForResponse(response => response.request().method() === 'PATCH'
      && response.url().endsWith('/api/v2/pages/demo-page-1/document'))
    await page.getByRole('spinbutton', { name: '描边宽度', exact: true }).fill('0.5')
    await page.getByRole('button', { name: '描边颜色', exact: true }).click()
    const popover = page.getByRole('dialog', { name: '描边颜色', exact: true })
    await expect(popover).toBeVisible()
    if (target === 'image picker') await popover.getByRole('button', { name: '从图片取色' }).click()
    const rendered = page.waitForResponse(response => response.url().endsWith('/api/v2/pages/demo-page-1/render-status'))
    releaseSave()
    await saved
    await rendered
    await expect.poll(() => document.bubbles[0]!.payload.strokeWidth).toBe(0.5)
    if (target === 'palette') await expect(popover).toBeVisible()
    else await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeVisible()
  })
}

test.describe('editor image color picking', () => {
  test.use({ deviceScaleFactor: 2 })

  test('color popovers stay beside their buttons without covering either image', async ({ page }, testInfo) => {
    const fixture = await prepareEditorColorPage(page)
    const editor = page.locator('.bubble-editor').first()
    for (const label of ['文字颜色', '背景填充颜色', '描边颜色']) {
      const trigger = page.getByRole('button', { name: label, exact: true })
      await trigger.click()
      const popover = page.getByRole('dialog', { name: label, exact: true })
      await expect(popover).toBeVisible()
      await expect(trigger).toHaveAttribute('aria-expanded', 'true')
      await expect(popover).not.toHaveAttribute('aria-modal', 'true')
      const buttonBox = (await trigger.boundingBox())!
      const box = (await popover.boundingBox())!
      const panel = (await editor.boundingBox())!
      expect(box.width).toBeLessThanOrEqual(300)
      expect(box.height).toBeLessThan(400)
      expect(box.x).toBeGreaterThanOrEqual(panel.x)
      expect(box.x + box.width).toBeLessThanOrEqual(panel.x + panel.width)
      expect(box.x).toBeLessThan(buttonBox.x + buttonBox.width)
      expect(box.x + box.width).toBeGreaterThan(buttonBox.x)
      const gap = Math.min(Math.abs(box.y - buttonBox.y - buttonBox.height), Math.abs(buttonBox.y - box.y - box.height))
      expect(gap).toBeLessThanOrEqual(8)
      for (const imagePanel of await page.locator('.edit-image-comparison__image-panel').all()) {
        const image = (await imagePanel.boundingBox())!
        const overlapX = Math.min(box.x + box.width, image.x + image.width) - Math.max(box.x, image.x)
        const overlapY = Math.min(box.y + box.height, image.y + image.height) - Math.max(box.y, image.y)
        expect(overlapX <= 0 || overlapY <= 0).toBe(true)
      }
      if (label === '文字颜色') await page.screenshot({ path: testInfo.outputPath('anchored-color-popover.png') })
      await trigger.click()
      await expect(popover).toBeHidden()
    }
    expect(fixture.mutations).toHaveLength(0)
  })

  test('color popovers follow panel scrolling and viewport resizing, then dismiss without blocking the editor', async ({ page }) => {
    const fixture = await prepareEditorColorPage(page)
    await page.setViewportSize({ width: 1440, height: 660 })
    await page.getByText('字号预设', { exact: true }).click()
    const editor = page.locator('.bubble-editor').first()
    const styleSection = editor
    await styleSection.evaluate(element => { element.scrollTop = 0 })
    const trigger = page.getByRole('button', { name: '文字颜色', exact: true })
    await trigger.click()
    const popover = page.getByRole('dialog', { name: '文字颜色', exact: true })
    await expect(popover).toBeVisible()
    const initialAnchor = (await trigger.boundingBox())!
    expect(await styleSection.evaluate(element => element.scrollHeight - element.clientHeight)).toBeGreaterThan(30)
    await styleSection.evaluate(element => { element.scrollTop += 30 })
    await expect.poll(async () => (await trigger.boundingBox())!.y).toBeLessThan(initialAnchor.y - 20)
    // When the palette fills the available height its top stays at the panel
    // edge; its bottom still follows the moving trigger with the same gap.
    await expect.poll(async () => {
      const box = (await popover.boundingBox())!
      const anchor = (await trigger.boundingBox())!
      return Math.min(Math.abs(box.y + box.height + 6 - anchor.y), Math.abs(box.y - anchor.y - anchor.height - 6))
    }).toBeLessThan(2)
    await page.setViewportSize({ width: 1280, height: 660 })
    await expect.poll(async () => {
      const box = (await popover.boundingBox())!
      const panel = (await editor.boundingBox())!
      return box.x >= panel.x && box.x + box.width <= panel.x + panel.width && box.y >= panel.y && box.y + box.height <= panel.y + panel.height
    }).toBe(true)
    await popover.getByRole('textbox', { name: 'HEX 色值' }).fill('#123456')
    const image = (await page.locator('.edit-image-comparison__image-panel--original').boundingBox())!
    await page.mouse.click(image.x + 20, image.y + 70)
    await expect(popover).toBeHidden()
    await expect(page.locator('.edit-workspace')).toBeVisible()
    await expect.poll(() => fixture.document.bubbles[0]!.payload.textColor).toBe('#123456')
    await trigger.click()
    await expect(popover.getByRole('textbox', { name: 'HEX 色值' })).toHaveValue('#123456')
    await popover.getByRole('button', { name: '关闭', exact: true }).focus()
    await page.keyboard.press('Tab')
    await expect(popover).toBeHidden()
    await trigger.click()
    await styleSection.evaluate(element => { element.scrollTop = element.scrollHeight })
    await expect(popover).toBeHidden()
    await expect.poll(() => fixture.document.bubbles[0]!.payload.textColor).toBe('#123456')
  })

  test('continuous palette updates HEX and RGB and saves each color field without confirmation', async ({ page }, testInfo) => {
    const fixture = await prepareEditorColorPage(page)
    for (const [label, field] of [['文字颜色', 'textColor'], ['背景填充颜色', 'fillColor'], ['描边颜色', 'strokeColor']] as const) {
      await page.getByRole('button', { name: label, exact: true }).click()
      const popover = page.getByRole('dialog', { name: label, exact: true })
      const hue = popover.getByRole('slider', { name: '色相', exact: true })
      const palette = popover.getByRole('slider', { name: '色盘', exact: true })
      await hue.focus()
      await page.keyboard.press('Home')
      const box = (await palette.boundingBox())!
      await page.mouse.click(box.x + box.width * 0.75, box.y + box.height * 0.25)
      await expect(popover.getByRole('textbox', { name: 'HEX 色值' })).toHaveValue('#bf3030')
      await expect(popover.getByRole('spinbutton', { name: '红（R）', exact: true })).toHaveValue('191')
      await expect(popover.getByRole('spinbutton', { name: '绿（G）', exact: true })).toHaveValue('48')
      await expect.poll(() => fixture.document.bubbles[0]!.payload[field]).toBe('#bf3030')
      if (field === 'textColor') await page.screenshot({ path: testInfo.outputPath('color-palette.png') })
      await expect(popover).toBeVisible()
      await page.keyboard.press('Escape')
      await expect.poll(() => fixture.document.bubbles[0]!.payload[field]).toBe('#bf3030')
      expect(fixture.document.bubbles[1]!.payload[field]).toBe('#abcdef')
    }
    expect(fixture.mutations.length).toBeGreaterThanOrEqual(3)
  })

  test('palette captures outside drags, retains hue at black, and handles keyboard editing without workspace shortcuts', async ({ page }) => {
    const fixture = await prepareEditorColorPage(page)
    await page.getByRole('button', { name: '文字颜色', exact: true }).click()
    const popover = page.getByRole('dialog', { name: '文字颜色', exact: true })
    const palette = popover.getByRole('slider', { name: '色盘', exact: true })
    await popover.getByRole('textbox', { name: 'HEX 色值' }).fill('#0000ff')
    const box = (await palette.boundingBox())!
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
    await page.mouse.down()
    await page.mouse.move(box.x + box.width + 20, box.y + box.height + 20)
    await expect(popover.getByRole('textbox', { name: 'HEX 色值' })).toHaveValue('#000000')
    await page.mouse.move(box.x + box.width * 0.75, box.y + box.height * 0.25)
    await page.mouse.up()
    await expect(popover.getByRole('textbox', { name: 'HEX 色值' })).toHaveValue('#3030bf')
    await expect(popover.getByRole('slider', { name: '色相', exact: true })).toHaveValue('240')
    await page.keyboard.press('Home')
    await expect(popover.getByRole('textbox', { name: 'HEX 色值' })).toHaveValue('#bfbfbf')
    await page.keyboard.press('Delete')
    expect(fixture.document.bubbles).toHaveLength(2)
    await page.keyboard.press('Escape')
    await expect(popover).toBeHidden()
    await expect(page.locator('.edit-workspace')).toBeVisible()
    await expect.poll(() => fixture.document.bubbles[0]!.payload.textColor).toBe('#bfbfbf')
  })

  test('clearing a HEX error does not resample a shifted palette on pointer release', async ({ page }) => {
    const fixture = await prepareEditorColorPage(page)
    await page.setViewportSize({ width: 1500, height: 1000 })
    await page.getByRole('button', { name: '文字颜色', exact: true }).click()
    const popover = page.getByRole('dialog', { name: '文字颜色', exact: true })
    const hex = popover.getByRole('textbox', { name: 'HEX 色值' })
    const palette = popover.getByRole('slider', { name: '色盘', exact: true })
    await hex.fill('#ff0000')
    await hex.fill('#oops')
    await expect(hex).toHaveAttribute('aria-invalid', 'true')
    const before = (await palette.boundingBox())!
    await page.mouse.move(before.x + before.width * 0.75, before.y + before.height * 0.25)
    await page.mouse.down()
    await expect(hex).toHaveValue('#bf3030')
    // The compact editor may clamp the palette vertically, so clearing the
    // error need not move its top. A width change guarantees repositioning
    // during the held gesture without relying on that incidental layout.
    await page.setViewportSize({ width: 1600, height: 1000 })
    await expect.poll(async () => (await palette.boundingBox())!.x).not.toBe(before.x)
    await page.mouse.up()
    await expect(hex).toHaveValue('#bf3030')
    await expect(popover).toBeVisible()
    await expect.poll(() => fixture.document.bubbles[0]!.payload.textColor).toBe('#bf3030')
    expect(fixture.document.bubbles[0]!.payload.coords).toEqual(demoBubbleState.coords)
    expect(fixture.document.bubbles[1]!.payload.textColor).toBe('#abcdef')
    expect(fixture.mutations.length).toBeGreaterThan(0)
  })

  test('a fractional pointer position samples a single image pixel without a compatibility drag', async ({ page }) => {
    const fixture = await prepareEditorColorPage(page)
    await page.getByRole('button', { name: '缩小', exact: true }).click()
    await page.getByRole('button', { name: '文字颜色', exact: true }).click()
    await page.getByRole('dialog').getByRole('button', { name: '从图片取色', exact: true }).click()
    const image = page.locator('.edit-image-comparison__image-panel--original img')
    await expect.poll(() => image.evaluate(im => im.complete && im.naturalWidth === 900)).toBe(true)
    const bounds = (await image.boundingBox())!
    const transform = await page.locator('.edit-image-comparison__image-panel--original .edit-image-comparison__canvas-wrapper').getAttribute('style')
    await page.mouse.move(bounds.x + 350.5 / 900 * bounds.width, bounds.y + 650.5 / 1280 * bounds.height)
    await page.mouse.down()
    await page.mouse.move(bounds.x + 30, bounds.y + 30)
    await page.mouse.up()
    await expect.poll(() => fixture.document.bubbles[0]!.payload.textColor).toBe('#887766')
    expect(fixture.mutations).toHaveLength(1)
    expect(fixture.document.bubbles[0]!.payload.coords).toEqual(demoBubbleState.coords)
    await expect(page.locator('.edit-image-comparison__image-panel--original .edit-image-comparison__canvas-wrapper')).toHaveAttribute('style', transform!)
  })

  for (const sample of [
    { label: '文字颜色', field: 'textColor', panel: 'original', x: 240, color: '#000000', zoom: '放大' },
    { label: '背景填充颜色', field: 'fillColor', panel: 'translated', x: 370, color: '#ffffff', zoom: '缩小' },
    { label: '描边颜色', field: 'strokeColor', panel: 'translated', x: 240, color: '#224466', zoom: '放大' },
  ] as const) {
    test(`${sample.field} samples decoded pixels and persists to the selected bubble`, async ({ page }, testInfo) => {
      const fixture = await prepareEditorColorPage(page)
      await page.getByRole('button', { name: sample.zoom, exact: true }).click()
      await page.getByRole('button', { name: sample.label, exact: true }).click()
      const dialog = page.getByRole('dialog', { name: sample.label, exact: true })
      await expect(dialog).toBeVisible()
      if (sample.field === 'textColor') await dialog.screenshot({ path: testInfo.outputPath('color-popover.png') })
      await dialog.getByRole('button', { name: '从图片取色', exact: true }).click()
      await expect(dialog).toBeHidden()
      await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeVisible()
      for (const overlay of await page.locator('.bubble-overlay').all()) await expect(overlay).toBeHidden()

      const image = page.locator(`.edit-image-comparison__image-panel--${sample.panel} img`)
      await expect.poll(() => image.evaluate(image => image.complete && image.naturalWidth === 900)).toBe(true)
      const bounds = (await image.boundingBox())!
      await page.mouse.click(bounds.x + (sample.x + 0.5) / 900 * bounds.width, bounds.y + 640.5 / 1280 * bounds.height)
      await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeHidden()
      await expect.poll(() => fixture.mutations.length).toBe(1)
      expect(fixture.mutations[0]).toMatchObject({ op: 'patch', bubbleId: 'demo-bubble-1', fields: sample.field === 'textColor'
        ? { richText: expect.objectContaining({ runs: [expect.objectContaining({ style: expect.objectContaining({ color: expect.any(Object) }) })] }) }
        : { [sample.field]: sample.color } })
      expect(fixture.document.bubbles[1]!.payload[sample.field]).toBe('#abcdef')
      await expect(page.locator('.bubble-overlay__highlight-box--selected').first()).toBeVisible()
      await page.getByRole('button', { name: sample.label, exact: true }).click()
      await expect(page.getByRole('dialog').getByRole('textbox', { name: 'HEX 色值' })).toHaveValue(sample.color)
    })
  }

  test('cancel, bubble changes and page navigation restore editor controls without color writes', async ({ page }) => {
    const fixture = await prepareEditorColorPage(page)
    const start = async () => {
      await page.getByRole('button', { name: '文字颜色', exact: true }).click()
      await page.getByRole('dialog').getByRole('button', { name: '从图片取色', exact: true }).click()
      await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeVisible()
    }
    await page.getByRole('button', { name: '文字颜色', exact: true }).click()
    await page.keyboard.press('Escape')
    await expect(page.getByRole('dialog')).toBeHidden()
    await expect(page.locator('.edit-workspace')).toBeVisible()

    await start()
    await page.keyboard.press('Delete')
    await page.keyboard.press('d')
    await page.keyboard.press('r')
    await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeVisible()
    await expect(page.locator('.bubble-overlay__highlight-box')).toHaveCount(4)
    await page.keyboard.press('Escape')
    await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeHidden()
    await expect(page.locator('.edit-workspace')).toBeVisible()

    await start()
    await page.getByRole('button', { name: '取消取色', exact: true }).click()
    await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeHidden()
    await expect(page.locator('.bubble-overlay__highlight-box--selected').first()).toHaveAttribute('data-index', '0')

    await start()
    await page.getByRole('button', { name: '取消取色', exact: true }).focus()
    await page.keyboard.press('Enter')
    await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeHidden()

    await start()
    await page.getByRole('button', { name: '下一个气泡', exact: true }).click()
    await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeHidden()
    await expect(page.locator('.bubble-overlay__highlight-box--selected').first()).toHaveAttribute('data-index', '1')

    await start()
    await page.getByRole('button', { name: '下一张图片', exact: true }).click()
    await expect(page.getByRole('button', { name: '取消取色', exact: true })).toBeHidden()
    await expect(page.locator('.bubble-overlay__highlight-box')).toHaveCount(0)
    expect(fixture.mutations).toHaveLength(0)
  })
})

test('drawing a bubble persists integer image coordinates', async ({ page }) => {
  await page.goto('/translate?book=demo-book&chapter=demo-chapter')
  await expect(page.getByTestId('translation-result-display')).toBeVisible()
  await page.getByRole('button', { name: '切换编辑模式' }).click()
  await expect(page.locator('.edit-workspace')).toBeVisible()
  const addButton = page.getByRole('button', { name: '添加' })
  await expect(addButton).toBeEnabled()
  await addButton.click()
  await expect(addButton).toHaveAttribute('aria-pressed', 'true')

  const wrapper = page
    .locator('.edit-image-comparison__image-panel--translated .edit-image-comparison__canvas-wrapper')
  const translatedImage = wrapper.locator('img')
  await expect(translatedImage).toBeVisible()
  await expect.poll(() => translatedImage.evaluate(image => (
    image.complete && image.naturalWidth > 0 && image.naturalHeight > 0
  ))).toBe(true)
  const bounds = await translatedImage.boundingBox()
  expect(bounds).not.toBeNull()
  const patchRequest = page.waitForRequest(request => (
    request.method() === 'PATCH'
    && /\/api\/v2\/pages\/demo-page-1\/document$/.test(new URL(request.url()).pathname)
  ))

  await page.mouse.move(bounds!.x + 40.25, bounds!.y + 40.25)
  await page.mouse.down()
  await page.mouse.move(bounds!.x + 160.75, bounds!.y + 180.75)
  await page.mouse.up()

  const payload = (await patchRequest).postDataJSON() as {
    mutations: Array<{ op: string; fields?: { coords?: number[] } }>
  }
  const coords = payload.mutations.find(mutation => mutation.op === 'create')?.fields?.coords
  expect(coords).toHaveLength(4)
  expect(coords?.every(Number.isInteger)).toBe(true)
})

test('translation settings modal keeps its form styling contract', async ({ page }) => {
  await page.goto('/translate')
  await expect(page.locator('.translate-page')).toBeVisible({ timeout: 15_000 })
  const settingsModal = page.locator('.settings-modal-wrapper')
  if (!(await settingsModal.isVisible())) {
    const guideConfigureButton = page.getByRole('button', { name: '立即配置' })
    if (await guideConfigureButton.isVisible()) {
      await guideConfigureButton.click()
    } else {
      await page.getByRole('button', { name: '设置', exact: true }).click()
    }
  }
  await expect(settingsModal).toBeVisible()
  await page.getByRole('tab', { name: '翻译服务' }).click()
  const model = settingsModal.locator('#settingsModelProvider')
  await expect(model).toHaveCSS('border-radius', '8px')
  await model.click()
  const picker = page.getByRole('dialog', { name: '选择模型', exact: true })
  await expect(picker.getByRole('button', { name: /gpt-4o-mini/ })).toBeVisible()
  await expect(picker.getByRole('button', { name: '添加在线模型' })).toBeVisible()
  await expect(picker.getByRole('searchbox')).toBeInViewport({ ratio: 1 })
  await expect(page).toHaveScreenshot('translation-settings-modal.png', {
    animations: 'disabled',
  })

  await page.keyboard.press('Escape')
  await page.setViewportSize({ width: 390, height: 700 })
  await model.click()
  await expect(picker).toBeVisible()
  await expect(picker.getByRole('searchbox')).toBeInViewport({ ratio: 1 })
  await expect(picker.getByRole('button', { name: '添加在线模型' })).toBeInViewport({ ratio: 1 })
  await settingsModal.locator('.settings-modal__tab-content').evaluate(content => {
    content.scrollTop = content.scrollHeight
  })
  await expect(picker).toBeHidden()
})

test('translation settings modal keeps every tab layout contract', async ({ page }) => {
  await page.goto('/translate')
  await page.getByRole('button', { name: '设置', exact: true }).click()
  const settingsModal = page.locator('.settings-modal-wrapper')
  await expect(settingsModal).toBeVisible()

  const settingsTabs = [
    { label: 'OCR识别', snapshot: 'settings-tab-ocr.png' },
    { label: '翻译服务', mode: '普通翻译', snapshot: 'settings-tab-translation.png' },
    { label: '翻译服务', mode: '高质量翻译', snapshot: 'settings-tab-hq.png' },
    { label: '翻译服务', mode: '生图翻译', snapshot: 'settings-tab-image-translation.png' },
    { label: '翻译服务', mode: 'AI 校对', snapshot: 'settings-tab-proofreading.png' },
    { label: '检测设置', snapshot: 'settings-tab-detection.png' },
    { label: '提示词管理', snapshot: 'settings-tab-prompt-library.png' },
    { label: '插件管理', snapshot: 'settings-tab-plugins.png' },
    { label: '文本默认值', snapshot: 'settings-tab-text-defaults.png' },
    { label: '字体匹配', snapshot: 'settings-tab-font-matching.png' },
    { label: '在线模型', snapshot: 'settings-tab-online-models.png' },
    { label: '更多', snapshot: 'settings-tab-more.png' },
  ]

  const categories = settingsModal.getByRole('tablist', { name: '设置分类' })
  const translationModes = settingsModal.getByRole('tablist', { name: '翻译方式' })
  for (const tab of settingsTabs) {
    await categories.getByRole('tab', { name: tab.label, exact: true }).click()
    await expect(categories.getByRole('tab', { selected: true })).toHaveText(tab.label)
    if (tab.mode) {
      await translationModes.getByRole('tab', { name: tab.mode, exact: true }).click()
      await expect(translationModes.getByRole('tab', { selected: true })).toHaveText(tab.mode)
    }
    if (tab.label === '在线模型') {
      await expect(settingsModal.locator('.online-models__card')).toHaveCount(4)
    }
    if (tab.label === '字体匹配') {
      await expect(settingsModal.getByText('请先选择本地 Valen 或在线决策模型')).toBeVisible()
    }
    if (tab.label === '更多') {
      const lineBreaks = settingsModal.getByRole('checkbox', { name: 'AI 自动断句' })
      await expect(lineBreaks).toBeVisible()
      await expect(lineBreaks).not.toBeChecked()
    }
    await settingsModal.evaluate(element => {
      element.querySelector<HTMLElement>('[data-testid="base-dialog-body"]')?.scrollTo(0, 0)
    })
    await expect(settingsModal).toHaveScreenshot(tab.snapshot, {
      animations: 'disabled',
      maxDiffPixelRatio: 0.021,
    })
  }
})

test('web import expanded settings keep modal layout contract', async ({ page }) => {
  await page.goto('/translate')
  await page.getByRole('button', { name: '从网页导入漫画图片' }).click()
  const webImportModal = page.locator('.web-import-modal')
  await expect(webImportModal).toBeVisible()
  await webImportModal.getByRole('button', { name: '网页导入设置' }).click()
  await webImportModal.getByRole('tab', { name: /高级设置/ }).click()
  await expect(webImportModal.locator('.product-collapsible-section__body')).toBeVisible()
  await expect(webImportModal.locator('[role="tab"][aria-selected="true"]')).toHaveText('高级设置')
  await webImportModal.evaluate(element => {
    element.scrollTop = 0
    element.querySelector<HTMLElement>('[data-testid="base-dialog-body"]')?.scrollTo(0, 0)
  })
  await expect(webImportModal).toHaveScreenshot('web-import-expanded-settings.png', {
    animations: 'disabled',
  })
})

test('web import result and logs keep modal layout contract', async ({ page }) => {
  await page.goto('/translate')
  await page.getByRole('button', { name: '从网页导入漫画图片' }).click()
  const webImportModal = page.locator('.web-import-modal')
  await expect(webImportModal).toBeVisible()
  await webImportModal.locator('#webImportSourceUrl').fill('https://example.com/chapter-1')
  await webImportModal.getByRole('button', { name: /开始提取/ }).click()

  await expect(webImportModal.locator('.product-log-panel')).toBeVisible()
  await expect(webImportModal.locator('.web-import-results-grid__section')).toBeVisible()
  await expect(webImportModal.locator('.product-selectable-image-grid')).toBeVisible()
  await expect(webImportModal.getByLabel('网页导入结果元信息')).toContainText('共 2 张')
  await expect(webImportModal).toHaveScreenshot('web-import-result-logs.png', {
    animations: 'disabled',
  })
})

test('plugin agent modal keeps three-column settings layout contract', async ({ page }) => {
  await page.goto('/translate')
  await page.getByRole('button', { name: '设置', exact: true }).click()
  const settingsModal = page.locator('.settings-modal-wrapper')
  await expect(settingsModal).toBeVisible()
  await settingsModal.getByRole('tab', { name: '插件管理' }).click()
  await settingsModal.getByRole('button', { name: '自动生成插件' }).click()

  const pluginAgentModal = page.locator('.plugin-agent-modal')
  await expect(pluginAgentModal).toBeVisible()
  await expect(pluginAgentModal.locator('.plugin-agent-column')).toHaveCount(3)
  await expect(pluginAgentModal).toHaveScreenshot('plugin-agent-modal.png', {
    animations: 'disabled',
  })
})

test('insight empty state keeps its layout contract', async ({ page }) => {
  await page.goto('/insight')
  await expect(page.locator('.insight-page')).toBeVisible()
  await expect(page).toHaveScreenshot('insight-empty.png', {
    fullPage: true,
    animations: 'disabled',
  })
})

test('insight selected-book sidebars keep their gutter contract', async ({ page }) => {
  await page.goto('/insight?book=demo-book')
  await expect(page.locator('.analysis-progress-panel')).toBeVisible()
  await expect(page.locator('.page-detail-panel')).toBeVisible()
  await expect(page.locator('.notes-panel')).toBeVisible()
  await expect(page.locator('.analysis-progress-panel')).toHaveCSS('padding-left', '16px')
  await expect(page.locator('.page-detail-panel')).toHaveCSS('padding-left', '18px')
  await expect(page.locator('.notes-panel')).toHaveCSS('padding-left', '18px')
  await expect(page.locator('.product-tabbed-workspace__tab').nth(1)).toHaveCSS(
    'color',
    'rgb(102, 102, 102)'
  )
  await expect(page.locator('.overview-panel__card--stats .overview-panel__card-title')).toHaveCSS(
    'color',
    'rgb(51, 51, 51)'
  )
  await expect(page.locator('.page-detail-panel .product-section-header__title')).toHaveCSS(
    'color',
    'rgb(51, 51, 51)'
  )
  await expect(page.getByText('这是用于视觉回归的无剧透概览。')).toBeVisible()
  await expect(page.locator('.overview-panel__recent-page-card')).toHaveCount(2)
  await expect(page.locator('.overview-panel')).toHaveScreenshot('insight-overview-populated.png', {
    animations: 'disabled',
  })
  await expect(page).toHaveScreenshot('insight-selected-sidebars.png', {
    fullPage: true,
    animations: 'disabled',
    maxDiffPixelRatio: 0.021,
  })
})

test('insight overview action buttons keep their component styling', async ({ page }) => {
  await page.goto('/insight?book=demo-book')
  await expect(page.locator('.overview-panel__card--stats')).toBeVisible()
  const exportActions = page.getByRole('group', { name: '概览导出操作' })
  const currentExportButton = exportActions.getByRole('button', { name: '导出当前' })
  const allExportButton = exportActions.getByRole('button', { name: '导出全部' })
  await expect(exportActions).toBeVisible()
  await expect(currentExportButton).toBeEnabled()
  await expect(currentExportButton).toHaveCSS('border-radius', '8px')
  await expect(currentExportButton).toHaveCSS('padding-left', '12px')
  await expect(currentExportButton).toHaveCSS('border-top-width', '0px')
  await expect(allExportButton).toHaveCSS('border-radius', '8px')
  await expect(allExportButton).toHaveCSS('padding-left', '12px')
  await expect(allExportButton).toHaveCSS('color', 'rgb(255, 255, 255)')
})

test('insight notes add modal keeps form spacing contract', async ({ page }) => {
  await page.goto('/insight?book=demo-book')
  await expect(page.locator('.notes-panel')).toBeVisible()
  await page.getByRole('button', { name: '添加笔记' }).click()

  const noteModal = page.locator('.notes-panel-modal').filter({ hasText: '添加笔记' })
  await expect(noteModal).toBeVisible()
  await expect(noteModal.getByLabel('标题')).toHaveCSS('border-radius', '6px')
  await expect(noteModal).toHaveScreenshot('insight-notes-add-modal.png', {
    animations: 'disabled',
  })
})

test('insight QA save-note modal keeps nested form styling contract', async ({ page }) => {
  await page.goto('/insight?book=demo-book')
  await page.getByRole('tab', { name: /智能问答/ }).click()
  await page.getByLabel('输入你的问题...').fill('这个章节讲了什么？')
  await page.getByRole('button', { name: '发送' }).click()

  await expect(page.getByText('这是一个用于视觉回归的回答')).toBeVisible()
  await page.getByRole('button', { name: '保存为笔记' }).click()
  const qaNoteModal = page.locator('.qa-note-modal')
  await expect(qaNoteModal).toBeVisible()
  await expect(page.locator('#qaNoteTitle')).toHaveCSS('border-radius', '6px')
  await expect(qaNoteModal).toHaveScreenshot('insight-qa-save-note-modal.png', {
    animations: 'disabled',
  })
})

test('insight continuation add-character dialog keeps field layout contract', async ({ page }) => {
  await page.goto('/insight?book=demo-book')
  await page.getByRole('tab', { name: /实验性功能/ }).click()
  await page.getByRole('button', { name: '打开漫画续写' }).click()
  await page.getByRole('button', { name: '角色档案', exact: true }).click()
  await page.getByRole('button', { name: /新增角色/ }).click()

  const addCharacterDialog = page
    .locator('.continuation-dialog-modal')
    .filter({ hasText: '新增角色' })
  await expect(addCharacterDialog).toBeVisible()
  await expect(addCharacterDialog.locator('.continuation-dialog-form')).toHaveCSS('gap', '16px')
  await expect(addCharacterDialog.locator('.continuation-dialog-field').first()).toHaveCSS(
    'margin-bottom',
    '0px'
  )
  await expect(addCharacterDialog).toHaveScreenshot(
    'insight-continuation-add-character-dialog.png',
    {
      animations: 'disabled',
    }
  )
})

test('reader loaded state keeps its layout contract', async ({ page }) => {
  await page.goto('/reader?book=demo-book&chapter=demo-chapter')
  await expect(page.locator('.reader-page')).toBeVisible()
  await expect(page.getByRole('button', { name: /打开任务中心/ })).toHaveCount(0)
  await expect(page.locator('.reader-canvas__stream .virtual-page-stream__image')).toHaveCount(2)
  await expect(page.locator('.reader-header__title strong')).toBeVisible()
  await expect(page.getByRole('button', { name: '译图', exact: true })).toHaveAttribute('aria-pressed', 'true')
  await expect(page).toHaveScreenshot('reader-loaded.png', {
    fullPage: true,
    animations: 'disabled',
  })
})

test('reader settings panel keeps its control layout contract', async ({ page }) => {
  await page.goto('/reader?book=demo-book&chapter=demo-chapter')
  await expect(page.locator('.reader-page')).toBeVisible()
  const settingsPanel = page.getByRole('complementary', { name: '阅读设置' })
  await expect(settingsPanel).toBeVisible()
  await page.getByRole('combobox', { name: '选择章节' }).click()
  await expect(page.getByRole('listbox')).toBeVisible()
  await page.getByRole('combobox', { name: '选择章节' }).press('Escape')
  await expect(settingsPanel.getByRole('button', { name: '循环切换阅读模式' })).toBeVisible()
  await expect(settingsPanel).toHaveScreenshot('reader-settings-panel.png', {
    animations: 'disabled',
  })

  await page.getByText('外观与快捷键', { exact: true }).click()
  const image = page.locator('.virtual-page-stream__page').first()
  const initialWidth = (await image.boundingBox())?.width ?? 0
  await page.getByRole('slider', { name: '图片宽度上限' }).fill('50')
  await page.getByRole('slider', { name: '图片间距' }).fill('24')
  await page.getByRole('button', { name: '白色' }).click()

  await expect
    .poll(async () => (await image.boundingBox())?.width ?? 0)
    .toBeLessThan(initialWidth - 100)
  const gap = await page.locator('.virtual-page-stream__page').evaluateAll(elements => {
    const first = elements[0]!.getBoundingClientRect()
    return elements[1]!.getBoundingClientRect().top - first.bottom
  })
  expect(gap).toBeCloseTo(24, 0)
  await expect(page.locator('.reader-canvas')).toHaveCSS('background-color', 'rgb(255, 255, 255)')
})

test('reader chapter menu opens after a narrow-screen refresh and in fullscreen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/reader?book=demo-book&chapter=demo-chapter')
  await expect(page.getByRole('dialog', { name: '阅读菜单' })).toBeVisible()
  await page.reload()
  const chapters = page.getByRole('combobox', { name: '选择章节' })
  await chapters.click()
  await expect(page.getByRole('listbox')).toBeVisible()
  await chapters.press('Escape')
  await page.getByRole('button', { name: '收起阅读设置' }).click()
  await expect(page.getByRole('button', { name: '打开阅读菜单' })).toBeVisible()
  await page.getByRole('button', { name: '打开阅读菜单' }).click()
  await page.getByRole('button', { name: '全屏', exact: true }).click()
  await expect.poll(() => page.evaluate(() => Boolean(document.fullscreenElement))).toBe(true)
  await page.getByRole('button', { name: '打开阅读菜单' }).click()
  await chapters.click()
  await expect(page.getByRole('listbox')).toBeVisible()
})

test('reader interaction audit: clicks, dragging, keyboard and progress', async ({ page }) => {
  await prepareVisualPage(page, { pages: createDemoV2Pages(9) })
  await page.goto('/reader?book=demo-book&chapter=demo-chapter')
  await page.getByText('选择模式', { exact: true }).click()
  await page.getByRole('button', { name: '单页', exact: true }).click()
  await page.getByText('选择适配方式', { exact: true }).click()
  await page.getByRole('button', { name: '适应屏幕', exact: true }).click()
  await page.getByRole('button', { name: '收起菜单', exact: true }).click()
  const canvas = page.locator('.reader-canvas__surface')
  const box = (await canvas.boundingBox())!
  await page.getByRole('button', { name: '下一页', exact: true }).click()
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('2')
  await page.getByRole('button', { name: '上一页', exact: true }).click()
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('1')
  await page.keyboard.press('End')
  await page.keyboard.press('ArrowRight')
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('9')
  await page.keyboard.press('Home')
  await page.mouse.move(box.x + box.width * .7, box.y + box.height * .5)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * .3, box.y + box.height * .4, { steps: 10 })
  await page.mouse.up()
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('1')
  await page.keyboard.press('m')
  const jump = page.getByRole('spinbutton', { name: '跳转页码' })
  await jump.fill('5')
  await jump.press('End')
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('1')
  await page.getByRole('button', { name: '跳转', exact: true }).click()
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('5')
  for (const mode of ['普通', '页码分段', '隐藏']) {
    await page.getByRole('button', { name: mode, exact: true }).click()
    await page.getByRole('slider', { name: '阅读进度' }).fill('3')
    await expect(page.locator('.reader-header__page-info')).toHaveText('3 / 9')
    await page.getByRole('slider', { name: '阅读进度' }).fill('5')
  }
})

test('reader interaction audit: double spread offset and standalone landscape', async ({ page }) => {
  const pages = createDemoV2Pages(9)
  pages[3]!.width = 1600
  pages[3]!.height = 900
  await prepareVisualPage(page, { pages })
  await page.goto('/reader?book=demo-book&chapter=demo-chapter')
  await page.getByText('选择模式', { exact: true }).click()
  await page.getByRole('button', { name: '双页', exact: true }).click()
  await expect(page.locator('.reader-header__page-info')).toHaveText('1–2 / 9')
  await page.getByRole('button', { name: '双页错开一页' }).click()
  const navigation = page.getByRole('complementary', { name: '阅读设置' })
  for (const label of ['1 / 9', '2–3 / 9', '4 / 9', '5–6 / 9', '7–8 / 9', '9 / 9']) {
    await expect(page.locator('.reader-header__page-info')).toHaveText(label)
    if (label !== '9 / 9') await navigation.getByRole('button', { name: '下一页', exact: true }).click()
  }
  await expect(navigation.getByRole('button', { name: '下一页', exact: true })).toBeDisabled()
})

test('reader page arrows stay visible, follow direction and turn exactly one spread', async ({ page }) => {
  await prepareVisualPage(page, { pages: createDemoV2Pages(5) })
  await page.goto('/reader?book=demo-book&chapter=demo-chapter')
  const arrows = page.locator('.reader-canvas__page-button')
  await expect(arrows).toHaveCount(0)
  await page.getByText('选择模式', { exact: true }).click()
  await page.getByRole('button', { name: '单页', exact: true }).click()
  const left = page.locator('.reader-canvas__page-button--left')
  const right = page.locator('.reader-canvas__page-button--right')
  await expect(left).toBeDisabled()
  await expect(right).toHaveAttribute('aria-label', '下一页')
  await right.click()
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('2')
  await expect(page.getByRole('complementary', { name: '阅读设置' })).toBeVisible()
  await page.getByRole('button', { name: '双页', exact: true }).click()
  await page.getByRole('button', { name: '从右向左', exact: true }).click()
  await expect(left).toHaveAttribute('aria-label', '下一页')
  await expect(right).toBeDisabled()
  await left.click()
  await expect(page.locator('.reader-header__page-info')).toHaveText('3–4 / 5')
  await page.getByRole('button', { name: '收起菜单', exact: true }).click()
  await expect(left).toBeVisible()
  await expect(right).toBeVisible()
  await left.click()
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('5')
  await expect(left).toBeDisabled()
  await right.click()
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('3')
  await page.getByRole('button', { name: '打开阅读菜单' }).click()
  await page.getByRole('button', { name: '全屏', exact: true }).click()
  await expect(left).toBeVisible()
  await expect(right).toBeVisible()
  await page.getByRole('button', { name: '打开阅读菜单' }).click()
  await page.getByRole('button', { name: '退出全屏', exact: true }).click()
  await page.getByText('选择模式', { exact: true }).click()
  await page.getByRole('button', { name: '横向连续', exact: true }).click()
  await expect(arrows).toHaveCount(0)
})

test('reader interaction audit: image failure retries without changing page', async ({ page }) => {
  let broken = true
  await page.route('**/api/v2/assets/demo-rendered-1', route => broken ? route.abort() : route.fallback())
  await page.goto('/reader?book=demo-book&chapter=demo-chapter')
  await expect(page.getByText('第 1 页加载失败')).toBeVisible()
  broken = false
  await page.getByRole('button', { name: '重试', exact: true }).click()
  await expect(page.getByRole('img', { name: '第 1 页', exact: true })).toBeVisible()
  await expect.poll(() => page.getByRole('img', { name: '第 1 页', exact: true }).evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0)
  await expect(page.locator('.reader-header__page-info')).toHaveText('1 / 2')
})

test('reader interaction audit: failed chapter load can retry', async ({ page }) => {
  let broken = true
  await page.route('**/api/v2/chapters/demo-chapter/pages?*', route => broken
    ? route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ error: { code: 'UNAVAILABLE', message: '测试加载失败' } }) })
    : route.fallback())
  await page.goto('/reader?book=demo-book&chapter=demo-chapter')
  await expect(page.getByRole('button', { name: '重新加载' })).toBeVisible()
  broken = false
  await page.getByRole('button', { name: '重新加载' }).click()
  await expect(page.getByRole('img', { name: '第 1 页', exact: true })).toBeVisible()
})

test('reader interaction audit: empty chapter has no active page navigation', async ({ page }) => {
  await prepareVisualPage(page, { pages: [] })
  await page.goto('/reader?book=demo-book&chapter=demo-chapter')
  await expect(page.getByText('暂无图片', { exact: true })).toBeVisible()
  await expect(page.locator('.reader-header__page-info')).toHaveText('0 / 0')
  await expect(page.getByRole('button', { name: '上一页', exact: true })).toBeDisabled()
  await expect(page.getByRole('button', { name: '下一页', exact: true })).toBeDisabled()
  await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveCount(0)
})

test('reader interaction audit: touch swipe respects direction and vertical pan does not turn pages', async ({ browser, baseURL }) => {
  const context = await browser.newContext({ baseURL, viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true })
  try {
    const page = await context.newPage()
    await prepareVisualPage(page, { pages: createDemoV2Pages(9) })
    await page.goto('/reader?book=demo-book&chapter=demo-chapter')
    await page.getByText('选择模式', { exact: true }).click()
    await page.getByRole('button', { name: '单页', exact: true }).click()
    await page.getByRole('button', { name: '收起阅读设置' }).click()
    const session = await context.newCDPSession(page)
    async function swipe(from: [number, number], to: [number, number]) {
      await session.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x: from[0], y: from[1] }] })
      for (let step = 1; step <= 6; step++) {
        await session.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: [{ x: from[0] + (to[0] - from[0]) * step / 6, y: from[1] + (to[1] - from[1]) * step / 6 }] })
      }
      await session.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
    }
    await swipe([300, 400], [90, 400])
    await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('2')
    await swipe([190, 550], [190, 250])
    await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('2')
    await page.getByRole('button', { name: '打开阅读菜单' }).click()
    await page.getByRole('button', { name: '从右向左', exact: true }).click()
    await page.getByRole('button', { name: '收起阅读设置' }).click()
    await swipe([90, 400], [300, 400])
    await expect(page.getByRole('slider', { name: '阅读进度' })).toHaveValue('3')
  } finally {
    await context.close()
  }
})

test('mobile translate loaded workspace keeps responsive layout contract', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/translate?book=demo-book&chapter=demo-chapter')
  await expect(page.locator('.translate-page')).toBeVisible()
  await expect(page.getByTestId('translation-result-display')).toBeVisible()
  const thumbnails = page.locator('.thumbnail-sidebar img')
  await expect(thumbnails).toHaveCount(2)
  await thumbnails.last().scrollIntoViewIfNeeded()
  await expect.poll(() => thumbnails.evaluateAll(images => images.every(image => (
    image instanceof HTMLImageElement && image.complete && image.naturalWidth > 0
  )))).toBe(true)
  await page.evaluate(() => window.scrollTo(0, 0))
  await expect(page).toHaveScreenshot('mobile-translate-loaded.png', {
    fullPage: true,
    animations: 'disabled',
    maxDiffPixelRatio: 0.05,
  })
})

test('mobile insight selected book keeps responsive layout contract', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/insight?book=demo-book')
  await expect(page.locator('.insight-page')).toBeVisible()
  await expect(page.getByLabel('打开导航')).toBeVisible()
  await page.getByLabel('打开导航').click()
  await expect(page.locator('.analysis-progress-panel')).toBeVisible()
  await expect(page).toHaveScreenshot('mobile-insight-selected.png', {
    fullPage: true,
    animations: 'disabled',
  })
})

test('narrow continuation workspace fits the viewport and opens each side pane on demand', async ({
  page,
}) => {
  await page.setViewportSize({ width: 820, height: 844 })
  await page.goto('/insight/continuation?book=demo-book')
  await expect(page.getByRole('region', { name: '章节脚本' })).toBeVisible()
  await expect(page.locator('.continuation-workbench__save-state')).toHaveText('已保存')
  const workspace = page.getByRole('main', { name: '漫画续写工作台' })
  const rail = page.getByRole('navigation', { name: '续写页面' })
  await expect(rail).toBeHidden()
  await page.getByRole('button', { name: '页面', exact: true }).click()
  await expect(rail).toBeVisible()
  await page.getByRole('button', { name: '关闭页面列表' }).click()
  await expect(rail).toBeHidden()

  await page.getByRole('button', { name: '详情', exact: true }).click()
  await expect(page.getByRole('heading', { name: '章节设置' })).toBeVisible()
  await page.getByRole('button', { name: '关闭详情' }).click()
  await expect(page.getByRole('heading', { name: '章节设置' })).toBeHidden()

  const layout = await workspace.evaluate(element => ({
    left: element.getBoundingClientRect().left,
    bottom: element.getBoundingClientRect().bottom,
    width: element.clientWidth,
    viewportWidth: window.innerWidth,
    viewportHeight: window.innerHeight,
    documentWidth: document.documentElement.scrollWidth,
  }))
  expect(layout.left).toBe(0)
  expect(layout.width).toBe(layout.viewportWidth)
  expect(Math.abs(layout.bottom - layout.viewportHeight)).toBeLessThanOrEqual(1)
  expect(layout.documentWidth).toBeLessThanOrEqual(layout.viewportWidth + 1)
})

test('character studio empty workspace keeps its layout contract', async ({ page }) => {
  await page.goto('/insight/character-studio?book=demo-book')
  await expect(page.locator('.studio-page')).toBeVisible()
  await expect(page.getByRole('button', { name: '选择角色', exact: true })).toBeVisible()
  await expect(page).toHaveScreenshot('character-studio-empty.png', {
    fullPage: true,
    animations: 'disabled',
  })
})

test('character studio editor and preview keep split workspace contract', async ({ page }) => {
  await page.unroute('**/*')
  await prepareVisualPage(page, { bookshelfHasBook: true, studioDocuments: true })
  await page.goto('/insight/character-studio?book=demo-book')

  await expect(page.locator('.studio-page__workspace-shell')).toBeVisible()
  await expect(page.locator('.studio-editor')).toBeVisible()
  await expect(page.locator('.character-studio-preview')).toBeVisible()
  await expect(page.locator('.studio-hero-section__title')).toContainText('绫濑澪')
  const preview = page.locator('.character-studio-preview')
  await expect(preview.getByRole('button', { name: '新对话' })).toBeVisible()
  const more = preview.getByRole('button', { name: '更多操作' })
  const exportChat = preview.getByRole('button', { name: '导出聊天' })
  await expect(exportChat).toBeHidden()
  await more.click()
  await expect(exportChat).toBeVisible()
  await more.click()
  await expect(exportChat).toBeHidden()
  await expect(page).toHaveScreenshot('character-studio-editor-preview.png', {
    fullPage: true,
    animations: 'disabled',
  })
})

test('character studio keeps the profile and submit action usable when expanding creation options', async ({ page }) => {
  await page.route('**/studio/books/demo-book/candidates', route => route.fulfill({
    json: {
      available: true, reason: null,
      items: [{
        characterId: 'demo-character', name: '绫濑澪', aliases: [], description: '',
        personality: '怕打雷，关心同伴。', arc: '', firstAppearancePage: 1,
        keyMomentCount: 3, relatedPageCount: 2, relatedPageNumbers: [1, 2],
      }],
    },
  }))
  for (const [width, height] of [[1280, 720], [390, 750]] as const) {
    await page.setViewportSize({ width, height })
    await page.goto('/insight/character-studio?book=demo-book')
    await page.getByRole('button', { name: '选择角色', exact: true }).click()
    await page.getByRole('button', { name: '选择绫濑澪' }).click()
    const action = page.getByRole('button', { name: '生成剧情卡' })
    await page.getByText('自定义设定').click()
    await expect(action).toBeInViewport({ ratio: 1 })
    await expect(page.getByText('怕打雷，关心同伴。')).toBeVisible()
    await page.getByLabel('剧情方向').fill('只去图书馆找线索')
    await expect(action).toBeInViewport({ ratio: 1 })
    await page.getByRole('button', { name: '人格角色卡' }).click()
    const scope = page.getByRole('region', { name: '人格提取范围' })
    await expect(scope.getByRole('tab', { name: '纯粹人格' })).toHaveAttribute('aria-selected', 'true')
    await scope.getByRole('button', { name: /自选内容/ }).click()
    await scope.getByRole('checkbox', { name: '知识与特长' }).check()
    await expect(scope.locator('input:checked')).toHaveCount(8)
    await expect(page.getByRole('button', { name: '生成人格卡' })).toBeInViewport({ ratio: 1 })
    expect(await scope.evaluate(el => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1)
    await scope.getByRole('button', { name: /收起选项/ }).click()
    await expect(scope).toContainText('纯粹人格 + 知识与特长')
    await page.getByRole('tab', { name: '自定义名字' }).click()
    await page.getByLabel('角色名字').fill('林澄')
    await expect(page.getByRole('button', { name: '生成人格卡' })).toBeInViewport({ ratio: 1 })
  }
})

test('character studio opens chat on phones and exposes the editor and export without scrolling', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.unroute('**/*')
  await prepareVisualPage(page, { bookshelfHasBook: true, studioDocuments: true })
  await page.goto('/insight/character-studio?book=demo-book')
  await expect(page.getByRole('button', { name: '发送消息' })).toBeInViewport()
  await expect(page.getByTestId('editor-scroll')).toBeHidden()
  await page.getByRole('button', { name: '角色资源' }).click()
  await page.getByRole('tab', { name: '我的角色卡' }).click()
  await expect(page.locator('.document-list-pane__item').first()).toBeInViewport()
  await expect(page.locator('.candidate-list-pane')).toBeHidden()
  await page.keyboard.press('Escape')
  await page.getByRole('tab', { name: '编辑角色卡' }).click()
  await expect(page.getByTestId('editor-scroll')).toBeVisible()
  await expect(page.getByTestId('chat-scroll')).toBeHidden()
  await page.getByRole('tab', { name: '对话', exact: true }).click()
  await page.getByRole('button', { name: '导出区' }).click()
  await expect(page.getByText('导出 V3 JSON', { exact: true })).toBeVisible()
})

test('character studio panes keep independent scroll containers', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 620 })
  await page.unroute('**/*')
  await prepareVisualPage(page, { bookshelfHasBook: true, studioDocuments: true })
  await page.goto('/insight/character-studio?book=demo-book')

  const editorScroll = page.getByTestId('editor-scroll')
  const chatScroll = page.getByTestId('chat-scroll')
  await expect(editorScroll).toBeVisible()
  await expect(chatScroll).toBeVisible()
  await expect(editorScroll).toHaveCSS('overflow-y', 'auto')
  await expect(chatScroll).toHaveCSS('overflow-y', 'auto')

  await page
    .locator('.studio-editor__shell')
    .getByRole('tab', { name: '角色设定', exact: true })
    .click()
  const editorCanScroll = await editorScroll.evaluate(
    element => element.scrollHeight > element.clientHeight
  )
  expect(editorCanScroll).toBe(true)
  await editorScroll.evaluate(element => {
    element.scrollTop = 160
  })
  await expect.poll(() => editorScroll.evaluate(element => element.scrollTop)).toBeGreaterThan(0)
})
