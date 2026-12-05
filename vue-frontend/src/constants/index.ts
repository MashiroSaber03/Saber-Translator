export const MAX_DEEP_LEARNING_CONCURRENCY = 4
export const MAX_STAGE_CONCURRENCY = 8
export const PARALLEL_STAGE_KINDS = [
  'detect', 'ocr', 'color', 'auto_terms', 'translate', 'hq_translate', 'image_translate',
  'proofread', 'repair', 'upscale', 'render', 'save', 'publish_clean',
] as const
export type ParallelStageKind = typeof PARALLEL_STAGE_KINDS[number]

export const IMAGE_EXPORT_FORMAT_OPTIONS = [
  { label: 'JPG（体积小）', value: 'jpeg' },
  { label: 'PNG（无损）', value: 'png' },
]

export * from './prompts'

export * from './rateLimits'

export * from './edit'

export * from './storage'

export * from './ocr'

export * from './webImport'

export * from './routes'

export * from './bookshelf'
