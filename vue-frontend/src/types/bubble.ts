import type { OcrResult } from './ocr'

export type BubbleCoords = [number, number, number, number]

export type PolygonCoords = number[][]

export interface BubbleTextline {
  polygon: PolygonCoords
  direction: 'h' | 'v'
  confidence: number
}

export type TextDirection = 'vertical' | 'horizontal' | 'auto'

export type ResolvedTextDirection = Exclude<TextDirection, 'auto'>

export type LogicalAlign = 'start' | 'center' | 'end'

export const BLOCK_POSITIONS = [
  'top-left', 'top-center', 'top-right',
  'center-left', 'center-center', 'center-right',
  'bottom-left', 'bottom-center', 'bottom-right',
] as const
export type BlockPosition = typeof BLOCK_POSITIONS[number]
export const BLOCK_ALIGNS = [...BLOCK_POSITIONS, 'start', 'center', 'end'] as const
export type BlockAlign = typeof BLOCK_ALIGNS[number]

export const INPAINT_METHODS = ['solid', 'lama_mpe', 'litelama', 'lama_manga', 'flux3'] as const
export type InpaintMethod = typeof INPAINT_METHODS[number]

export function isInpaintMethod(value: unknown): value is InpaintMethod {
  return INPAINT_METHODS.some(method => method === value)
}

export interface BubblePosition {
  x: number
  y: number
}

export interface BubbleState {
  /** Native character/paragraph runs; UTF-8 byte lengths, shared by both editors. */
  richText?: { runs: { len: number; style: Record<string, unknown> }[]; paragraphs: { len: number; style: Record<string, unknown> }[] } | null
  /** Stable backend identity. UI-only bubbles do not have one until persisted. */
  backendBubbleId?: string
  /** Correlates an unsaved UI bubble with the backend-created identity. */
  clientMutationId?: string
  /** Pending create command only; canonical saves replace this with a new identity. */
  duplicateSourceId?: string
  originalText: string
  translatedText: string
  textboxText: string

  coords: BubbleCoords
  /** Original source pixels, independent of translated typesetting and offsets. */
  sourceRegion?: { assetId: string; coords: BubbleCoords; rotationAngle: number }
  polygon: PolygonCoords

  fontSize: number
  fontFamily: string
  textDirection: ResolvedTextDirection
  autoTextDirection: ResolvedTextDirection
  textColor: string
  fillColor: string
  rotationAngle: number
  position: BubblePosition

  strokeEnabled: boolean
  strokeColor: string
  strokeWidth: number

  lineSpacing: number
  inlineAlign: LogicalAlign
  blockAlign: BlockAlign

  inpaintMethod: InpaintMethod

  autoFgColor: [number, number, number] | null
  autoBgColor: [number, number, number] | null
  colorConfidence: number
  textlines: BubbleTextline[]
  ocrResult: OcrResult | null
}

export type BubbleStateOverrides = Partial<BubbleState>

export type BubbleStateUpdates = Partial<BubbleState>

export type BubbleColorField = 'textColor' | 'fillColor' | 'strokeColor'
