import type {
  BubbleState,
  BubbleCoords,
  BubbleTextline,
  BubbleStateOverrides,
  ResolvedTextDirection,
} from '@/types/bubble'
import { TEXT_STYLE_DEFAULTS } from '@/defaults/textStyleDefaults'

export const DEFAULT_BUBBLE_STATE: BubbleState = {
  originalText: '',
  translatedText: '',
  textboxText: '',

  coords: [0, 0, 100, 100],
  polygon: [],

  fontSize: TEXT_STYLE_DEFAULTS.fontSize,
  fontFamily: TEXT_STYLE_DEFAULTS.fontFamily,
  textDirection: 'vertical',
  autoTextDirection: 'vertical',
  textColor: TEXT_STYLE_DEFAULTS.textColor,
  fillColor: TEXT_STYLE_DEFAULTS.fillColor,
  rotationAngle: 0,
  position: { x: 0, y: 0 },

  strokeEnabled: TEXT_STYLE_DEFAULTS.strokeEnabled,
  strokeColor: TEXT_STYLE_DEFAULTS.strokeColor,
  strokeWidth: TEXT_STYLE_DEFAULTS.strokeWidth,

  lineSpacing: TEXT_STYLE_DEFAULTS.lineSpacing,
  inlineAlign: TEXT_STYLE_DEFAULTS.inlineAlign,
  blockAlign: TEXT_STYLE_DEFAULTS.blockAlign,

  inpaintMethod: TEXT_STYLE_DEFAULTS.inpaintMethod,

  autoFgColor: null,
  autoBgColor: null,
  colorConfidence: 0,
  textlines: [],
  ocrResult: null,
}

type BubbleColorTuple = [number, number, number]

function clonePolygon(polygon: number[][]): number[][] {
  return polygon.map(point => [...point])
}

function cloneColorTuple(color: BubbleColorTuple | null): BubbleColorTuple | null {
  return color ? ([...color] as BubbleColorTuple) : null
}

export function cloneBubbleTextlines(textlines: BubbleTextline[]): BubbleTextline[] {
  return textlines.map(line => ({
    polygon: clonePolygon(line.polygon),
    direction: line.direction,
    confidence: line.confidence,
  }))
}

export function sourceAssetId(sourceUrl: string) {
  return sourceUrl.split(/[?#]/)[0]?.split('/').pop()
}

export function originalRegion(sourceUrl: string, coords: BubbleCoords, rotationAngle: number) {
  const assetId = sourceAssetId(sourceUrl)
  return assetId ? { assetId, coords: [...coords] as BubbleCoords, rotationAngle } : undefined
}

export function createBubbleState(overrides?: BubbleStateOverrides): BubbleState {
  return cloneBubbleStateFields({ ...DEFAULT_BUBBLE_STATE, ...overrides })
}

// Keep layer indices stable, including new boxes not yet in the saved order.
export function readingOrderIndices(bubbles: readonly BubbleState[], order?: readonly string[] | null): number[] {
  const indices = bubbles.map((_, index) => index)
  if (!order) return indices
  const indexById = new Map(bubbles.map((bubble, index) => [bubble.backendBubbleId, index]))
  const ordered = new Set<number>()
  for (const id of order) {
    const index = indexById.get(id)
    if (index !== undefined) ordered.add(index)
  }
  indices.forEach(index => ordered.add(index))
  return [...ordered]
}

export function detectTextDirection(coords: BubbleCoords): ResolvedTextDirection {
  const [x1, y1, x2, y2] = coords
  const width = Math.abs(x2 - x1)
  const height = Math.abs(y2 - y1)
  return height > width ? 'vertical' : 'horizontal'
}

function cloneBubbleStateFields(state: BubbleState): BubbleState {
  return {
    ...state,
    coords: [...state.coords] as BubbleCoords,
    ...(state.sourceRegion && { sourceRegion: { ...state.sourceRegion, coords: [...state.sourceRegion.coords] as BubbleCoords } }),
    polygon: clonePolygon(state.polygon),
    position: { ...state.position },
    textlines: cloneBubbleTextlines(state.textlines),
    autoFgColor: cloneColorTuple(state.autoFgColor),
    autoBgColor: cloneColorTuple(state.autoBgColor),
    ocrResult: state.ocrResult ? { ...state.ocrResult } : null,
  }
}

export function cloneBubbleStates(states: BubbleState[]): BubbleState[] {
  return states.map(state => cloneBubbleStateFields(state))
}
