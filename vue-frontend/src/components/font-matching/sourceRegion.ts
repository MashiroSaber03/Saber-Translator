import { cropReference, type Region } from '@/components/common/referenceImage'
import type { BubbleState } from '@/types/bubble'
import { sourceAssetId } from '@/utils/bubbleFactory'

type Box = { x: number; y: number; w: number; h: number }

function intersection(a: Box, b: Box): number {
  return Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x))
    * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y))
}

function bounds(points: number[][]): Box | undefined {
  if (points.length < 4) return
  const xs = points.map(p => p[0]!)
  const ys = points.map(p => p[1]!)
  const x = Math.min(...xs)
  const y = Math.min(...ys)
  const w = Math.max(...xs) - x
  const h = Math.max(...ys) - y
  if (w > 0 && h > 0) return { x, y, w, h }
}

function sourceBox(bubble: BubbleState, assetId?: string): Box | undefined {
  if (bubble.sourceRegion && bubble.sourceRegion.assetId !== assetId) return
  // Text lines and detector polygons are already absolute, rotated source
  // pixels. Only the axis-aligned fallback needs a rotation about its centre.
  const { coords: [x, y, right, bottom], rotationAngle } = bubble.sourceRegion ?? bubble
  const rad = rotationAngle * Math.PI / 180
  const c = Math.abs(Math.cos(rad))
  const s = Math.abs(Math.sin(rad))
  const w = (right - x) * c + (bottom - y) * s
  const h = (right - x) * s + (bottom - y) * c
  const fallback = { x: (x + right - w) / 2, y: (y + bottom - h) / 2, w, h }
  const detected = bounds(bubble.polygon)
  const lines = bounds(bubble.textlines.flatMap(line => line.polygon))
  const original = detected ?? fallback
  if (lines && (detected || bubble.sourceRegion) && intersection(original, lines) < 0.6 * lines.w * lines.h) return
  return lines ?? original
}

/** Pick a crop in source pixels, never in the translated or zoomed canvas. */
export function sourceCandidates(
  bubbles: BubbleState[], url: string, width: number, height: number, selected?: number,
) {
  const id = sourceAssetId(url)
  const boxes = bubbles.map(b => sourceBox(b, id))
  const candidates = []
  for (const [index, box] of boxes.entries()) {
    if (!box || (selected !== undefined && index !== selected)) continue
    const bubble = bubbles[index]!
    const short = Math.min(box.w, box.h)
    const long = Math.max(box.w, box.h)
    if (short < 7 || long < 15 || box.w * box.h > width * height / 2) continue
    if (intersection(box, { x: 0, y: 0, w: width, h: height }) < 0.95 * box.w * box.h) continue
    const tilt = Math.abs((bubble.sourceRegion?.rotationAngle ?? bubble.rotationAngle) % 180)
    if (selected === undefined && (Math.min(tilt, 180 - tilt) > 20 || short < 12 || long < 26)) continue
    const pad = Math.max(2, Math.round(short * 0.09))
    const x = Math.max(0, Math.floor(box.x - pad))
    const y = Math.max(0, Math.floor(box.y - pad))
    const w = Math.min(width, Math.ceil(box.x + box.w + pad)) - x
    const h = Math.min(height, Math.ceil(box.y + box.h + pad)) - y
    if (w * h > width * height * 0.8) continue
    const crowded = boxes.some((near, other) => near && other !== index &&
      intersection({ x, y, w, h }, near) > 0.12 * Math.min(box.w * box.h, near.w * near.h))
    if (crowded) continue
    const region: Region = { x: x / width, y: y / height, w: w / width, h: h / height }
    const lineWidth = short / Math.max(bubble.textlines.length, 1)
    candidates.push({ index, region, lineWidth, detected: !!(bubble.textlines.length || bubble.polygon.length) })
  }
  return candidates
}

// This is a crop quality check only. No reference pixels participate in
// matching against a font or in looking up the text via OCR.
export function edgeQuality(pixels: Uint8ClampedArray, width: number, height: number): number {
  const light = (i: number) => (pixels[i]! + 2 * pixels[i + 1]! + pixels[i + 2]!) / 4
  let edges = 0
  let clipped = 0
  let strength = 0
  for (let y = 1; y < height; y++) {
    for (let x = 1; x < width; x++) {
      const i = (y * width + x) * 4
      const diff = Math.max(Math.abs(light(i) - light(i - 4)), Math.abs(light(i) - light(i - width * 4)))
      if (diff < 22) continue
      if (y === 1 || x === 1 || x === width - 1 || y === height - 1) clipped++
      edges++
      strength += diff
    }
  }
  if (edges < Math.max(12, (width + height) * 0.5) || clipped > edges * 0.18) return 0
  return Math.min(1, strength / edges / 100) * Math.min(1, edges / (3 * (width + height)))
}

export async function automaticReference(
  url: string, bubbles: BubbleState[], selected?: number,
) {
  if (!url || !bubbles.length) return
  const image = new Image()
  image.src = url
  await image.decode()
  const { naturalWidth: width, naturalHeight: height } = image
  const candidates = sourceCandidates(bubbles, url, width, height, selected)
  if (!candidates.length) return
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) return
  const typical = candidates.map(c => c.lineWidth).sort((a, b) => a - b)[Math.floor(candidates.length / 2)]!
  let best
  let highest = 0
  for (const candidate of candidates) {
    const { region, lineWidth, detected } = candidate
    const w = width * region.w
    const h = height * region.h
    const scale = Math.min(1, 200 / Math.max(w, h))
    canvas.width = Math.max(2, Math.round(w * scale))
    canvas.height = Math.max(2, Math.round(h * scale))
    ctx.drawImage(image, region.x * width, region.y * height, w, h, 0, 0, canvas.width, canvas.height)
    const sample = ctx.getImageData(0, 0, canvas.width, canvas.height)
    const quality = edgeQuality(sample.data, sample.width, sample.height)
    const score = quality * (detected ? 1 : 0.75) * Math.min(1, lineWidth / 24, typical / lineWidth)
    if (score > highest) { highest = score; best = candidate }
  }
  if (best) return { ...best, blob: await cropReference(image, best.region) }
}
