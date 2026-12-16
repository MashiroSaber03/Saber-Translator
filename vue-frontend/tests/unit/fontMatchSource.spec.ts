import { createPinia, setActivePinia } from 'pinia'
import { describe, expect, it } from 'vitest'
import { useImageStore } from '@/stores/imageStore'
import { useBubbleStore } from '@/stores/bubbleStore'
import { createBubbleState, originalRegion } from '@/utils/bubbleFactory'
import { automaticReference, edgeQuality, sourceCandidates } from '@/components/font-matching/sourceRegion'

const url = '/api/v2/assets/page-source?revision=3'
const polygon = [[30, 100], [110, 100], [110, 370], [30, 370]]
const line = [[44, 120], [70, 120], [70, 352], [44, 352]]

describe('original comic reference geometry', () => {
  it('uses absolute text lines before detector hull, ignoring translated layout and offsets', () => {
    const moved = createBubbleState({
      coords: [230, 300, 290, 640], rotationAngle: 51, position: { x: -50, y: 27 }, polygon,
      sourceRegion: originalRegion(url, [30, 100, 110, 370], 0),
      textlines: [{ polygon: line, confidence: 0.98, direction: 'v' }],
    })
    const [found] = sourceCandidates([moved], url, 500, 800, 0)
    expect(found?.region).toEqual({ x: 42 / 500, y: 118 / 800, w: 30 / 500, h: 236 / 800 })
    expect(sourceCandidates([moved], '/assets/another-source', 500, 800, 0)).toEqual([])
    const legacy = createBubbleState({ coords: moved.coords, polygon })
    expect(sourceCandidates([legacy], url, 500, 800, 0)[0]?.region.x).toBe(23 / 500)
  })

  it('keeps the original orientation, ignores large effects and tiny annotations for the page default', () => {
    const small = createBubbleState({ coords: [10, 30, 55, 40] })
    const rotated = createBubbleState({ coords: [110, 130, 210, 150], rotationAngle: 90 })
    const body = createBubbleState({ coords: [210, 400, 460, 450] })
    expect(sourceCandidates([small, rotated, body], url, 500, 800).map(c => c.index)).toEqual([2])
    const [vertical] = sourceCandidates([small, rotated, body], url, 500, 800, 1)
    expect(vertical?.region.h).toBeCloseTo(104 / 800)
    expect(vertical?.region.w).toBeCloseTo(24 / 500)
    expect(sourceCandidates([small, rotated, body], url, 500, 800, 0)).toHaveLength(1)
  })

  it('does not quietly send the page, a clipped box, a neighbour or a mismatched detection', async () => {
    const first = createBubbleState({ coords: [32, 100, 85, 400] })
    const overlap = createBubbleState({ coords: [55, 100, 110, 400] })
    expect(sourceCandidates([first, overlap], url, 500, 800, 0)).toEqual([])
    expect(sourceCandidates([createBubbleState({ coords: [-20, 100, 75, 400] })], url, 500, 800)).toEqual([])
    expect(sourceCandidates([createBubbleState({ coords: [0, 0, 500, 800] })], url, 500, 800)).toEqual([])
    const wrong = createBubbleState({ polygon, textlines: [{
      polygon: line.map(([x, y]) => [x! + 200, y!]), confidence: 1, direction: 'v',
    }] })
    expect(sourceCandidates([wrong], url, 500, 800, 0)).toEqual([])
    expect(await automaticReference('', [first])).toBeUndefined()
    expect(await automaticReference(url, [])).toBeUndefined()
  })

  it('rejects an empty or clipped reference and accepts either polarity at low resolution', () => {
    const data = new Uint8ClampedArray(20 * 38 * 4)
    expect(edgeQuality(data, 20, 38)).toBe(0)
    for (let y = 0; y < 38; y++) data.fill(255, y * 80, y * 80 + 4)
    expect(edgeQuality(data, 20, 38)).toBe(0)
    data.fill(0)
    for (let y = 4; y < 34; y += 6) data.fill(120, y * 80 + 12, y * 80 + 60)
    const score = edgeQuality(data, 20, 38)
    expect(score).toBeGreaterThan(0)
    expect(edgeQuality(data.map(c => 255 - c), 20, 38)).toBeCloseTo(score)
  })

  it('anchors legacy boxes before the first drag and gives a copy its own position', () => {
    setActivePinia(createPinia())
    const legacy = createBubbleState({ backendBubbleId: 'legacy', coords: [30, 110, 100, 210] })
    useImageStore().setImages([{ id: 'page', sourceAssetUrl: url, bubbleStates: [legacy] }])
    const store = useBubbleStore()
    store.updateBubble(0, { coords: [228, 304, 298, 404], rotationAngle: 15 })
    store.updateBubble(0, { rotationAngle: 75 })
    const anchor = store.bubbles[0]!.sourceRegion!
    expect(anchor).toEqual({ assetId: 'page-source', coords: [30, 110, 100, 210], rotationAngle: 0 })
    const other = store.addBubble([344, 390, 414, 540], { sourceRegion: anchor, rotationAngle: 9 })
    expect(other.sourceRegion).toEqual({ assetId: 'page-source', coords: [344, 390, 414, 540], rotationAngle: 9 })
    store.setBubbles(store.bubbles, true)
    expect(store.bubbles[0]!.sourceRegion).toEqual(anchor)
    expect(store.bubbles[0]!.sourceRegion!.coords).not.toBe(anchor.coords)
  })
})
