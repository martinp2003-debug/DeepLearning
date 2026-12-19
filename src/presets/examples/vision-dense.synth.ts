/**
 * Pictures for the detection and segmentation demos (YOLO, RetinaNet, Mask R-CNN, U-Net).
 * Every state is computed from the previous one with real operations (conv, pool, resize, threshold);
 * only the final scores and boxes are written by hand. Pure and deterministic.
 */
import type { BasicVisual, Box, Grid, Panel, Tone, Visual } from './types'
import { conv, grid, kernels, luminance, maxPool, mix, relu, rng } from './synth'
import { cellImage, confidence, instanceMask, roiCrop, semanticMask, streetImage } from './vision.synth'

type OverlayVisual = Extract<BasicVisual, { kind: 'overlay' }>
type ImageVisual = Extract<BasicVisual, { kind: 'image' }>

// ---------- small grid helpers ----------

function clampAt(g: Grid, x: number, y: number) {
  return g.data[Math.min(g.h - 1, Math.max(0, y)) * g.w + Math.min(g.w - 1, Math.max(0, x))]
}

/** Bilinear sample at (u, v) in 0..1. */
function sample(g: Grid, u: number, v: number) {
  const x = u * g.w - 0.5
  const y = v * g.h - 0.5
  const x0 = Math.floor(x)
  const y0 = Math.floor(y)
  const fx = x - x0
  const fy = y - y0
  return (clampAt(g, x0, y0) * (1 - fx) + clampAt(g, x0 + 1, y0) * fx) * (1 - fy)
    + (clampAt(g, x0, y0 + 1) * (1 - fx) + clampAt(g, x0 + 1, y0 + 1) * fx) * fy
}

/** Area average down to w × h. */
function shrink(g: Grid, w: number, h: number): Grid {
  return grid(w, h, (x, y) => {
    const x0 = Math.floor((x * g.w) / w)
    const y0 = Math.floor((y * g.h) / h)
    const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * g.w) / w))
    const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * g.h) / h))
    let s = 0
    for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) s += g.data[j * g.w + i]
    return s / ((x1 - x0) * (y1 - y0))
  })
}

const edges = (g: Grid): Grid => {
  const a = conv(g, kernels.edgeX)
  const b = conv(g, kernels.edgeY)
  return grid(g.w, g.h, (x, y) => Math.hypot(a.data[y * g.w + x], b.data[y * g.w + x]))
}

const blur = (g: Grid, times = 1): Grid => (times <= 0 ? g : blur(conv(g, kernels.blur), times - 1))
const clamp01 = (g: Grid): Grid => ({ ...g, data: g.data.map((v) => Math.min(1, Math.max(0, v))) })
const threshold = (g: Grid, t: number): Grid => ({ ...g, data: g.data.map((v) => (v > t ? 1 : 0)) })

function normalise(g: Grid): Grid {
  let m = 1e-6
  for (const v of g.data) m = Math.max(m, v)
  return { ...g, data: g.data.map((v) => v / m) }
}

const heatImage = (g: Grid, caption?: string): ImageVisual => ({ kind: 'image', channels: [g], scale: 'heat', caption })
const channelOf = (v: Visual): Grid => (v.kind === 'image' ? v.channels[0] : grid(1, 1))
const panel = (label: string, visual: BasicVisual): Panel => ({ label, visual })

// ---------- the street scene ----------

export const TRUE_BOXES = {
  car: { x: 0.12, y: 0.49, w: 0.46, h: 0.31 },
  person: { x: 0.70, y: 0.28, w: 0.17, h: 0.48 },
} satisfies Record<string, Box>

/** What each detector writes: close to the truth, never exactly on it. */
export const PREDICTED = {
  yolo: { car: { x: 0.13, y: 0.50, w: 0.45, h: 0.30 }, person: { x: 0.71, y: 0.29, w: 0.16, h: 0.47 } },
  retina: { car: { x: 0.12, y: 0.495, w: 0.46, h: 0.305 }, person: { x: 0.705, y: 0.285, w: 0.165, h: 0.475 } },
  mask: { person: { x: 0.70, y: 0.285, w: 0.17, h: 0.475 } },
} satisfies Record<string, Record<string, Box>>

const TONES = { car: 'orange', person: 'blue' } satisfies Record<string, Tone>

/** The photo with something drawn over it. */
export function street(extra: Partial<Omit<OverlayVisual, 'kind' | 'base'>> = {}, caption?: string): OverlayVisual {
  return { kind: 'overlay', base: streetImage(), ...extra, caption }
}

export const labelled = (b: Box, label: 'car' | 'person', score?: number): Box => ({ ...b, label, score, tone: TONES[label] })
export const trueBox = (label: 'car' | 'person'): Box => labelled(TRUE_BOXES[label], label)

const centre = (b: Box): [number, number] => [b.x + b.w / 2, b.y + b.h / 2]
const cellOf = (b: Box, n: number): [number, number] => [Math.floor(centre(b)[0] * n), Math.floor(centre(b)[1] * n)]

function iou(a: Box, b: Box) {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)
  const h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y)
  const inter = Math.max(0, w) * Math.max(0, h)
  return inter / (a.w * a.h + b.w * b.h - inter)
}

/** Keeps a box inside the picture. */
const fit = (b: Box): Box => ({ ...b, x: Math.min(1 - b.w, Math.max(0, b.x)), y: Math.min(1 - b.h, Math.max(0, b.y)) })

const jitter = (b: Box, r: () => number, move: number, size: number): Box => {
  const w = b.w * (1 + size * (2 * r() - 1))
  const h = b.h * (1 + size * (2 * r() - 1))
  return fit({ ...b, x: b.x + (b.w - w) / 2 + move * (2 * r() - 1), y: b.y + (b.h - h) / 2 + move * (2 * r() - 1), w, h })
}

let luma: Grid | undefined
const lumaOfStreet = () => luma ??= luminance(streetImage())

/** Red-ish pixels (the car body) and dark blue-green ones (the jacket and trousers), as stand-ins for learned detectors. */
function colourMaps(): { red: Grid; teal: Grid } {
  const [r, g, b] = streetImage()
  const l = lumaOfStreet()
  const red = grid(r.w, r.h, (x, y) => Math.max(0, r.data[y * r.w + x] - 0.5 * (g.data[y * r.w + x] + b.data[y * r.w + x]) - 0.2))
  const teal = grid(r.w, r.h, (x, y) => {
    const i = y * r.w + x
    return Math.max(0, 0.5 * (g.data[i] + b.data[i]) - r.data[i] - 0.1) * (1 - l.data[i])
  })
  return { red, teal }
}

// ---------- YOLO ----------

export function yoloEarlyMaps(): Visual {
  const small = shrink(lumaOfStreet(), 72, 72)
  const { red, teal } = colourMaps()
  return {
    kind: 'maps', total: 64,
    maps: [relu(conv(small, kernels.edgeX)), relu(conv(small, kernels.edgeY)), relu(conv(small, kernels.diag)), conv(small, kernels.blur), shrink(red, 72, 72), shrink(teal, 72, 72)],
    caption: '6 of 64 maps · 224 × 224',
  }
}

/** Edges, red mass, dark blue-green mass and brightness at 14 × 14: what is left after many convolutions and 4 poolings. */
function midMaps(): Grid[] {
  const { red, teal } = colourMaps()
  return [shrink(edges(lumaOfStreet()), 14, 14), shrink(red, 14, 14), shrink(teal, 14, 14), shrink(lumaOfStreet(), 14, 14)]
}

export const yoloMidMaps = (): Visual => ({ kind: 'maps', total: 1024, maps: midMaps(), caption: '4 of 1,024 maps · 14 × 14' })
/** A stride-2 convolution halves the grid; max pooling stands in for it. */
export const yoloLateMaps = (): Visual => ({ kind: 'maps', total: 1024, maps: midMaps().map((m) => maxPool(m)), caption: '4 of 1,024 maps · 7 × 7' })

const YOLO_CELLS = [PREDICTED.yolo.car, PREDICTED.yolo.person].map((b) => cellOf(b, 7))

/** Best box confidence per cell: high in the responsible cells, fading around them. */
function yoloHeat(): Grid {
  return grid(7, 7, (i, j) => Math.max(...YOLO_CELLS.map(([ci, cj], k) => (k ? 0.88 : 0.92) * Math.exp(-((i - ci) ** 2 + (j - cj) ** 2) / 1.6))))
}

export const yoloGrid = (): Visual => street({ lattice: { cols: 7, rows: 7 } }, '7 × 7 cells · 30 numbers each')
export const yoloConfidence = (): Visual =>
  street({ lattice: { cols: 7, rows: 7, active: YOLO_CELLS as [number, number][], heat: yoloHeat() } }, 'Orange: responsible cells · violet: confidence')

/** The boxes of the cells around each object that cover it too: the pile that NMS will thin out. */
export function yoloRawBoxes(): Visual {
  const r = rng(448)
  const boxes: Box[] = []
  for (const name of ['car', 'person'] as const) {
    const truth = TRUE_BOXES[name]
    const [ci, cj] = cellOf(PREDICTED.yolo[name], 7)
    for (let dj = -2; dj <= 2; dj++) {
      for (let di = -2; di <= 2; di++) {
        const cx = (ci + di + 0.5) / 7
        const cy = (cj + dj + 0.5) / 7
        const onObject = cx > truth.x - 0.04 && cx < truth.x + truth.w + 0.04 && cy > truth.y - 0.04 && cy < truth.y + truth.h + 0.04
        if (!onObject) continue
        const w = truth.w * (0.85 + 0.3 * r())
        const h = truth.h * (0.85 + 0.3 * r())
        boxes.push(fit({ x: (ci + di + r()) / 7 - w / 2, y: (cj + dj + r()) / 7 - h / 2, w, h, tone: TONES[name], dashed: true }))
      }
    }
  }
  return street({ lattice: { cols: 7, rows: 7 }, boxes }, `${boxes.length} of the 98 boxes · dashed`)
}

export const yoloFinal = (): Visual =>
  street({ boxes: [labelled(PREDICTED.yolo.car, 'car', 0.84), labelled(PREDICTED.yolo.person, 'person', 0.77)] }, 'After non-maximum suppression')

// ---------- feature pyramids (RetinaNet, Mask R-CNN) ----------

/** One level of the pyramid: more detail on fine levels, and the objects of the size that level suits. */
function levelMap(size: number, car: number, person: number): Grid {
  const base = normalise(shrink(edges(lumaOfStreet()), size, size))
  const blobs = [[TRUE_BOXES.car, car], [TRUE_BOXES.person, person]] as const
  return grid(size, size, (i, j) => {
    const x = (i + 0.5) / size
    const y = (j + 0.5) / size
    const spot = blobs.map(([b, amp]) => amp * Math.exp(-(((x - centre(b)[0]) / (b.w * 0.55)) ** 2 + ((y - centre(b)[1]) / (b.h * 0.55)) ** 2)))
    return 0.3 * base.data[j * size + i] + Math.max(...spot)
  })
}

export function pyramidStrip(levels: { label: string; size: number; car: number; person: number }[]): Visual {
  return { kind: 'strip', frames: levels.map((l) => panel(l.label, heatImage(levelMap(l.size, l.car, l.person)))), caption: 'Illustrative response of each level' }
}

// ---------- RetinaNet ----------

const P6_BASE = 256 / 800

/** The 9 anchors of one position: 3 sizes (×2^(k/3)) × 3 shapes (height / width = 0.5, 1, 2). */
function anchorsAt(cx: number, cy: number, base: number): Box[] {
  return [0, 1, 2].flatMap((k) => [0.5, 1, 2].map((ratio) => {
    const side = base * 2 ** (k / 3)
    const w = side / Math.sqrt(ratio)
    const h = side * Math.sqrt(ratio)
    return { x: cx - w / 2, y: cy - h / 2, w, h }
  }))
}

export function retinaAnchors(): Visual {
  // Only the best match of each object carries its IoU: more labels would hide each other.
  const matches = (centreX: number, centreY: number, truth: Box, tone: Tone): Box[] => {
    const scored = anchorsAt(centreX, centreY, P6_BASE).map((a) => ({ a, overlap: iou(a, truth) }))
    const best = Math.max(...scored.map((s) => s.overlap))
    return scored.map(({ a, overlap }) => (overlap < 0.5
      ? { ...a, tone: 'grey' as Tone, dashed: true }
      : { ...a, tone, dashed: true, label: overlap === best ? `IoU ${overlap.toFixed(2)}` : undefined }))
  }
  const car = matches(0.36, 0.60, TRUE_BOXES.car, 'orange')
  const person = matches(0.76, 0.52, TRUE_BOXES.person, 'blue').filter((b) => b.tone !== 'grey')
  return street({ boxes: [...car.filter((b) => b.tone === 'grey'), ...car.filter((b) => b.tone !== 'grey'), ...person] }, '9 anchors at one P6 position · matches in colour')
}

/** Anchors scored above 5 %: they gather on the two objects, a few with a high score. */
export function retinaScores(): Visual {
  const r = rng(800)
  const boxes: Box[] = []
  for (const [name, n] of [['car', 5], ['person', 4]] as const) {
    for (let i = 0; i < n; i++) {
      const b = i === 0 ? { ...PREDICTED.retina[name], dashed: true } : jitter(TRUE_BOXES[name], r, 0.03, 0.14)
      const score = Math.min(0.95, 0.1 + 1.15 * iou(b, TRUE_BOXES[name]) ** 3)
      boxes.push({ ...b, tone: TONES[name], dashed: true, score: i === 0 ? score : undefined })
    }
  }
  return street({ boxes }, `${boxes.length} anchors above 5 % · a few scores shown`)
}

export const retinaFinal = (): Visual =>
  street({ boxes: [labelled(PREDICTED.retina.car, 'car', 0.87), labelled(PREDICTED.retina.person, 'person', 0.81)] }, 'Corrected boxes after NMS')

// ---------- Mask R-CNN ----------

export function objectness(): Visual {
  const size = 20
  const edgeHint = normalise(shrink(edges(lumaOfStreet()), size, size))
  const heat = clamp01(grid(size, size, (i, j) => Math.max(0.9 * confidence(size, 0.8).data[j * size + i], 0.12 * edgeHint.data[j * size + i])))
  return street({ lattice: { cols: size, rows: size, heat } }, 'Objectness per position · 200 × 200 map shown at 20 × 20')
}

export function maskProposals(): Visual {
  const r = rng(1000)
  const boxes: Box[] = []
  for (const [name, n] of [['car', 7], ['person', 7]] as const) {
    for (let i = 0; i < n; i++) boxes.push({ ...jitter(TRUE_BOXES[name], r, 0.035, 0.18), tone: TONES[name], dashed: true })
  }
  return street({ boxes }, '14 of the 1,000 proposals')
}

export const maskBoxes = (): Visual =>
  street({ boxes: [labelled({ ...TRUE_BOXES.car, x: 0.125, w: 0.455 }, 'car', 0.98), labelled(PREDICTED.mask.person, 'person', 0.96)] }, 'Class and refined box for each proposal')

/** The 28 × 28 mask of the person, as a probability: the hard silhouette blurred once. */
const hardMask = (): Grid => channelOf(instanceMask())
const softMask = (): Grid => blur(hardMask())

export const personBoxOnPhoto = (): OverlayVisual => street({ boxes: [labelled(PREDICTED.mask.person, 'person')] }, 'Selected proposal')

const personCrop = (): ImageVisual => ({ ...(roiCrop() as ImageVisual), caption: undefined })

export const maskCrop = (): Visual => ({
  kind: 'compare', relation: 'becomes', op: 'RoIAlign',
  left: panel('Person box', personBoxOnPhoto()), right: panel('14×14 crop · photo proxy', personCrop()),
})

export function maskLogits(): Visual {
  return {
    kind: 'compare', relation: 'becomes', op: 'mask head',
    left: panel('14×14 crop', personCrop()),
    right: panel('person · after sigmoid', { kind: 'image', channels: [softMask()], caption: 'one 28 × 28 proposal mask' }),
  }
}

/** A 28 × 28 mask stretched into a box, on the whole photo. */
function paste(mask: Grid, box: Box, size = 144): Grid {
  return grid(size, size, (i, j) => {
    const u = (i + 0.5) / size
    const v = (j + 0.5) / size
    return u < box.x || u > box.x + box.w || v < box.y || v > box.y + box.h ? 0 : sample(mask, (u - box.x) / box.w, (v - box.y) / box.h)
  })
}

/** The 28 × 28 mask, stretched to its box and put back on the photo. */
export const maskOnPhoto = (caption?: string): OverlayVisual => street({
  regions: [{ mask: paste(softMask(), PREDICTED.mask.person), style: 'fill', tone: 'violet' }],
  boxes: [labelled(PREDICTED.mask.person, 'person', 0.96)],
}, caption)

export function maskVersus(): Visual {
  return {
    kind: 'compare', relation: 'versus',
    left: panel('Prediction', maskOnPhoto()),
    right: panel('Real mask', street({ regions: [{ mask: paste(hardMask(), TRUE_BOXES.person), style: 'fill', tone: 'violet' }], boxes: [trueBox('person')] })),
  }
}

// ---------- boxes against truth ----------

export function boxesVersus(predicted: Box[]): Visual {
  return {
    kind: 'compare', relation: 'versus',
    left: panel('Prediction', street({ boxes: predicted })),
    right: panel('Real boxes', street({ boxes: [trueBox('car'), trueBox('person')] })),
  }
}

// ---------- U-Net ----------

const SCALE = 388 / 572
const INSET = (1 - SCALE) / 2
const truthMask = (): Grid => channelOf(semanticMask())

let crop: Grid | undefined
/** The central 388 × 388 part of the tile: the area the network answers for. */
function cellCrop(): Grid {
  const cells = cellImage().channels[0]
  return crop ??= grid(112, 112, (i, j) => sample(cells, INSET + (SCALE * (i + 0.5)) / 112, INSET + (SCALE * (j + 0.5)) / 112))
}

/** Probability of "cell": a blur of the truth. The more blur, the less the decoder knows about the exact outline. */
const cellProbability = (blurs: number): Grid => clamp01(blur(truthMask(), blurs))
const predictedMask = (): Grid => threshold(cellProbability(2), 0.42)

export function unetEncoder(): Visual {
  const first = edges(shrink(cellImage().channels[0], 72, 72))
  const second = maxPool(first)
  const third = maxPool(second)
  return {
    kind: 'strip', caption: 'Illustrative maps: sharper edges to coarser blobs',
    frames: [
      panel('568² · 64', heatImage(first)), panel('280² · 128', heatImage(second)),
      panel('136² · 256', heatImage(blur(third))), panel('28² · 1,024', heatImage(shrink(blur(third, 2), 7, 7))),
    ],
  }
}

export function unetSkips(): Visual {
  const cells = cellImage().channels[0]
  const body = cellProbability(1)
  const level = (label: string, size: number) => {
    const down = edges(shrink(cells, size, size))
    return { label, down, up: mix([shrink(body, size, size), normalise(down)], [0.8, 0.4]) }
  }
  return {
    kind: 'flow', diagram: 'skips',
    levels: [level('568² → 392²', 32), level('280² → 200²', 24), level('136² → 104²', 16), level('64² → 56²', 12)],
    bottom: { label: '28² · 1,024', map: shrink(cellProbability(3), 7, 7) },
    caption: 'Orange: copy and crop',
  }
}

export function unetDecoder(): Visual {
  return {
    kind: 'compare', relation: 'versus',
    left: panel('Up-convolutions only', heatImage(cellProbability(10))),
    right: panel('With the skips', heatImage(cellProbability(1))),
    caption: 'Illustrative probability of "cell"',
  }
}

export function unetResult(): Visual {
  return {
    kind: 'overlay', base: [cellCrop()],
    regions: [{ mask: predictedMask(), style: 'fill', tone: 'green', label: 'cell' }],
    caption: 'Central 388 × 388 · cell where it wins',
  }
}

export function unetVersus(): Visual {
  const base = [cellCrop()]
  return {
    kind: 'compare', relation: 'versus',
    left: panel('Prediction', { kind: 'overlay', base, regions: [{ mask: predictedMask(), style: 'fill', tone: 'green' }] }),
    right: panel('Real mask', { kind: 'overlay', base, regions: [{ mask: truthMask(), style: 'fill', tone: 'blue' }] }),
  }
}
