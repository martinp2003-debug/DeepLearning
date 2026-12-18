/**
 * Pure layout helpers for the 3D view: tensor shape -> box dimensions and positions.
 * No Three.js, no DOM: unit-testable in node.
 */
import type { RunResult } from '@/engine'
import type { Loss } from '@/presets/key-ideas'

export interface Block {
  /** Layer id, or INPUT_ID for the input tensor. */
  id: string
  /** Layer type (e.g. "Conv2d"), or "Input". */
  type: string
  /** Output shape without the batch dimension. */
  shape: number[]
  /** Trainable parameters of the layer (0 for the input). */
  params: number
  /** Shape-preserving layer drawn as a small flat marker instead of a full box. */
  marker: boolean
  /** Extents along X (width), Y (height), Z (depth). */
  w: number
  h: number
  d: number
  /** Center position; boxes sit on the ground plane (y = h / 2). */
  x: number
  y: number
  z: number
}

export interface Layout {
  blocks: Block[]
  /** Set when a layer failed: blocks stop before it. */
  truncated: { index: number; message: string } | null
  /** What training does with the output. Null: unknown, or the network is not complete. */
  loss: LossLink | null
  /** Bounding box of all blocks, loss included. */
  min: [number, number, number]
  max: [number, number, number]
}

/** The output and what it is compared with, face to face. Not a layer: only the link between them is the loss. */
export interface LossLink {
  info: Loss
  /** Ghost of the output: same size, further along X. */
  ghost: Pick<Block, 'x' | 'y' | 'z' | 'w' | 'h' | 'd'>
  /** Ends of the link: right face of the output, left face of the ghost. */
  from: number
  to: number
  /** Height at which the error travels back, over every block. */
  returnY: number
}

export const INPUT_ID = '__input__'
export const LOSS_ID = '__loss__'

const SIZE_MIN = 0.3
const SIZE_MAX = 4
/** Extent at which the log scale saturates. */
const N_REF = 1024
export const BAR_THICKNESS = 0.3
export const GAP = 0.9
const MARKER_GAP = 0.45
const MARKER_THICKNESS = 0.14

/** Log-scaled size: tiny and huge tensors both stay readable. */
export function scaleDim(n: number): number {
  if (!Number.isFinite(n) || n <= 1) return SIZE_MIN
  const t = Math.min(1, Math.log(n) / Math.log(N_REF))
  return SIZE_MIN + (SIZE_MAX - SIZE_MIN) * t
}

/** Shapes kept as-is by these layers: activations, dropout, normalisation. */
const MARKER_RE = /^(ReLU|LeakyReLU|PReLU|ELU|SELU|GELU|SiLU|Swish|Mish|Sigmoid|Tanh|Softmax|LogSoftmax|Softplus|Hard\w*|Dropout\w*|\w*Norm\w*|Identity|Activation)$/

export function isMarkerType(type: string): boolean {
  return MARKER_RE.test(type)
}

/** Box extents (w, h, d) for a shape without batch dimension. */
export function boxDims(shape: number[]): { w: number; h: number; d: number } {
  const n = shape.length
  if (n === 0) return { w: BAR_THICKNESS, h: SIZE_MIN, d: BAR_THICKNESS }
  if (n === 1) return { w: BAR_THICKNESS, h: scaleDim(shape[0]), d: BAR_THICKNESS }
  // Sequence (L, F): slab with depth f(L), height f(F).
  if (n === 2) return { w: BAR_THICKNESS, h: scaleDim(shape[1]), d: scaleDim(shape[0]) }
  // (C, H, W) and beyond: middle dims (D, H, ...) are merged into the height.
  const middle = shape.slice(1, -1).reduce((a, b) => a * b, 1)
  return { w: scaleDim(shape[n - 1]), h: scaleDim(middle), d: scaleDim(shape[0]) }
}

/** Build the left-to-right layout. Layers from the first error on are omitted. `lossInfo` adds the loss after the output. */
export function computeLayout(result: RunResult, lossInfo?: Loss): Layout {
  const specs: Pick<Block, 'id' | 'type' | 'shape' | 'params'>[] = [
    { id: INPUT_ID, type: 'Input', shape: result.input.slice(1), params: 0 },
  ]
  let truncated: Layout['truncated'] = null
  for (const l of result.layers) {
    if (l.error || !l.output) {
      truncated = { index: l.index, message: l.error ?? 'Input shape unavailable' }
      break
    }
    specs.push({ id: l.id, type: l.type, shape: l.output.slice(1), params: l.trainable })
  }

  const blocks: Block[] = []
  let cursor = 0
  for (const s of specs) {
    const marker = s.type !== 'Input' && isMarkerType(s.type)
    let { w, h, d } = boxDims(s.shape)
    if (marker) {
      w = MARKER_THICKNESS
      h = Math.min(Math.max(h * 0.6, 0.5), 1.6)
      d = Math.min(Math.max(d * 0.6, 0.5), 1.6)
    }
    const gap = marker ? MARKER_GAP : GAP
    if (blocks.length > 0) cursor += gap
    blocks.push({ ...s, marker, w, h, d, x: cursor + w / 2, y: h / 2, z: 0 })
    cursor += w
  }

  const min: [number, number, number] = [Infinity, 0, Infinity]
  const max: [number, number, number] = [-Infinity, 0, -Infinity]
  for (const b of blocks) {
    min[0] = Math.min(min[0], b.x - b.w / 2)
    max[0] = Math.max(max[0], b.x + b.w / 2)
    min[2] = Math.min(min[2], b.z - b.d / 2)
    max[2] = Math.max(max[2], b.z + b.d / 2)
    max[1] = Math.max(max[1], b.h)
  }
  let loss: LossLink | null = null
  if (lossInfo && !truncated && blocks.length > 1) {
    const { x, y, z, w, h, d } = blocks[blocks.length - 1]
    const from = x + w / 2
    // Long networks are seen from afar: the link grows with them, within reason.
    const to = from + Math.max(2.4, Math.min(7, (max[0] - min[0]) * 0.12))
    loss = { info: lossInfo, ghost: { x: to + w / 2, y, z, w, h, d }, from, to, returnY: max[1] + 0.7 }
    max[0] = to + w
    max[1] = loss.returnY
  }
  return { blocks, truncated, loss, min, max }
}

/** "(64×128×128)"; "()" for a scalar. */
export function shapeLabel(shape: number[]): string {
  return `(${shape.join('×')})`
}
