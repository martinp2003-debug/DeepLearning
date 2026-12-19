/**
 * Pure layout helpers for the 3D view: tensor shape -> box dimensions and positions.
 * No Three.js, no DOM: unit-testable in node.
 */
import type { LayerInstance, RunResult } from '@/engine'
import type { Loss } from '@/presets/key-ideas'
import { operationFor, type Operation } from './network/operation-spec'
import { placeTransformer, transformerDepths, finalizeTransformerBranches, type TransformerBranch } from './network/transformer-layout'

export interface Block {
  /** Layer id, or INPUT_ID for the input tensor. */
  id: string
  /** Layer type (e.g. "Conv2d"), or "Input". */
  type: string
  /** Output shape without the batch dimension. */
  shape: number[]
  /** Trainable parameters of the layer (0 for the input). */
  params: number
  operation?: Operation
  /** Shape-preserving layer drawn as a small flat marker instead of a full box. */
  marker: boolean
  /** Thin marker that carries a full spatial face into a window operation. */
  spatialMarker?: boolean
  /** Local extents along X (width), Y (height), Z (depth). */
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
  sourceInput: boolean
  transformers: Map<string, TransformerBranch>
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
  /** Height of the comparison at the producing tensor. */
  outputY?: number
  from: number
  to: number
  /** Height at which the error travels back, over every block. */
  returnY: number
}

export const INPUT_ID = '__input__'
export const LOSS_ID = '__loss__'

const SIZE_MIN = 0.3
export const BAR_THICKNESS = 0.3
export const GAP = 0.9
const MARKER_GAP = 0.45
const MARKER_THICKNESS = 0.14

/** The powered log preserves differences at common sizes and compresses the upper tail. */
export function scaleDim(n: number): number {
  if (!Number.isFinite(n) || n <= 1) return SIZE_MIN
  const size = SIZE_MIN + 0.58 * Math.log1p((n - 1) / 8) ** 1.35
  // Soften the upper tail so long vectors leave room for the feature maps and labels.
  const knee = 3.2
  const compression = 1.15
  return size <= knee ? size : knee + compression * Math.log1p((size - knee) / compression)
}

/** Shapes kept as-is by these layers: activations, dropout, normalisation. */
const MARKER_RE = /^(ReLU|LeakyReLU|PReLU|ELU|SELU|GELU|SiLU|Swish|Mish|Sigmoid|Tanh|Softmax|LogSoftmax|Softplus|Hard\w*|Dropout\w*|\w*Norm\w*|Identity|Activation)$/

export function isMarkerType(type: string): boolean {
  return MARKER_RE.test(type)
}

/** Box extents (w, h, d) for a shape without batch dimension. */
export function boxDims(shape: number[], spatial1d = false): { w: number; h: number; d: number } {
  const n = shape.length
  if (n === 0) return { w: BAR_THICKNESS, h: SIZE_MIN, d: BAR_THICKNESS }
  if (n === 1) return { w: BAR_THICKNESS, h: scaleDim(shape[0]), d: BAR_THICKNESS }
  if (n === 2 && spatial1d) return { w: scaleDim(shape[0]), h: scaleDim(shape[1]), d: BAR_THICKNESS }
  // Sequence (L, F): slab with depth f(L), height f(F).
  if (n === 2) return { w: BAR_THICKNESS, h: scaleDim(shape[1]), d: scaleDim(shape[0]) }
  // (C, H, W) and beyond: middle dims (D, H, ...) are merged into the height.
  const middle = shape.slice(1, -1).reduce((a, b) => a * b, 1)
  return { w: scaleDim(shape[0]), h: scaleDim(middle), d: scaleDim(shape[n - 1]) }
}

/** U-Net blocks are turned 90° from the other tensors so their graph faces the viewer. */
function turnsAcross({ type, shape }: Pick<Block, 'type' | 'shape'>): boolean {
  return (type === 'UNetClassic' || type === 'UNet2D') && shape.length === 3
}

/** Build the left-to-right layout. Layers from the first error on are omitted. `lossInfo` adds the loss after the output. */
export function computeLayout(result: RunResult, lossInfo?: Loss, layers?: readonly LayerInstance[]): Layout {
  const committed = new Map(layers?.map((layer) => [layer.id, layer]))
  const sourceInput = result.layers.some((layer) => layer.type === 'Transformer')
  const specs: Pick<Block, 'id' | 'type' | 'shape' | 'params' | 'operation'>[] = [
    { id: INPUT_ID, type: 'Input', shape: result.input.slice(1), params: 0 },
  ]
  let truncated: Layout['truncated'] = null
  for (const l of result.layers) {
    if (l.error || !l.output) {
      truncated = { index: l.index, message: l.error ?? 'Input shape unavailable' }
      break
    }
    specs.push({ id: l.id, type: l.type, shape: l.output.slice(1), params: l.trainable, operation: operationFor(l, committed.get(l.id)) })
  }

  const blocks: Block[] = []
  const transformers = new Map<string, TransformerBranch>()
  let cursor = 0
  const readsSpatial1d = new Set<number>()
  for (const [i, s] of specs.entries()) {
    if (s.operation?.kind !== 'window' || s.operation.size.length !== 1) continue
    readsSpatial1d.add(i)
    for (let j = i - 1; j >= 0; j--) {
      readsSpatial1d.add(j)
      if (!isMarkerType(specs[j].type)) break
    }
  }
  let lane = 0
  let spatial1d = false
  for (const [i, s] of specs.entries()) {
    const marker = s.type !== 'Input' && isMarkerType(s.type)
    const next = specs[i + 1]?.operation
    spatial1d = s.shape.length === 2 && (readsSpatial1d.has(i) || (marker && spatial1d))
    const spatialMarker = marker && next?.kind === 'window'
    let { w, h, d } = boxDims(s.shape, spatial1d)
    if (s.type === 'Input' && s.shape.length === 1 && specs[1]?.type === 'Embedding') {
      h = SIZE_MIN
      d = scaleDim(s.shape[0])
    }
    // U-Net sits broadside to the viewer: 90° from the input and the target, which keep channels along X.
    if (turnsAcross(s)) [w, d] = [d, w]
    if (marker) {
      w = MARKER_THICKNESS
      if (!spatialMarker) {
        h = Math.min(Math.max(h * 0.6, 0.5), 1.6)
        d = Math.min(Math.max(d * 0.6, 0.5), 1.6)
      }
    }
    const gap = marker ? MARKER_GAP : s.type === 'Transformer' ? 3.65 : sourceInput ? 2.4 : GAP
    if (blocks.length > 0) cursor += gap
    let block: Block = { ...s, marker, spatialMarker, w, h, d, x: cursor + w / 2, y: h / 2, z: lane }
    const layer = result.layers[i - 1]
    if (layer?.type === 'Transformer' && layer.input) {
      const shape = layer.input.slice(1)
      const dims = boxDims(shape)
      const encoder = { ...block, ...dims, shape, x: cursor + dims.w / 2, y: dims.h / 2 }
      const branch = placeTransformer(encoder, block, transformerDepths(layer))
      transformers.set(block.id, branch)
      block = branch.decoder
      lane = block.z
      cursor = block.x - block.w / 2
    }
    blocks.push(block)
    cursor += w
  }

  const min: [number, number, number] = [Infinity, 0, Infinity]
  const max: [number, number, number] = [-Infinity, 0, -Infinity]
  const include = (b: Block) => {
    min[0] = Math.min(min[0], b.x - b.w / 2)
    max[0] = Math.max(max[0], b.x + b.w / 2)
    min[2] = Math.min(min[2], b.z - b.d / 2)
    max[2] = Math.max(max[2], b.z + b.d / 2)
    max[1] = Math.max(max[1], b.h)
  }
  blocks.forEach(include)
  finalizeTransformerBranches(blocks, transformers, include, (points) => {
    for (const [x, y, z] of points) {
      min[0] = Math.min(min[0], x)
      min[2] = Math.min(min[2], z)
      max[0] = Math.max(max[0], x)
      max[1] = Math.max(max[1], y)
      max[2] = Math.max(max[2], z)
    }
  })
  let loss: LossLink | null = null
  if (lossInfo && !truncated && blocks.length > 1) {
    const last = blocks[blocks.length - 1]
    // Size the counterpart from what the loss reads. Display-only markers can be much thinner.
    const shape = lossInfo.against.kind === 'noise-slice' ? [last.shape[0] / 2, ...last.shape.slice(1)] : last.shape
    const { w, h, d } = lossInfo.against.kind === 'token-ids'
      ? { w: BAR_THICKNESS, h: SIZE_MIN, d: scaleDim(shape[0]) }
      : lossInfo.against.kind === 'external-model'
        ? { w: 0.6, h: 0.85, d: 0.6 }
        : boxDims(shape, spatial1d)
    const y = h / 2
    const from = last.x + last.w / 2
    // Long networks are seen from afar: the link grows with them, within reason.
    const to = from + Math.max(transformers.size ? 3.2 : 2.4, Math.min(7, (max[0] - min[0]) * 0.12))
    loss = { info: lossInfo, ghost: { x: to + w / 2, y, z: last.z, w, h, d }, outputY: last.y, from, to, returnY: max[1] + 0.7 }
    max[0] = Math.max(max[0], to + w)
    max[2] = Math.max(max[2], last.z + d / 2)
    min[2] = Math.min(min[2], last.z - d / 2)
    max[1] = loss.returnY
  }
  return { blocks, sourceInput, transformers, truncated, loss, min, max }
}

/** "(64×128×128)"; "()" for a scalar. */
export function shapeLabel(shape: number[]): string {
  return `(${shape.join('×')})`
}
