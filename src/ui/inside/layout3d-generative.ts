/**
 * 3D treatments of the generative layers: where the blocks go and what the special tensors look like.
 * Pure data for layout3d.ts (no Three.js, no DOM). Colours and random patterns are illustrations:
 * they show which tensors correspond to each other, never real values.
 */
import type { InternalGraph, InternalNode } from '@/engine'
import { scaleDim } from '../viz3d/layout'
import { hashSeed, rng } from '../viz3d/sketch'
import type { Part3D } from './layout3d'
import { isLocked } from './diffusion'

/** Column and row of a block. Rows go down; fractions are allowed. */
export type Cell = [col: number, row: number]

export interface CellPlan {
  cells: Map<string, Cell>
  /** Fixed grid steps in 3D units. Default: from the block and label sizes. */
  step?: { x: number; y: number }
  /** Wires from these blocks go almost everywhere: drawn faint until one of their ends is selected. */
  quiet: Set<string>
  /** Labels show the name and the shape only; the panel has the rest. */
  terse?: boolean
  /** Scale of the glass boxes with and without feature maps. Default 1. */
  scale?: { spatial: number; other: number }
}

const PALETTE = ['#ffc9c9', '#ffec99', '#b2f2bb', '#a5d8ff', '#d0bfff', '#ffd8a8', '#99e9f2', '#fcc2d7']
const PLAIN = '#dee2e6'
/** Cells drawn per side of a grid, at most. */
const MAX_CELLS = 8

const plan = (cells: Record<string, Cell>, extra: Partial<CellPlan> = {}): CellPlan => ({ cells: new Map(Object.entries(cells)), quiet: new Set(), ...extra })

/** The two arms of the U: level i is drawn i steps lower. */
function unetPlan(g: InternalGraph): CellPlan {
  const levels = g.nodes.filter((n) => /^down\d+$/.test(n.id)).length
  const cells: Record<string, Cell> = { x: [0, 0], conv_in: [1, 0] }
  for (let i = 0; i < levels; i++) {
    cells[`down${i}`] = [2 + i, i]
    cells[`up${i}`] = [3 + levels + i, levels - 1 - i]
  }
  const mid = 2 + levels
  const end = 3 + 2 * levels
  Object.assign(cells, { mid: [mid, levels - 0.3], norm_out: [end, 0], conv_out: [end + 1, 0], y: [end + 2, 0], t: [mid - 2, -1.5], time: [mid - 0.6, -1.5], text: [mid + 1, -1.5] })
  return plan(cells, { step: { x: 2.75, y: 3.1 }, quiet: new Set(['time', 'text']), terse: true, scale: { spatial: 1, other: 0.65 } })
}

/** Hand-made arrangement of a graph, or null for the automatic one. */
export function cellPlan(g: InternalGraph): CellPlan | null {
  const has = (id: string) => g.nodes.some((n) => n.id === id)
  let p: CellPlan | null = null
  if (g.id === 'vae') p = plan({ h: [0, 0.5], mu: [1, 0], logvar: [1, 1], sigma: [2, 1], eps: [2, 2], scale: [3, 1], add: [4, 0], z: [5, 0] })
  else if (g.id === 'vq') p = plan({ codebook: [3, 0], ze: [0, 1], flat: [1, 1], dist: [2, 1], argmin: [3, 1], pick: [4, 1], grid: [5, 1], ste: [6, 1], out: [7, 1] })
  else if (g.id === 'style') {
    const add = has('add')
    const act = has('act')
    const d = has('demod') ? 1 : 0
    p = plan({
      w: [0, 0], affine: [1, 0], weight: [1, 1], mod: [2, 0], demod: [3, 0], x: [2 + d, 1], conv: [3 + d, 0], noise: [2 + d, 2], strength: [3 + d, 1],
      add: [4 + d, 0], act: [5 + d, 0], out: [4 + d + Number(add) + Number(act), 0],
    })
  } else if (g.id === 'unet') p = unetPlan(g)
  else if (g.id === 'controlnet')
    p = plan(
      {
        x: [0, 1], locked_down: [3, 1], locked_mid: [4, 1], add_mid: [6, 1], locked_up: [7, 1], y: [8, 1],
        zero: [4.5, 2.45], add_skips: [5.6, 2],
        copy_in: [1, 3], add_hint: [2, 3], copy_down: [3, 3], copy_mid: [4, 3], zero_mid: [5, 3],
        hint: [0, 4], hint_enc: [1, 4],
        t: [1, 0.1], locked_time: [2, 0.1], text: [5, 0.1], copy_time: [2.6, 4],
      },
      { step: { x: 3.7, y: 3.6 }, quiet: new Set(['locked_time', 'copy_time', 'text', 't']), terse: true, scale: { spatial: 0.8, other: 0.6 } },
    )
  if (!p) return null
  // Optional blocks (no text, no noise…) simply leave their cell empty; an unknown block means another graph.
  if (g.nodes.some((n) => !p.cells.has(n.id))) return null
  p.cells = new Map(g.nodes.map((n) => [n.id, p.cells.get(n.id)!]))
  return p
}

/** Spatial tensors: height = H, depth = W, thickness along the flow = channels, as U-Nets are usually drawn. */
const side = (n: number) => 0.72 * scaleDim(n)
const thickness = (c: number) => 0.1 + 0.05 * scaleDim(c)

const slab = (n: InternalNode, [c, h, w]: number[], extra: Partial<Part3D> = {}): Part3D => ({ x: 0, y: 0, z: 0, w: thickness(c), h: side(h), d: side(w), kind: n.kind, ...extra })
/** The same tensor turned towards the viewer: its H × W cells are visible. */
const front = (n: InternalNode, [c, h, w]: number[], extra: Partial<Part3D> = {}): Part3D => ({ x: 0, y: 0, z: 0, w: side(w), h: side(h), d: 2 * thickness(c), kind: n.kind, ...extra })

const isNoise = (n: InternalNode) => /~ N\(0|noisy|noise$/.test(n.label) && (n.kind === 'input' || n.kind === 'output')

/** A fixed random code for each cell of the index map; neighbours often share one, as in real images. */
export function codeMap(rows: number, cols: number, vectors: number, seed: string): number[] {
  const colors = Math.min(vectors, PALETTE.length)
  const rand = rng(hashSeed(seed))
  const out: number[] = []
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++) {
      const r = rand()
      if (j && r < 0.35) out.push(out[out.length - 1])
      else if (i && r < 0.65) out.push(out[(i - 1) * cols + j])
      else out.push(Math.floor(rand() * colors))
    }
  return out
}

function vqParts(n: InternalNode, g: InternalGraph): Part3D[] | null {
  const [, H, W] = g.nodes.find((x) => x.id === 'argmin')!.shapes[0]
  const [rows, cols] = [Math.min(H, MAX_CELLS), Math.min(W, MAX_CELLS)]
  const K = g.nodes.find((x) => x.id === 'codebook')!.shapes[0][0]
  const codes = codeMap(rows, cols, K, 'vq').map((k) => PALETTE[k])
  const grid = { rows, cols, masked: false }
  const shape = n.shapes[0].slice(1)
  switch (n.id) {
    case 'ze':
      return [front(n, shape, { grid })]
    case 'grid':
    case 'ste':
    case 'out':
      return [front(n, shape, { grid: { ...grid, fills: codes } })]
    case 'argmin':
      return [{ x: 0, y: 0, z: 0, w: side(W), h: side(H), d: 0.1, kind: n.kind, grid: { ...grid, fills: codes } }]
    case 'flat':
      return [{ x: 0, y: 0, z: 0, w: side(shape[0]), h: 2.2, d: 0.2, kind: n.kind, grid: { rows: 16, cols: 1, masked: false } }]
    case 'pick':
      return [{ x: 0, y: 0, z: 0, w: side(shape[0]), h: 2.2, d: 0.2, kind: n.kind, grid: { rows: 16, cols: 1, masked: false, fills: Array.from({ length: 16 }, (_, i) => codes[i % codes.length]) } }]
    case 'dist':
      return [{ x: 0, y: 0, z: 0, w: side(shape[0]), h: 2.2, d: 0.2, kind: n.kind, grid: { rows: 16, cols: 8, masked: false } }]
    case 'codebook': {
      // A stack of vectors. The coloured ones are those chosen in the index map.
      const drawn = Math.min(K, 2 * PALETTE.length)
      const used = [...new Set(codes)]
      return Array.from({ length: drawn }, (_, i) => ({
        x: 0, y: ((drawn - 1) / 2 - i) * 0.17, z: 0, w: side(shape[0]), h: 0.11, d: 0.4, kind: n.kind,
        // Spread over the stack when there is room for unused vectors in between.
        color: (drawn >= 2 * used.length ? (i % 2 ? undefined : used[i / 2]) : used[i]) ?? PLAIN,
      }))
    }
  }
  return null
}

/** Tile colours: a patch keeps its colour when it becomes a token. */
const tileColor = (i: number) => PALETTE[i % PALETTE.length]

function patchParts(n: InternalNode, g: InternalGraph): Part3D[] | null {
  const proj = g.nodes.find((x) => x.id === 'patches')
  const image = g.id === 'final' ? g.nodes.find((x) => x.id === 'unpatch')!.shapes[0] : g.nodes.find((x) => x.id === 'img')!.shapes[0]
  const tokens = g.id === 'final' ? g.nodes.find((x) => x.id === 'x')!.shapes[0][1] : proj!.shapes[0][2] * proj!.shapes[0][3]
  const ratio = image[2] / image[3]
  const cols = Math.max(1, Math.min(4, Math.round(Math.sqrt(tokens / ratio))))
  const rows = Math.max(1, Math.min(4, Math.round(Math.sqrt(tokens * ratio))))
  const grid = { rows, cols, masked: false }
  const [w, h] = [side(image[3]), side(image[2])]
  const tiles = (gap: number, depth: number): Part3D[] =>
    Array.from({ length: rows * cols }, (_, i) => {
      const [tw, th] = [w / cols, h / rows]
      return { x: ((i % cols) - (cols - 1) / 2) * (tw + gap), y: ((rows - 1) / 2 - Math.floor(i / cols)) * (th + gap), z: 0, w: tw, h: th, d: depth, kind: n.kind, color: tileColor(i) }
    })
  // One token per row, as in the attention diagrams: height = positions, width = features.
  const fills = Array.from({ length: rows * cols }, (_, i) => tileColor(i))
  const row = (features: number): Part3D[] => [{ x: 0, y: 0, z: 0, w: side(features), h: 2.4, d: 0.2, kind: n.kind, grid: { rows: rows * cols, cols: 1, masked: false, fills } }]
  const last = n.shapes[0][n.shapes[0].length - 1]
  switch (`${g.id}:${n.id}`) {
    case 'patch_embed:img':
    case 'final:y':
      return [front(n, n.shapes[0].slice(1), { grid, speckle: isNoise(n) })]
    case 'patch_embed:patches':
      return tiles(0.14, 0.16)
    case 'patch_embed:proj':
      return tiles(0.14, 0.7)
    case 'final:unpatch':
      return tiles(0.04, 0.2)
    case 'patch_embed:seq':
    case 'patch_embed:tokens':
    case 'final:x':
    case 'final:norm':
    case 'final:mod':
    case 'final:linear':
      return row(last)
  }
  return null
}

/** Convolution kernels seen from the front: filters × input channels, one slab per image once modulated. */
function kernelParts(n: InternalNode, g: InternalGraph): Part3D[] | null {
  if (n.id !== 'weight' && n.id !== 'mod' && n.id !== 'demod') return null
  const [Cout, Cin] = g.nodes.find((x) => x.id === 'weight')!.shapes[0]
  const [rows, cols] = [6, 8]
  const base = { x: 0, y: 0, w: side(Cin), h: side(Cout), d: 0.1, kind: n.kind }
  if (n.id === 'weight') return [{ ...base, z: 0, grid: { rows, cols, masked: false } }]
  const images = Math.min(n.shapes[0][0], 4)
  return Array.from({ length: images }, (_, k) => {
    // One shade per column: the scale s_i of that input channel, different for each image.
    const rand = rng(hashSeed(`style${k}`))
    const shade = Array.from({ length: cols }, () => Math.round(35 + rand() * 60))
    const fills = Array.from({ length: rows * cols }, (_, i) => `color-mix(in srgb, #ff922b ${n.id === 'mod' ? shade[i % cols] : Math.round(45 + shade[i % cols] * 0.2)}%, #fff9db)`)
    return { ...base, z: (k - (images - 1) / 2) * 0.45, grid: { rows, cols, masked: false, fills } }
  })
}

/** A glass box with the feature maps of a spatial block: smaller when the resolution drops, purple when there is attention. */
export function spatialMiniature(detail: InternalGraph, frozen: boolean): Part3D[] | null {
  const steps = detail.nodes.filter((n) => (n.kind === 'linear' || n.kind === 'block') && n.shapes[0].length === 4)
  if (!steps.length || detail.nodes[detail.nodes.length - 1].shapes[0].length !== 4) return null
  const shown = steps.length <= 7 ? steps : Array.from({ length: 7 }, (_, i) => steps[Math.round((i * (steps.length - 1)) / 6)])
  const big = Math.max(...shown.map((n) => side(n.shapes[0][2])))
  const bigZ = Math.max(...shown.map((n) => side(n.shapes[0][3])))
  const pitch = Math.min(0.32, 1.9 / shown.length)
  const maps = shown.map((n, i): Part3D => ({
    ...slab(n, n.shapes[0].slice(1)),
    x: (i - (shown.length - 1) / 2) * pitch, w: pitch * 0.55,
    kind: frozen ? 'input' : /attn/.test(n.id) ? 'matmul' : 'linear',
  }))
  return [{ x: 0, y: 0, z: 0, w: shown.length * pitch + 0.3, h: big + 0.4, d: bigZ + 0.4, kind: frozen ? 'input' : 'block', glass: true }, ...maps]
}

/** Blocks of a node with a special drawing, or null for the general rules. */
export function generativeParts(n: InternalNode, g: InternalGraph): Part3D[] | null {
  if (n.detail) {
    if (g.id === 'controlnet' && isLocked(n.id) && n.shapes[0].length === 4) {
      return [slab(n, n.shapes[0].slice(1), { kind: 'input', w: 1.4 })]
    }
    return spatialMiniature(n.detail, isLocked(n.id))
  }
  if (g.attention) return null
  if (g.id === 'vq') return vqParts(n, g)
  if (g.id === 'patch_embed' || g.id === 'final') {
    const p = patchParts(n, g)
    if (p) return p
  }
  if (g.id === 'style') {
    const p = kernelParts(n, g)
    if (p) return p
  }
  const shape = n.shapes[0].slice(1)
  const speckle = isNoise(n)
  if (shape.length === 3) return [slab(n, shape, { speckle })]
  if (speckle && shape.length === 1) return [{ x: 0, y: 0, z: 0, w: 0.62, h: 0.42 * scaleDim(shape[0]), d: 0.62, kind: n.kind, speckle }]
  return null
}
