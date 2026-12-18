/**
 * Pure 3D layout of the inside view (no Three.js, no DOM: unit-tested).
 *
 * Axes, the same everywhere: X = data flow (or time), Y = parallel branches (or stacked layers),
 * Z = copies of one tensor (attention heads, RNN directions, repeated layers).
 *
 * Every tensor is a block sized from its shape without the batch, on the log scale of the network
 * view. Parts of a concatenation are drawn additive, so cutting and joining is visible:
 *   attention  tensors face the viewer: height = L (rows), width = E (columns); a head is a strip of
 *              width E / h, the score matrix an L × S slab per head, all stacked in depth.
 *   RNN cell   a (N, H) vector is a bar; a (N, G·H) tensor is G bars on top of each other.
 *   others     like the network view: height = features, depth = positions.
 *   images     (N, C, H, W): height = H, depth = W, thickness = channels.
 * Generative layers have their own arrangement and drawings: see layout3d-generative.ts.
 */
import type { InternalGraph, InternalKind, InternalNode, UnrolledRecurrent } from '@/engine'
import { scaleDim } from '../viz3d/layout'
import { layoutGraph, shapesText, stepColumns } from './layout'
import { nodeSplit, splitText, splitTextCompact } from './paramSplit'
import { cellPlan, generativeParts, type CellPlan } from './layout3d-generative'
import { visibleLength } from './text'
import { inceptionCells, spatialBoxes, visionCells } from './layout-vision'

export type V3 = [number, number, number]

/** Axis-aligned box given by its centre and extents. */
export interface Box3D {
  x: number
  y: number
  z: number
  w: number
  h: number
  d: number
}

export interface Part3D extends Box3D {
  kind: InternalKind
  /** Short text written on the front face ("Q", "f"). */
  face?: string
  /** Vertical rules on the front face: the heads side by side. */
  bands?: number
  /** Matrix cells on the front face; `masked` shades the cells above the diagonal, `fills` colours them row by row. */
  grid?: { rows: number; cols: number; masked: boolean; fills?: string[] }
  /** Outlines for example anchor templates or an RoI crop, in normalized face coordinates. */
  outlines?: ReturnType<typeof spatialBoxes>
  /** See-through container around other parts. */
  glass?: boolean
  /** Replaces the colour of `kind`. */
  color?: string
  /** Random dots: this tensor is noise. */
  speckle?: boolean
}

export interface Node3D extends Box3D {
  id: string
  /** Nodes sharing a key are selected together. */
  key: string
  parts: Part3D[]
  /** null: drawn without its own label. */
  label: string | null
  /** Monospace lines under the label (shape, heads, params). */
  lines: string[]
  /** Holds its own diagram. */
  composite: boolean
}

export interface Edge3D {
  from: string
  to: string
  /** `time` = between two steps of an unrolled RNN. */
  kind: 'data' | 'residual' | 'state' | 'time'
  /** Axis the curve leaves and enters along; `free`: the points are the curve. */
  axis: 'x' | 'y' | 'free'
  points: V3[]
  /** Faint until one of its ends is selected. */
  quiet?: boolean
}

export interface Text3D {
  text: string
  at: V3
}

export interface Layout3D {
  nodes: Node3D[]
  edges: Edge3D[]
  /** Outlines of the repeated copies (× N layers, × D directions) behind the diagram. */
  ghosts: Box3D[][]
  texts: Text3D[]
  min: V3
  max: V3
}

/** Pixels of the 2D layout engine per 3D unit. */
const PX = 40
/** Room kept under a block for its label, in 3D units (matrices have more lines of text than vectors). */
const hasMatrices = (g: InternalGraph) => g.nodes.some((n) => (n.shapes[0]?.length ?? 0) > 2)
const labelRoom = (g: InternalGraph) => (hasMatrices(g) ? 2.7 : 1.6)
/** Typical width / height of the dialog canvas. */
const ASPECT = 1.7
/** Above this many heads, only this many slices are drawn (the label keeps the real count). */
export const MAX_SLICES = 32
const MAX_GHOSTS = 2

const matrixDim = (n: number) => 0.8 * scaleDim(n)
const vectorDim = (n: number) => 0.42 * scaleDim(n)
const slabDim = (n: number) => 0.72 * scaleDim(n)

/** Attention-head slices: `n` boxes w × h stacked along Z, centred on 0, front one last. */
export function headSlices(heads: number, w: number, h: number): Box3D[] {
  const n = Math.min(heads, MAX_SLICES)
  const pitch = n > 1 ? Math.min(0.42, 3 / (n - 1)) : 0
  const d = n > 1 ? pitch * 0.3 : 0.14
  return Array.from({ length: n }, (_, i) => ({ x: 0, y: 0, z: (i - (n - 1) / 2) * pitch, w, h, d }))
}

/** G equal bars of height `h` from top to bottom, centred on 0, `gap` apart. */
export function gateSlices(gates: number, h: number, gap = 0): Box3D[] {
  const step = h + gap
  return Array.from({ length: gates }, (_, i) => ({ x: 0, y: ((gates - 1) / 2 - i) * step, z: 0, w: 0.62, h, d: 0.62 }))
}

/** RNN slices look like the gate they feed; other slices (adaLN) keep the colour of a split. */
const gateKind = (g: string): InternalKind => (/^[gnh]$/.test(g) ? 'activation' : /^[iforz]$/.test(g) ? 'gate' : 'split')

/** Letter or operator written on a block. */
function faceOf(n: InternalNode, attention: boolean): string | undefined {
  if (attention) return { q: 'Q', k: 'K', v: 'V', x: n.label === 'X' ? 'X' : 'x', mem: 'm', y: 'Y' }[n.id]
  if (n.kind === 'gate') return n.id
  if (n.kind === 'activation' && n.id.length === 1) return n.id
  if (n.kind === 'elementwise' && !n.gates) return /[+⊙]/.exec(n.label)?.[0].replace('⊙', '×')
  return undefined
}

/** Blocks of a node, centred on the origin. */
export function nodeParts(n: InternalNode, g: InternalGraph): Part3D[] {
  if (n.channelGroups) {
    const [, , h, w] = n.shapes[0]
    return headSlices(Math.min(n.channelGroups, 6), slabDim(w), slabDim(h)).map((slice) => ({ ...slice, kind: 'linear' }))
  }
  if (n.spatial) {
    const gridSize = n.spatial.kind === 'grid' ? Math.min(n.spatial.size, 16) : 5
    return [{
      x: 0, y: 0, z: 0, w: 2.5, h: 2.5, d: 0.18, kind: n.kind,
      grid: { rows: gridSize, cols: gridSize, masked: false }, outlines: spatialBoxes(n.spatial),
    }]
  }
  const special = generativeParts(n, g)
  if (special) return special
  if (n.detail) return miniature(n.detail)
  const shape = (n.shapes[0] ?? []).slice(1)
  const last = shape[shape.length - 1] ?? 1
  const a = g.attention

  if (a) {
    const heads = n.heads ?? 1
    const E = matrixDim(a.embed)
    if (n.kind === 'matmul' || n.kind === 'softmax') {
      // (h, L, S) scores, or the (h, L, d_k) product A·V.
      if (last === a.keyLength && n.id !== 'av') {
        const grid = { rows: Math.min(a.queryLength, 8), cols: Math.min(a.keyLength, 8), masked: a.masked }
        return headSlices(heads, matrixDim(a.keyLength), matrixDim(a.queryLength)).map((b) => ({ ...b, kind: n.kind, grid }))
      }
    }
    const rows = matrixDim(shape[shape.length - 2] ?? 1)
    if (n.heads) return headSlices(heads, Math.max(E / heads, 0.3), rows).map((b) => ({ ...b, kind: n.kind }))
    const bands = n.kind === 'linear' || n.kind === 'concat' ? (n.id === 'out' ? undefined : Math.min(a.heads, MAX_SLICES)) : undefined
    return [{ x: 0, y: 0, z: 0, w: E, h: rows, d: 0.24, kind: n.kind, face: faceOf(n, true), bands }]
  }

  if (shape.length <= 1) {
    if (n.gates) {
      const open = n.kind === 'split'
      const tinted = open || n.kind === 'elementwise'
      const part = last / (open ? 1 : n.gates.length)
      return gateSlices(n.gates.length, vectorDim(part), open ? 0.22 : 0).map((b, i) => ({
        ...b,
        kind: tinted ? gateKind(n.gates![i]) : n.kind,
        face: tinted ? n.gates![i] : undefined,
      }))
    }
    // A sequence of ids has no feature axis: a row of positions. Otherwise a feature vector.
    if (n.id === 'ids') return [{ x: 0, y: 0, z: 0, w: 0.3, h: 0.3, d: slabDim(last), kind: n.kind }]
    return [{ x: 0, y: 0, z: 0, w: 0.62, h: vectorDim(last), d: 0.62, kind: n.kind, face: faceOf(n, false) }]
  }

  // (L, F) sequence, like the network view. Adds and norms keep the shape: thinner.
  const thin = n.kind === 'residual' || n.kind === 'norm' || n.kind === 'activation'
  return [{ x: 0, y: 0, z: 0, w: thin ? 0.16 : 0.3, h: slabDim(last), d: slabDim(shape[0]), kind: n.kind }]
}

/** A glass box with a small version of what is inside. */
function miniature(detail: InternalGraph): Part3D[] {
  const box: Part3D = { x: 0, y: 0, z: 0, w: 3.2, h: 2.7, d: 1.9, kind: 'block', glass: true }
  const a = detail.attention
  if (a) {
    const qkv = ['Q', 'K', 'V'].map((face, i): Part3D => ({ x: -1.08, y: 0.8 - i * 0.8, z: 0, w: 0.66, h: 0.62, d: 0.12, kind: 'linear', face }))
    const n = Math.min(a.heads, 8)
    const pitch = n > 1 ? 1.4 / (n - 1) : 0
    const scores = Array.from({ length: n }, (_, i): Part3D => ({
      x: 0.12, y: 0.3, z: n > 1 ? -0.7 + i * pitch : 0, w: 0.9, h: 0.9, d: 0.05, kind: 'matmul', grid: { rows: 4, cols: 4, masked: a.masked },
    }))
    return [box, ...qkv, ...scores, { x: 1.18, y: 0, z: 0, w: 0.56, h: 0.8, d: 0.12, kind: 'linear' }]
  }
  // E → F → F → E: one slab per computing step.
  const steps = detail.nodes.filter((n) => n.kind !== 'input' && n.kind !== 'output')
  const dims = steps.map((n) => n.shapes[0][n.shapes[0].length - 1])
  const top = Math.max(...dims.map(scaleDim))
  return [
    box,
    ...steps.map((n, i): Part3D => ({
      x: steps.length > 1 ? -0.95 + (1.9 * i) / (steps.length - 1) : 0, y: 0, z: 0, w: 0.2, h: (2 * scaleDim(dims[i])) / top, d: 1.2, kind: n.kind,
    })),
  ]
}

function extent(parts: Box3D[]): { min: V3; max: V3 } {
  const min: V3 = [Infinity, Infinity, Infinity]
  const max: V3 = [-Infinity, -Infinity, -Infinity]
  for (const p of parts) {
    const c: V3 = [p.x, p.y, p.z]
    const s: V3 = [p.w, p.h, p.d]
    for (let i = 0; i < 3; i++) {
      min[i] = Math.min(min[i], c[i] - s[i] / 2)
      max[i] = Math.max(max[i], c[i] + s[i] / 2)
    }
  }
  return { min, max }
}

const boxOf = ({ min, max }: { min: V3; max: V3 }): Box3D => ({
  x: (min[0] + max[0]) / 2, y: (min[1] + max[1]) / 2, z: (min[2] + max[2]) / 2,
  w: max[0] - min[0], h: max[1] - min[1], d: max[2] - min[2],
})

const moveTo = <T extends Box3D>(b: T, dx: number, dy: number, dz: number): T => ({ ...b, x: b.x + dx, y: b.y + dy, z: b.z + dz })

const scaled = (p: Part3D, k: number): Part3D => ({ ...p, x: p.x * k, y: p.y * k, z: p.z * k, w: p.w * k, h: p.h * k, d: p.d * k })

function labelLines(n: InternalNode, g: InternalGraph, terse = false): string[] {
  const out = [shapesText(n.shapes)]
  if (terse) {
    // Terse diagrams still say where the weights are: composite blocks carry a compact count.
    const compactCount = n.detail ? splitTextCompact(nodeSplit(n)) : null
    if (compactCount) out.push(compactCount)
    return out
  }
  const fromLayer = n.id === 'x' ? /^h_t\^\((\d+)\)$/.exec(n.label)?.[1] : undefined
  if (fromLayer !== undefined) out.push(`from layer ${fromLayer}`)
  if (n.heads && n.heads > 1) {
    const a = g.attention
    out.push(a && n.kind === 'split' ? `${n.heads} heads, d_k = ${a.dk}` : `${n.heads} heads`)
  }
  if (n.channelGroups) out.push(`${n.channelGroups} groups`)
  const split = nodeSplit(n)
  const p = splitText(split)
  if (p) out.push(p)
  return out
}

/** Which gate slice an edge leaves from (or enters), if any. The edge label may name it ("γ₁, β₁"). */
function gateIndex(gates: string[] | undefined, other: string, label?: string): number {
  if (!gates) return -1
  const named = label ? gates.findIndex((x) => label.startsWith(x)) : -1
  if (named >= 0) return named
  const letter = other === 'rn' || other === 'n' ? gates.find((x) => x === 'n' || x === 'h') : other
  return gates.findIndex((x) => x === letter)
}

/** Layered 3D layout of one graph: ranks along X, branches along Y. */
export function layoutGraph3D(g: InternalGraph): Layout3D {
  const vision = visionCells(g) ?? inceptionCells(g)
  // Stacked branches / pyramid levels need a taller pitch than the default so each label stays under its own block.
  const planned = vision ? { cells: vision, quiet: new Set<string>(), terse: true, scale: { spatial: 0.68, other: 0.68 }, ...(g.id === 'inception' ? { step: { x: 3.4, y: 3.2 } } : g.id === 'fpn' ? { step: { x: 3.4, y: 3.5 } } : {}) } : cellPlan(g)
  const shrink = (n: InternalNode) => (n.detail && planned?.scale ? planned.scale[n.shapes[0].length === 4 ? 'spatial' : 'other'] : 1)
  const parts = new Map(g.nodes.map((n) => [n.id, nodeParts(n, g).map((p) => scaled(p, shrink(n)))]))
  const size = new Map([...parts].map(([id, p]) => [id, boxOf(extent(p))]))
  const labelH = labelRoom(g)
  // Neighbours can put their labels on opposite sides, so a label only claims part of its width.
  const claim = hasMatrices(g) ? 0.95 : 0.65
  const measure = (n: InternalNode) => {
    const s = size.get(n.id)!
    const text = Math.max(visibleLength(n.label) * 8, ...labelLines(n, g).map((l) => l.length * 6.8))
    // Depth shows sideways too.
    return { w: Math.max((s.w + s.d * 0.3) * PX, text * claim), h: (s.h + labelH) * PX }
  }
  if (planned) return layoutCells(g, planned, measure, parts, size)
  // One left→right row, or two like lines of text when that shows the blocks clearly bigger.
  const [one, two] = [1, 2].map((bands) => layoutGraph(g, 'LR', bands, measure))
  const scale = (l: { width: number; height: number }) => Math.min(ASPECT / l.width, 1 / l.height)
  const flat = scale(two) > scale(one) * 1.1 ? two : one
  const streams = streamRows(g)
  if (streams.length > 1 && streamsAreChains(g, streams)) return layoutStreams(g, streams, measure, parts, size)

  const nodes = flat.nodes.map((b): Node3D => {
    const n = g.nodes.find((x) => x.id === b.id)!
    const s = size.get(b.id)!
    // 2D y goes down; the label room is under the block.
    return placeNode(n, g, parts.get(n.id)!, s, (b.x + b.w / 2) / PX, -(b.y / PX + s.h / 2))
  })
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const source = new Map(g.nodes.map((n) => [n.id, n]))

  const edges = flat.edges.map((e): Edge3D => {
    const a = byId.get(e.from)!
    const b = byId.get(e.to)!
    const port = (n: Node3D, y2d: number) => {
      const f = flat.nodes.find((q) => q.id === n.id)!
      const off = -(y2d - (f.y + f.h / 2)) / PX
      return n.y + Math.max(-n.h * 0.4, Math.min(n.h * 0.4, off))
    }
    const pts = e.points
    const from = source.get(e.from)!
    const slice = from.kind === 'split' ? gateIndex(from.gates, e.to, g.edges.find((x) => x.from === e.from && x.to === e.to)?.label) : -1
    const y0 = slice >= 0 ? a.parts[slice].y : port(a, pts[0].y)
    const start: V3 = [a.x + a.w / 2 + 0.08, y0, 0]
    // Arrive at the front edge: the camera looks from the right, a block hides the middle of its left side.
    const end: V3 = [b.x - b.w / 2 - 0.1, port(b, pts[pts.length - 1].y), b.d / 2]
    const mid = pts.slice(1, -1).map((p): V3 => [p.x / PX, -p.y / PX, 0])
    return { from: e.from, to: e.to, kind: e.kind, axis: 'x', points: [start, ...mid, end] }
  })

  return finish(g, nodes, edges)
}

const placeNode = (n: InternalNode, g: InternalGraph, parts: Part3D[], s: Box3D, x: number, y: number, terse = false): Node3D => ({
  id: n.id, key: n.id, label: n.label, lines: labelLines(n, g, terse), composite: !!n.detail,
  parts: parts.map((p) => moveTo(p, x, y, 0)), x, y, z: 0, w: s.w, h: s.h, d: s.d,
})

/**
 * Rows of a graph with several streams (nn.Transformer: source → memory, target → output). A new
 * input listed after computing steps starts a new row. One row = an ordinary graph.
 */
export function streamRows(g: InternalGraph): InternalNode[][] {
  const rows: InternalNode[][] = [[]]
  for (const n of g.nodes) {
    const row = rows[rows.length - 1]
    if (n.kind === 'input' && row.some((x) => x.kind !== 'input')) rows.push([n])
    else row.push(n)
  }
  return rows
}

/** In a row, an arrow that jumps over a block would look like it goes through it: such graphs use the general layout. */
function streamsAreChains(g: InternalGraph, rows: InternalNode[][]): boolean {
  return g.edges.every((e) =>
    rows.every((r) => {
      const [i, j] = [e.from, e.to].map((id) => r.findIndex((n) => n.id === id))
      return i < 0 || j < 0 || j === i + 1
    }),
  )
}

const ARC_STEPS = 28

/** A bridge from the top of `a` to the top of `b` (or bottom to bottom), clear of what lies between. */
function arc(a: Node3D, b: Node3D, between: Node3D[], over: boolean): V3[] {
  const s = over ? 1 : -1
  // Below a block comes its label: stay under it.
  const edge = (n: Node3D) => n.y + (s * n.h) / 2 + (over ? 0.08 : -1.1)
  const [y0, y1] = [edge(a), edge(b)]
  const peak = s * Math.max(...between.map((n) => s * edge(n)), s * y0, s * y1) + s * 0.9
  return Array.from({ length: ARC_STEPS + 1 }, (_, i): V3 => {
    const t = i / ARC_STEPS
    const base = y0 + (y1 - y0) * t
    return [a.x + (b.x - a.x) * t, base + (peak - base) * (1 - Math.abs(2 * t - 1) ** 3), 0]
  })
}

/** From the right side of `a` to the left side of `b`, slightly raised. */
function bridge(a: Node3D, b: Node3D): V3[] {
  const [x0, x1] = [a.x + a.w / 2 + 0.08, b.x - b.w / 2 - 0.1]
  const rise = Math.min(1, (x1 - x0) * 0.12)
  return Array.from({ length: ARC_STEPS + 1 }, (_, i): V3 => {
    const t = i / ARC_STEPS
    return [x0 + (x1 - x0) * t, a.y + (b.y - a.y) * t + 4 * rise * t * (1 - t), (b.d / 2) * t]
  })
}

/** Blocks at the cells of a hand-made plan. Arrows never cross a block of their own row: they arch over it. */
function layoutCells(g: InternalGraph, plan: CellPlan, measure: (n: InternalNode) => { w: number; h: number }, parts: Map<string, Part3D[]>, size: Map<string, Box3D>): Layout3D {
  const cols = [...new Set([...plan.cells.values()].map(([c]) => c))].sort((a, b) => a - b)
  const xOf = new Map<number, number>()
  let cursor = 0
  for (const c of cols) {
    const w = Math.max(...g.nodes.filter((n) => plan.cells.get(n.id)![0] === c).map((n) => measure(n).w / PX))
    xOf.set(c, plan.step ? c * plan.step.x : cursor + w / 2)
    cursor += w + 1.1
  }
  const pitch = plan.step?.y ?? Math.max(...[...size.values()].map((s) => s.h)) + labelRoom(g) * 0.8
  const nodes = g.nodes.map((n) => {
    const [c, r] = plan.cells.get(n.id)!
    return placeNode(n, g, parts.get(n.id)!, size.get(n.id)!, xOf.get(c)!, -r * pitch, plan.terse)
  })
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const bottom = Math.max(...[...plan.cells.values()].map(([, r]) => r))
  const edges = g.edges.map((e): Edge3D => {
    const [a, b] = [byId.get(e.from)!, byId.get(e.to)!]
    const [[ca, ra], [cb, rb]] = [plan.cells.get(e.from)!, plan.cells.get(e.to)!]
    const common = { from: e.from, to: e.to, kind: e.kind ?? 'data', quiet: plan.quiet.has(e.from) }
    const between = ra === rb ? nodes.filter((n) => plan.cells.get(n.id)![1] === ra && n.x > a.x && n.x < b.x) : []
    if (between.length) return { ...common, axis: 'free', points: arc(a, b, between, ra === 0 || ra !== bottom) }
    // Across the open U: a low bridge, above the labels of the next level.
    if (e.kind === 'residual' && ra === rb) return { ...common, axis: 'free', points: bridge(a, b) }
    if (cb > ca) return { ...common, axis: 'x', points: [[a.x + a.w / 2 + 0.08, a.y, 0], [b.x - b.w / 2 - 0.1, b.y, b.d / 2]] }
    const s = rb > ra ? -1 : 1
    return { ...common, axis: 'y', points: [[a.x, a.y + s * (a.h / 2 + 0.08), a.d / 2], [b.x, b.y - s * (b.h / 2 + 0.1), 0]] }
  })
  return finish(g, nodes, edges)
}

/** Each stream left→right on its own level, in shared columns; edges between streams go down. */
function layoutStreams(g: InternalGraph, rows: InternalNode[][], measure: (n: InternalNode) => { w: number; h: number }, parts: Map<string, Part3D[]>, size: Map<string, Box3D>): Layout3D {
  const nCols = Math.max(...rows.map((r) => r.length))
  const colW = Array.from({ length: nCols }, (_, c) => Math.max(...rows.map((r) => (r[c] ? measure(r[c]).w / PX : 0))))
  const nodes: Node3D[] = []
  let top = 0
  for (const row of rows) {
    const h = Math.max(...row.map((n) => size.get(n.id)!.h))
    let x = 0
    row.forEach((n, c) => {
      nodes.push(placeNode(n, g, parts.get(n.id)!, size.get(n.id)!, x + colW[c] / 2, top - h / 2))
      x += colW[c] + 1.3
    })
    top -= h + labelRoom(g) + 0.6
  }
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const edges = g.edges.map((e): Edge3D => {
    const a = byId.get(e.from)!
    const b = byId.get(e.to)!
    const same = rows.some((r) => r.some((n) => n.id === e.from) && r.some((n) => n.id === e.to))
    const points: V3[] = same
      ? [[a.x + a.w / 2 + 0.08, a.y, 0], [b.x - b.w / 2 - 0.1, b.y, b.d / 2]]
      : [[a.x, a.y - a.h / 2 - 0.08, a.d / 2], [b.x, b.y + b.h / 2 + 0.1, 0]]
    return { from: e.from, to: e.to, kind: e.kind ?? 'data', axis: same ? 'x' : 'y', points }
  })
  return finish(g, nodes, edges)
}

/** Copies behind the diagram, free texts and bounds. */
function finish(g: InternalGraph, nodes: Node3D[], edges: Edge3D[]): Layout3D {
  const depth = Math.max(...nodes.map((n) => n.d))
  const ghosts = Array.from({ length: Math.min(g.repeat - 1, MAX_GHOSTS) }, (_, k) =>
    nodes.map(({ x, y, w, h, d }): Box3D => ({ x, y, z: -(k + 1) * (depth + 0.9), w, h, d })),
  )
  // A block that repeats inside (Encoder × N): its copies peek out behind it.
  for (const n of nodes) {
    const copies = Math.min((g.nodes.find((x) => x.id === n.id)?.detail?.repeat ?? 1) - 1, MAX_GHOSTS)
    for (let k = 1; k <= copies; k++) (ghosts[k - 1] ??= []).push({ ...n.parts[0], y: n.y + 0.22 * k, z: n.z - 0.8 * k })
  }
  const all = extent([...nodes, ...ghosts.flat()])
  const texts: Text3D[] = []
  if (g.repeat > 1) {
    const back = extent(ghosts[ghosts.length - 1])
    texts.push({ text: (g.repeatLabel ?? `× ${g.repeat}`).replace(/\s*\(.*\)$/, ''), at: [back.max[0], back.max[1] + 0.5, back.min[2]] })
  }
  g.edges.forEach((e) => {
    const edge = e.label ? edges.find((x) => x.from === e.from && x.to === e.to) : undefined
    // The legend already says what an orange arrow is; keep labels that add a number.
    if (!edge || e.label === 'skip') return
    const pts = edge.points
    const at = edge.axis === 'free' ? pts[pts.length >> 1] : ([0, 1, 2].map((i) => (pts[0][i] + pts[pts.length - 1][i]) / 2) as V3)
    texts.push({ text: e.label!, at })
  })
  for (const e of edges)
    for (const p of e.points) {
      all.min[1] = Math.min(all.min[1], p[1])
      all.max[1] = Math.max(all.max[1], p[1])
    }
  all.min[1] -= 1
  return { nodes, edges, ghosts, texts, min: all.min, max: all.max }
}

/* ---------------- Unrolled RNN grid ---------------- */

const CELL: V3 = [1.7, 1, 1.1]
const STEP = 3.5
const GAP_STEP = 2.2
/** Forward cells in front, backward cells behind. */
const DIR_Z = 1.75

/** Time along X, stacked layers along Y, directions along Z. */
export function layoutUnrolled3D(u: UnrolledRecurrent, maxSteps = 4): Layout3D {
  const D = u.directions
  const bi = D === 2
  const z = (d: number) => (bi ? (d === 0 ? DIR_Z : -DIR_Z) : 0)
  const steps: { t: number; x: number }[] = []
  const texts: Text3D[] = []
  let cursor = 0
  let gapX: number | null = null
  for (const c of stepColumns(u.seqLen, maxSteps)) {
    if (c.kind === 'gap') {
      gapX = cursor - STEP / 2 + GAP_STEP / 2
      cursor += GAP_STEP
    } else {
      steps.push({ t: c.t, x: cursor })
      cursor += STEP
    }
  }
  const first = steps[0]
  const last = steps[steps.length - 1]
  const levelH = bi ? 4.7 : 2.9
  const cellY = (l: number) => 2.5 + l * levelH
  const catY = (l: number) => cellY(l) + 2.35
  const N = u.batch
  const Hout = u.hiddenOut

  const nodes: Node3D[] = []
  const edges: Edge3D[] = []
  const at = new Map<string, Node3D>()
  const add = (n: Omit<Node3D, 'composite' | keyof Box3D>) => {
    const node: Node3D = { ...n, composite: false, ...boxOf(extent(n.parts)) }
    nodes.push(node)
    at.set(n.id, node)
  }
  const up = (from: string, to: string, zFrom: number, zTo: number) => {
    const a = at.get(from)!
    const b = at.get(to)!
    edges.push({ from, to, kind: 'data', axis: 'y', points: [[a.x, a.y + a.h / 2 + 0.08, zFrom], [b.x, b.y - b.h / 2 - 0.1, zTo + CELL[2] / 2]] })
  }
  /** D·H_out: the forward half in front, the backward half behind, touching. */
  const joined = (x: number, y: number, w: number): Part3D[] =>
    Array.from({ length: D }, (_, d): Part3D => ({ x, y, z: bi ? (d === 0 ? 0.45 : -0.45) : 0, w, h: 0.55, d: 0.9, kind: d === 0 ? 'gate' : 'matmul' }))

  for (const s of steps)
    add({ id: `x${s.t}`, key: '', label: `x_${s.t}`, lines: [`(${N}, ${u.inputSize})`], parts: [{ x: s.x, y: 0, z: 0, w: 1.1, h: 0.55, d: 0.9, kind: 'input' }] })
  if (gapX !== null) texts.push({ text: '…', at: [gapX, 0, 0] })

  for (let l = 0; l < u.numLayers; l++) {
    const top = l === u.numLayers - 1
    for (let d = 0; d < D; d++) {
      const id = (t: number) => `l${l}${d ? 'b' : 'f'}t${t}`
      for (const s of steps) {
        // One label per row of cells, where the information enters it.
        const labelled = s === (d === 0 ? first : last)
        add({
          id: id(s.t), key: `layer:${l}`,
          label: labelled ? `layer ${l} ${d === 0 ? '→ forward' : '← backward'}` : null,
          lines: labelled ? [`h${u.cellState ? ', c' : ''}: (${N}, ${Hout})`] : [],
          parts: [{ x: s.x, y: cellY(l), z: z(d), w: CELL[0], h: CELL[1], d: CELL[2], kind: d === 0 ? 'gate' : 'matmul', face: d === 0 ? `${u.cell} →` : `← ${u.cell}` }],
        })
        if (l === 0) up(`x${s.t}`, id(s.t), 0, z(d))
        else if (bi) up(`cat${l - 1}t${s.t}`, id(s.t), 0, z(d))
        else up(`l${l - 1}ft${s.t}`, id(s.t), 0, 0)
      }
      for (let i = 0; i + 1 < steps.length; i++) {
        const [p, q] = d === 0 ? [steps[i], steps[i + 1]] : [steps[i + 1], steps[i]]
        const s = Math.sign(q.x - p.x)
        edges.push({
          from: id(p.t), to: id(q.t), kind: 'time', axis: 'x',
          points: [[p.x + s * (CELL[0] / 2 + 0.06), cellY(l), z(d)], [q.x - s * (CELL[0] / 2 + 0.08), cellY(l), z(d) + (d === 0 ? CELL[2] / 2 : 0)]],
        })
      }
      if (gapX !== null) texts.push({ text: '…', at: [gapX, cellY(l) + 0.45, z(d)] })
    }
    if (bi && (!top || u.returnSequences))
      for (const s of steps) {
        const isOut = top
        add({
          id: isOut ? `y${s.t}` : `cat${l}t${s.t}`, key: '', label: isOut ? `y_${s.t} = concat` : 'concat',
          lines: [`(${N}, ${2 * Hout})`], parts: joined(s.x, catY(l), 1.3),
        })
        for (let d = 0; d < D; d++) up(`l${l}${d ? 'b' : 'f'}t${s.t}`, isOut ? `y${s.t}` : `cat${l}t${s.t}`, z(d), d === 0 ? 0.45 : -0.45)
      }
  }

  const topL = u.numLayers - 1
  if (!bi && u.returnSequences)
    for (const s of steps) {
      add({ id: `y${s.t}`, key: '', label: `y_${s.t}`, lines: [`(${N}, ${Hout})`], parts: joined(s.x, cellY(topL) + 2.3, 1.3) })
      up(`l${topL}ft${s.t}`, `y${s.t}`, 0, 0)
    }
  if (!u.returnSequences) {
    const x = bi ? (first.x + last.x) / 2 : last.x
    add({ id: 'y', key: '', label: bi ? 'y = [→h_L ; ←h_1]' : 'y = h_L', lines: [`(${N}, ${D * Hout})`], parts: joined(x, cellY(topL) + (bi ? 2.7 : 2.3), bi ? 2 : 1.3) })
    up(`l${topL}ft${last.t}`, 'y', z(0), bi ? 0.45 : 0)
    if (bi) up(`l${topL}bt${first.t}`, 'y', z(1), -0.45)
  }

  const all = extent(nodes)
  all.min[1] -= 1
  return { nodes, edges, ghosts: [], texts, min: all.min, max: all.max }
}
