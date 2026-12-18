/**
 * Pure layout of the inside-view diagrams (no React, no DOM: unit-tested).
 *
 * layoutGraph: layered left→right layout of an InternalGraph (a DAG).
 *   1. rank = longest path from the sources; a source with no predecessor sits just before its
 *      first consumer (so c_{t-1} or the decoder memory appear where they are used).
 *   2. order inside a rank by the barycenter of the predecessors (sources first).
 *   3. y: each node aims at the mean y of its predecessors, then overlaps are pushed apart.
 *   4. edges leave the right side and enter the left side, ports spread by the other end's y;
 *      an edge that skips ranks and would cross a box detours through a lane above or below.
 *
 * layoutUnrolled: a grid for RNNs, time steps as columns, layers × directions as rows.
 */
import { nodeSplit } from './paramSplit'
import { visibleLength } from './text'
import { fmt, type InternalGraph, type InternalNode, type UnrolledRecurrent } from '@/engine'

export interface Pt {
  x: number
  y: number
}

export interface NodeBox {
  id: string
  rank: number
  x: number
  y: number
  w: number
  h: number
}

export interface EdgeRoute {
  from: string
  to: string
  kind: 'data' | 'residual' | 'state'
  /** Polyline; draw each segment as a cubic with horizontal tangents. */
  points: Pt[]
  /** Override the graph direction for this route. */
  vertical?: boolean
  labelAt?: Pt
}

export interface GraphLayout {
  dir: 'LR' | 'TB'
  nodes: NodeBox[]
  edges: EdgeRoute[]
  width: number
  height: number
  compact?: boolean
}

export const PAD = 24
const RANK_GAP = 52
const ROW_GAP = 22
const BAND_GAP = 64
const LABEL_CH = 8.2 // handwritten 15px
const MONO_CH = 6.9 // monospace 11.5px
export const SLICE_OFFSET = 5

/** "(32, 64)", or "4 × (32, 64)" when a node outputs several equal tensors. */
export function shapesText(shapes: number[][]): string {
  const strs = shapes.map((s) => `(${s.join(', ')})`)
  if (strs.length > 1 && strs.every((s) => s === strs[0])) return `${strs.length} × ${strs[0]}`
  return strs.join(' ')
}

/** "θ 33 024" when the node owns parameters (detail graphs included); buffers / frozen weights are named apart. */
export function paramText(node: InternalNode): string | null {
  const s = nodeSplit(node)
  if (s.trainable + s.frozen + s.buffers === 0) return null
  const parts = [s.trainable > 0 ? `θ ${fmt(s.trainable)}` : null, s.frozen > 0 ? `${s.trainable > 0 ? '+ ' : 'θ '}${fmt(s.frozen)} frozen` : null, s.buffers > 0 ? `${s.trainable + s.frozen > 0 ? '+ ' : ''}${fmt(s.buffers)} buf` : null]
  return parts.filter(Boolean).join(' ')
}

/** "from layer 0" caption on a stacked recurrent layer's input node. */
export function inputSourceText(node: InternalNode): string | null {
  const m = node.id === 'x' ? /^h_t\^\((\d+)\)$/.exec(node.label) : null
  return m ? `from layer ${m[1]}` : null
}

export function measureNode(node: InternalNode): { w: number; h: number } {
  const pt = paramText(node)
  const src = inputSourceText(node)
  const text = Math.max(visibleLength(node.label) * LABEL_CH, shapesText(node.shapes).length * MONO_CH, (pt?.length ?? 0) * MONO_CH, (src?.length ?? 0) * MONO_CH)
  const slices = (node.heads ?? node.channelGroups ?? 1) > 1 ? 2 * SLICE_OFFSET : 0
  const w = Math.round(Math.max(node.kind === 'block' ? 150 : 104, text + 26)) + slices
  const h = 50 + (pt || src || slices ? 16 : 0) + (node.kind === 'block' ? 6 : 0) + slices + (node.spatial ? 44 : 0)
  return { w, h }
}

/** Longest-path ranks; sources without predecessors are pulled next to their first consumer. */
export function computeRanks(g: InternalGraph): Map<string, number> {
  const preds = new Map<string, string[]>(g.nodes.map((n) => [n.id, []]))
  const succs = new Map<string, string[]>(g.nodes.map((n) => [n.id, []]))
  for (const e of g.edges) {
    if (!preds.has(e.to) || !succs.has(e.from)) continue
    preds.get(e.to)!.push(e.from)
    succs.get(e.from)!.push(e.to)
  }
  const indeg = new Map(g.nodes.map((n) => [n.id, preds.get(n.id)!.length]))
  const rank = new Map<string, number>()
  const queue = g.nodes.filter((n) => indeg.get(n.id) === 0).map((n) => n.id)
  queue.forEach((id) => rank.set(id, 0))
  while (queue.length) {
    const id = queue.shift()!
    for (const s of succs.get(id)!) {
      rank.set(s, Math.max(rank.get(s) ?? 0, rank.get(id)! + 1))
      indeg.set(s, indeg.get(s)! - 1)
      if (indeg.get(s) === 0) queue.push(s)
    }
  }
  // Cycles (should not happen): put the leftovers after everything else.
  const max = Math.max(0, ...rank.values())
  for (const n of g.nodes) if (!rank.has(n.id)) rank.set(n.id, max + 1)
  for (const n of g.nodes) {
    if (preds.get(n.id)!.length > 0) continue
    const s = succs.get(n.id)!
    if (s.length) rank.set(n.id, Math.max(0, Math.min(...s.map((x) => rank.get(x)!)) - 1))
  }
  return rank
}

export type Dir = 'LR' | 'TB'

/** A box in rank space: u along the ranks (main axis), v across them. */
interface RBox {
  id: string
  rank: number
  u: number
  v: number
  mu: number
  mv: number
}

/**
 * Layered layout. `dir` LR: ranks are columns, flow left→right; TB: ranks are rows, flow top→bottom.
 * `measure` gives the size of each box (the 3D view passes the projected size of its blocks).
 * Everything is computed in rank space (u = main axis, v = cross axis) and mapped at the end.
 */
export function layoutGraph(g: InternalGraph, dir: Dir = 'LR', bands = 1, measure = measureNode): GraphLayout {
  const lr = dir === 'LR'
  const rankGap = lr ? RANK_GAP : 40
  const rowGap = lr ? ROW_GAP : 26
  const rank = computeRanks(g)
  const size = new Map(
    g.nodes.map((n) => {
      const s = measure(n)
      return [n.id, { mu: lr ? s.w : s.h, mv: lr ? s.h : s.w }]
    }),
  )
  const order = new Map(g.nodes.map((n, i) => [n.id, i]))
  const preds = new Map<string, string[]>(g.nodes.map((n) => [n.id, []]))
  for (const e of g.edges) preds.get(e.to)?.push(e.from)

  const nRanks = Math.max(0, ...rank.values()) + 1
  const columns: string[][] = Array.from({ length: nRanks }, () => [])
  for (const n of g.nodes) columns[rank.get(n.id)!].push(n.id)

  // Long LR chains wrap into `bands` rows of ranks, read like lines of text.
  const bandIdx = bandSplit(g, rank, nRanks, bands)
  const bandOf = (r: number) => bandIdx[r]
  const nBands = bandIdx[nRanks - 1] + 1

  // u per rank (restarts at each band)
  const colU = columns.map((c) => Math.max(0, ...c.map((id) => size.get(id)!.mu)))
  const colStart: number[] = []
  let u = PAD
  colU.forEach((w, r) => {
    if (r > 0 && bandOf(r) !== bandOf(r - 1)) u = PAD
    colStart.push(u)
    u += w + rankGap
  })

  // v: aim at the predecessors' mean centre, keep the barycenter order, push apart overlaps.
  const cv = new Map<string, number>()
  for (let r = 0; r < nRanks; r++) {
    const col = columns[r]
    const target = (id: string): number | null => {
      const ps = preds.get(id)!.filter((p) => cv.has(p) && bandOf(rank.get(p)!) === bandOf(r))
      return ps.length ? ps.reduce((a, p) => a + cv.get(p)!, 0) / ps.length : null
    }
    col.sort((a, b) => {
      const ta = target(a)
      const tb = target(b)
      if (ta === null || tb === null) return ta === tb ? order.get(a)! - order.get(b)! : ta === null ? -1 : 1
      return ta - tb || order.get(a)! - order.get(b)!
    })
    const total = col.reduce((a, id) => a + size.get(id)!.mv, 0) + rowGap * (col.length - 1)
    let v = -total / 2
    const want = col.map((id) => {
      const m = size.get(id)!.mv
      const stacked = v + m / 2
      v += m + rowGap
      return target(id) ?? stacked
    })
    const placed: number[] = []
    col.forEach((id, i) => {
      let c = want[i]
      if (i > 0) c = Math.max(c, placed[i - 1] + size.get(col[i - 1])!.mv / 2 + rowGap + size.get(id)!.mv / 2)
      placed.push(c)
    })
    // Recentre the column on the mean of its wishes (keeps chains straight, spreads fans evenly).
    const shift = want.reduce((a, x) => a + x, 0) / want.length - placed.reduce((a, x) => a + x, 0) / placed.length
    col.forEach((id, i) => cv.set(id, placed[i] + shift))
  }

  const boxes = new Map<string, RBox>()
  for (const n of g.nodes) {
    const s = size.get(n.id)!
    const r = rank.get(n.id)!
    boxes.set(n.id, { id: n.id, rank: r, u: colStart[r] + (colU[r] - s.mu) / 2, v: cv.get(n.id)! - s.mv / 2, mu: s.mu, mv: s.mv })
  }

  // Stack the bands below each other.
  if (nBands > 1) {
    let top = 0
    for (let bi = 0; bi < nBands; bi++) {
      const inBand = [...boxes.values()].filter((b) => bandOf(b.rank) === bi)
      const lo = Math.min(...inBand.map((b) => b.v))
      const hi = Math.max(...inBand.map((b) => b.v + b.mv))
      const shift = bi === 0 ? 0 : top - lo
      inBand.forEach((b) => (b.v += shift))
      top = hi + shift + BAND_GAP
    }
  }

  // Ports: spread the edges of one side of a node by the position of the node at the other end.
  const outs = new Map<string, number[]>()
  const ins = new Map<string, number[]>()
  g.edges.forEach((e, i) => {
    if (!boxes.has(e.from) || !boxes.has(e.to)) return
    if (!outs.has(e.from)) outs.set(e.from, [])
    if (!ins.has(e.to)) ins.set(e.to, [])
    outs.get(e.from)!.push(i)
    ins.get(e.to)!.push(i)
  })
  const centerV = (id: string) => boxes.get(id)!.v + boxes.get(id)!.mv / 2
  const portV = (id: string, list: number[], edgeIdx: number, other: (i: number) => string) => {
    const sorted = [...list].sort((a, b) => centerV(other(a)) - centerV(other(b)) || a - b)
    const k = sorted.indexOf(edgeIdx)
    const b = boxes.get(id)!
    if (sorted.length === 1) return b.v + b.mv / 2
    const span = Math.min(b.mv * 0.6, (lr ? 12 : 24) * (sorted.length - 1))
    return b.v + b.mv / 2 - span / 2 + (span * k) / (sorted.length - 1)
  }

  let laneBefore = 0
  let laneAfter = 0
  let crossBand = 0
  const routes: { e: InternalGraph['edges'][number]; pts: Pt[] }[] = []
  g.edges.forEach((e, i) => {
    const a = boxes.get(e.from)
    const b = boxes.get(e.to)
    if (!a || !b) return
    // Points in rank space: x = u, y = v.
    const p0 = { x: a.u + a.mu, y: portV(e.from, outs.get(e.from)!, i, (j) => g.edges[j].to) }
    const p1 = { x: b.u, y: portV(e.to, ins.get(e.to)!, i, (j) => g.edges[j].from) }
    const between = [...boxes.values()].filter((n) => n.rank > a.rank && n.rank < b.rank)
    let pts: Pt[] = [p0, p1]
    if (bandOf(a.rank) !== bandOf(b.rank)) {
      // Down the rank gap after the source, back left in the gap between bands, down into the target.
      const k = crossBand++
      const bandBottom = Math.max(...[...boxes.values()].filter((n) => bandOf(n.rank) === bandOf(b.rank) - 1).map((n) => n.v + n.mv))
      const lane = bandBottom + BAND_GAP / 2 - 6 + 8 * k
      const xa = p0.x + 12 + 7 * k
      const xb = p1.x - 12 - 7 * k
      pts = [p0, { x: xa, y: p0.y }, { x: xa, y: lane }, { x: xb, y: lane }, { x: xb, y: p1.y }, p1]
    } else if (between.some((n) => crosses(p0, p1, n))) {
      const lo = Math.min(...between.map((n) => n.v))
      const hi = Math.max(...between.map((n) => n.v + n.mv))
      const mid = (p0.y + p1.y) / 2
      const lane = mid - lo <= hi - mid ? lo - 18 - 12 * laneBefore++ : hi + 18 + 12 * laneAfter++
      const lead = Math.min(40, rankGap * 0.7)
      pts = [p0, { x: p0.x + lead, y: lane }, { x: p1.x - lead, y: lane }, p1]
    }
    routes.push({ e, pts })
  })

  // Normalize the cross axis so everything (lanes included) starts at PAD.
  const vs = [...[...boxes.values()].flatMap((n) => [n.v, n.v + n.mv]), ...routes.flatMap((r) => r.pts.map((p) => p.y))]
  const minV = Math.min(...vs)
  const dv = PAD + 10 - minV
  const crossExtent = Math.max(...vs) + dv + PAD + 10
  const mainExtent = Math.max(...[...boxes.values()].map((n) => n.u + n.mu)) + PAD
  const toXY = (p: Pt): Pt => (lr ? { x: p.x, y: p.y + dv } : { x: p.y + dv, y: p.x })
  const nodes: NodeBox[] = g.nodes.map((n) => {
    const b = boxes.get(n.id)!
    const v = b.v + dv
    return lr ? { id: n.id, rank: b.rank, x: b.u, y: v, w: b.mu, h: b.mv } : { id: n.id, rank: b.rank, x: v, y: b.u, w: b.mv, h: b.mu }
  })
  const edges: EdgeRoute[] = routes.map(({ e, pts }) => ({ from: e.from, to: e.to, kind: e.kind ?? 'data', points: pts.map(toXY) }))
  return { dir, nodes, edges, width: lr ? mainExtent : crossExtent, height: lr ? crossExtent : mainExtent }
}

/**
 * Band index per rank. Each cut goes after rank r where the fewest edges cross (ties: nearest to
 * the even split), so a wrapped chain usually breaks after a residual add, not inside a branch.
 */
export function bandSplit(g: InternalGraph, rank: Map<string, number>, nRanks: number, bands: number): number[] {
  const B = Math.max(1, Math.min(bands, nRanks))
  const crossing = (r: number) => g.edges.filter((e) => (rank.get(e.from) ?? 0) <= r && (rank.get(e.to) ?? 0) > r).length
  const cuts: number[] = []
  for (let k = 1; k < B; k++) {
    const ideal = (k * nRanks) / B - 1
    let best = -1
    let bestScore = Infinity
    for (let r = Math.max(0, Math.floor(ideal) - 2); r <= Math.min(nRanks - 2, Math.ceil(ideal) + 2); r++) {
      if (cuts.length && r <= cuts[cuts.length - 1]) continue
      const score = crossing(r) * 10 + Math.abs(r - ideal)
      if (score < bestScore) {
        bestScore = score
        best = r
      }
    }
    if (best >= 0) cuts.push(best)
  }
  return Array.from({ length: nRanks }, (_, r) => cuts.filter((c) => r > c).length)
}

/** Does the straight segment p0→p1 (rank space) pass through box n (with a small margin)? */
function crosses(p0: Pt, p1: Pt, n: RBox): boolean {
  const m = 6
  const x0 = n.u - m
  const x1 = n.u + n.mu + m
  if (p1.x === p0.x) return false
  const yAt = (x: number) => p0.y + ((p1.y - p0.y) * (x - p0.x)) / (p1.x - p0.x)
  const ya = yAt(Math.max(x0, p0.x))
  const yb = yAt(Math.min(x1, p1.x))
  return Math.max(ya, yb) >= n.v - m && Math.min(ya, yb) <= n.v + n.mv + m
}

/** Fit scale of a layout in a w×h box (clamped), used to pick LR or TB. */
export function fitScale(l: { width: number; height: number }, w: number, h: number, min = 0.5, max = 1.5): number {
  return Math.max(min, Math.min(max, w / l.width, h / l.height))
}

/** The orientation that shows the graph biggest in a w×h box (LR on ties). */
export function bestLayout(g: InternalGraph, w: number, h: number): GraphLayout {
  const fit = (l: GraphLayout) => Math.min(w / l.width, h / l.height, 1.5)
  // One left→right row reads best: keep it while it is legible (≥ 75 %). Otherwise try the others in
  // order of preference; a later one must be clearly (8 %) bigger to win.
  const lr = layoutGraph(g, 'LR')
  if (fit(lr) >= 0.75) return lr
  let best = lr
  for (const c of [layoutGraph(g, 'TB'), layoutGraph(g, 'LR', 2), layoutGraph(g, 'LR', 3)]) if (fit(c) > fit(best) * 1.08) best = c
  return best
}

/* ---------------- Unrolled RNN grid ---------------- */

export type StepCol = { kind: 'step'; t: number } | { kind: 'gap' }

export interface UCell {
  id: string
  layer: number
  dir: 'forward' | 'backward'
  t: number
  x: number
  y: number
  w: number
  h: number
}

export interface UBox {
  id: string
  label: string
  shape: string
  x: number
  y: number
  w: number
  h: number
  kind: 'input' | 'concat' | 'output'
}

export interface UArrow {
  from: Pt
  to: Pt
  kind: 'time' | 'up' | 'gap'
  label?: string
}

export interface UnrolledLayout {
  columns: { col: StepCol; x: number }[]
  cells: UCell[]
  boxes: UBox[]
  arrows: UArrow[]
  /** Row captions on the left: "layer 0 →", "layer 0 ←". */
  rows: { label: string; y: number }[]
  /** h₀ (and c₀) entry labels. */
  starts: { x: number; y: number; label: string; anchor: 'start' | 'end' }[]
  gaps: { x: number; y: number }[]
  width: number
  height: number
}

/** Columns shown: every step when L ≤ maxSteps, else the first maxSteps−1 steps, "…", and L. */
export function stepColumns(L: number, maxSteps = 4): StepCol[] {
  if (L <= maxSteps) return Array.from({ length: L }, (_, i) => ({ kind: 'step' as const, t: i + 1 }))
  const first = Array.from({ length: maxSteps - 1 }, (_, i) => ({ kind: 'step' as const, t: i + 1 }))
  return [...first, { kind: 'gap' }, { kind: 'step', t: L }]
}

export function layoutUnrolled(u: UnrolledRecurrent, maxSteps = 4): UnrolledLayout {
  const CELL_W = 112
  const CELL_H = 40
  const COL_W = 168
  const GAP_W = 70
  const ROW = 64
  const LEFT = 120
  const BOX_W = 132
  const BOX_H = 40
  const cols = stepColumns(u.seqLen, maxSteps)
  const D = u.directions
  const Hd = u.hiddenOut
  const N = u.batch

  /** Bidirectional: forward cells shift left, backward cells right; vertical arrows use the free lane. */
  const stagger = (d: 0 | 1) => (D === 2 ? (d === 0 ? -26 : 26) : 0)
  const lane = (d: 0 | 1) => (D === 2 ? (d === 0 ? -56 : 56) : 0)
  const columns: UnrolledLayout['columns'] = []
  let x = LEFT
  for (const c of cols) {
    const w = c.kind === 'gap' ? GAP_W : COL_W
    columns.push({ col: c, x: x + w / 2 })
    x += w
  }
  const width = x + 110
  const steps = columns.filter((c): c is { col: { kind: 'step'; t: number }; x: number } => c.col.kind === 'step')
  const gapX = columns.find((c) => c.col.kind === 'gap')?.x

  // Rows from top to bottom: output, then layers from the top layer down, then inputs.
  type Row = { kind: 'output' } | { kind: 'concat'; l: number } | { kind: 'cell'; l: number; d: 0 | 1 } | { kind: 'input' }
  const rowsDef: Row[] = [{ kind: 'output' }]
  for (let l = u.numLayers - 1; l >= 0; l--) {
    const last = l === u.numLayers - 1
    if (D === 2 && !(last && !u.returnSequences)) rowsDef.push({ kind: 'concat', l })
    if (D === 2) rowsDef.push({ kind: 'cell', l, d: 1 })
    rowsDef.push({ kind: 'cell', l, d: 0 })
  }
  rowsDef.push({ kind: 'input' })
  const rowY = new Map<string, number>()
  const key = (r: Row) => (r.kind === 'cell' ? `cell${r.l}.${r.d}` : r.kind === 'concat' ? `concat${r.l}` : r.kind)
  rowsDef.forEach((r, i) => rowY.set(key(r), 30 + i * ROW + BOX_H / 2))
  const height = 30 + rowsDef.length * ROW + 10

  const cells: UCell[] = []
  const boxes: UBox[] = []
  const arrows: UArrow[] = []
  const rows: UnrolledLayout['rows'] = []
  const starts: UnrolledLayout['starts'] = []
  const gaps: UnrolledLayout['gaps'] = []
  const cellAt = new Map<string, UCell>()
  const boxAt = new Map<string, UBox>()
  const arrow = (from: Pt, to: Pt, kind: UArrow['kind'], label?: string) => arrows.push(label ? { from, to, kind, label } : { from, to, kind })

  // Inputs
  const iy = rowY.get('input')!
  for (const s of steps) {
    const b: UBox = { id: `x${s.col.t}`, label: `x_${s.col.t}`, shape: `(${N}, ${u.inputSize})`, x: s.x - BOX_W / 2, y: iy - BOX_H / 2, w: BOX_W, h: BOX_H, kind: 'input' }
    boxes.push(b)
    boxAt.set(b.id, b)
  }
  if (gapX !== undefined) gaps.push({ x: gapX, y: iy })

  for (let l = 0; l < u.numLayers; l++) {
    const last = l === u.numLayers - 1
    for (let d = 0 as 0 | 1; d < D; d = (d + 1) as 0 | 1) {
      const y = rowY.get(`cell${l}.${d}`)!
      const dir = d === 0 ? 'forward' : 'backward'
      rows.push({ label: `layer ${l} ${d === 0 ? '→' : '←'}`, y })
      for (const s of steps) {
        const c: UCell = { id: `l${l}${d ? 'b' : 'f'}t${s.col.t}`, layer: l, dir, t: s.col.t, x: s.x + stagger(d) - CELL_W / 2, y: y - CELL_H / 2, w: CELL_W, h: CELL_H }
        cells.push(c)
        cellAt.set(`${l}.${d}.${s.col.t}`, c)
      }
      if (gapX !== undefined) gaps.push({ x: gapX, y })
      // Time arrows (forward →, backward ←), dashed through the gap.
      const st = u.cellState ? 'h, c' : 'h'
      for (let i = 0; i + 1 < steps.length; i++) {
        const a = cellAt.get(`${l}.${d}.${steps[i].col.t}`)!
        const b = cellAt.get(`${l}.${d}.${steps[i + 1].col.t}`)!
        const across = steps[i + 1].col.t - steps[i].col.t > 1
        if (d === 0) arrow({ x: a.x + a.w, y }, { x: b.x, y }, across ? 'gap' : 'time', i === 0 ? st : undefined)
        else arrow({ x: b.x, y }, { x: a.x + a.w, y }, across ? 'gap' : 'time', i === 0 ? st : undefined)
      }
      const first = cellAt.get(`${l}.${d}.${steps[0].col.t}`)!
      const lastC = cellAt.get(`${l}.${d}.${steps[steps.length - 1].col.t}`)!
      const s0 = u.cellState ? 'h₀, c₀ = 0' : 'h₀ = 0'
      if (d === 0) starts.push({ x: first.x - 8, y: y - 12, label: s0, anchor: 'end' })
      else starts.push({ x: lastC.x + lastC.w + 8, y: y - 12, label: s0, anchor: 'start' })

      // Inputs of this layer: x_t for layer 0, else the layer below (concat box or forward cell).
      for (const s of steps) {
        const c = cellAt.get(`${l}.${d}.${s.col.t}`)!
        const src = l === 0 ? boxAt.get(`x${s.col.t}`)! : D === 2 ? boxAt.get(`cat${l - 1}t${s.col.t}`)! : cellAt.get(`${l - 1}.0.${s.col.t}`)!
        const ax = s.x + lane(d)
        arrow({ x: ax, y: src.y }, { x: ax, y: c.y + c.h }, 'up')
      }
    }
    // Concat row (bidirectional): [→h_t ; ←h_t] = (N, 2·H_out)
    if (D === 2 && !(last && !u.returnSequences)) {
      const y = rowY.get(`concat${l}`)!
      for (const s of steps) {
        const b: UBox = { id: `cat${l}t${s.col.t}`, label: '⊕ concat', shape: `(${N}, ${2 * Hd})`, x: s.x - BOX_W / 2, y: y - BOX_H / 2, w: BOX_W, h: BOX_H, kind: 'concat' }
        boxes.push(b)
        boxAt.set(b.id, b)
        const f = cellAt.get(`${l}.0.${s.col.t}`)!
        const bw = cellAt.get(`${l}.1.${s.col.t}`)!
        // Rows are staggered, so each vertical arrow passes beside the other direction's cell.
        arrow({ x: s.x + lane(0), y: f.y }, { x: s.x + lane(0), y: b.y + b.h }, 'up')
        arrow({ x: s.x + lane(1), y: bw.y }, { x: s.x + lane(1), y: b.y + b.h }, 'up')
      }
      if (gapX !== undefined) gaps.push({ x: gapX, y })
    }
  }

  // Output row
  const oy = rowY.get('output')!
  const top = u.numLayers - 1
  if (u.returnSequences) {
    for (const s of steps) {
      const b: UBox = { id: `y${s.col.t}`, label: `y_${s.col.t}`, shape: `(${N}, ${D * Hd})`, x: s.x - BOX_W / 2, y: oy - BOX_H / 2, w: BOX_W, h: BOX_H, kind: 'output' }
      boxes.push(b)
      const src = D === 2 ? boxAt.get(`cat${top}t${s.col.t}`)! : cellAt.get(`${top}.0.${s.col.t}`)!
      arrow({ x: src.x + src.w / 2, y: src.y }, { x: b.x + b.w / 2, y: b.y + b.h }, 'up')
    }
    if (gapX !== undefined) gaps.push({ x: gapX, y: oy })
  } else {
    const lastS = steps[steps.length - 1]
    const f = cellAt.get(`${top}.0.${lastS.col.t}`)!
    if (D === 2) {
      // One wide box above the whole row: both final states rise straight into it.
      const x0 = steps[0].x + lane(1) - 40
      const x1 = lastS.x + lane(0) + 40
      const b: UBox = { id: 'y', label: 'y = [→h_L ; ←h_1]', shape: `(${N}, ${D * Hd})`, x: x0, y: oy - BOX_H / 2, w: x1 - x0, h: BOX_H, kind: 'output' }
      boxes.push(b)
      const bw = cellAt.get(`${top}.1.${steps[0].col.t}`)!
      arrow({ x: steps[0].x + lane(1), y: bw.y }, { x: steps[0].x + lane(1), y: b.y + b.h }, 'up', '←h_1')
      arrow({ x: lastS.x + lane(0), y: f.y }, { x: lastS.x + lane(0), y: b.y + b.h }, 'up', '→h_L')
    } else {
      const w = BOX_W + 40
      const b: UBox = { id: 'y', label: 'y = h_L', shape: `(${N}, ${D * Hd})`, x: lastS.x - w / 2, y: oy - BOX_H / 2, w, h: BOX_H, kind: 'output' }
      boxes.push(b)
      arrow({ x: f.x + f.w / 2, y: f.y }, { x: b.x + b.w / 2, y: b.y + b.h }, 'up')
    }
  }
  return { columns, cells, boxes, arrows, rows, starts, gaps, width, height }
}
