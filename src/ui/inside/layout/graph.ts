import { type Pt, type RBox, routeEdges } from './route'
import type { InternalGraph } from '@/engine'
import { measureNode } from './measure'
import { computeRanks, bandSplit } from './ranks'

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

export type Dir = 'LR' | 'TB'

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

  const routes = routeEdges(g, boxes, bandOf, lr, rankGap, BAND_GAP)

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
