import type { InternalGraph } from '@/engine'

export interface Pt {
  x: number
  y: number
}

/** A box in rank space: u along the ranks (main axis), v across them. */
export interface RBox {
  id: string
  rank: number
  u: number
  v: number
  mu: number
  mv: number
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

export function routeEdges(g: InternalGraph, boxes: Map<string, RBox>, bandOf: (rank: number) => number, lr: boolean, rankGap: number, bandGap: number) {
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
      const lane = bandBottom + bandGap / 2 - 6 + 8 * k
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
  return routes
}
