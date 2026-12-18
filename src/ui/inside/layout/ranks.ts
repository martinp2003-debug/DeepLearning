import type { InternalGraph } from '@/engine'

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
