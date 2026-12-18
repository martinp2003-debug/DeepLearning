/**
 * Screen-space placement of the 3D view's HTML labels. Pure: no Three.js, no DOM.
 *
 * Every label stays visible. Each one tries a list of slots (right under its block, then
 * staggered rows further down, then above the block) and takes the first that overlaps
 * nothing already placed. A label moved away from its block gets a leader line back to it.
 */

export interface Point {
  x: number
  y: number
}

export interface LabelInput {
  /** Anchor under the block (label hangs below it). */
  below: Point
  /** Anchor over the block (label sits above it). */
  above: Point
  w: number
  h: number
  /** Higher priority is placed first and so keeps its preferred slot. */
  prio: number
}

export interface LabelPlacement {
  /** Top-left corner of the label. */
  x: number
  y: number
  /** Leader line from the anchor to the label's nearest edge, when the label is not next to its block. */
  leader: { from: Point; to: Point } | null
}

const GAP = 6
const PAD = 3
const MAX_ROWS = 4

export interface Rect {
  l: number
  r: number
  t: number
  b: number
}

const overlaps = (a: Rect, b: Rect) => a.l < b.r && a.r > b.l && a.t < b.b && a.b > b.t

/** `avoid`: areas (blocks) to keep clear when a free slot exists; labels never overlap each other for them. */
export function placeLabels(items: LabelInput[], avoid: Rect[] = []): LabelPlacement[] {
  const out: LabelPlacement[] = new Array(items.length)
  const placed: Rect[] = []
  // Stable order: priority first, then the network order (left to right).
  const order = items.map((_, i) => i).sort((a, b) => items[b].prio - items[a].prio || a - b)

  for (const i of order) {
    const it = items[i]
    const step = it.h + PAD
    const candidates: { top: number; side: 'below' | 'above'; row: number }[] = []
    // The ground under the network is empty: prefer staggering downwards over covering blocks.
    for (let row = 0; row <= MAX_ROWS; row++) candidates.push({ top: it.below.y + GAP + row * step, side: 'below', row })
    for (let row = 0; row <= 1; row++) candidates.push({ top: it.above.y - GAP - it.h - row * step, side: 'above', row })
    const rectAt = (c: (typeof candidates)[number]): Rect => {
      const x = (c.side === 'below' ? it.below.x : it.above.x) - it.w / 2
      return { l: x - PAD, r: x + it.w + PAD, t: c.top, b: c.top + it.h }
    }
    const free = candidates.filter((c) => !placed.some((q) => overlaps(rectAt(c), q)))
    const chosen = free.find((c) => !avoid.some((q) => overlaps(rectAt(c), q))) ?? free[0] ?? candidates[0]
    const rect = rectAt(chosen)
    placed.push(rect)

    const anchor = chosen.side === 'below' ? it.below : it.above
    const x = rect.l + PAD
    out[i] = {
      x,
      y: chosen.top,
      leader:
        chosen.row === 0
          ? null
          : { from: { x: anchor.x, y: anchor.y }, to: { x: x + it.w / 2, y: chosen.side === 'below' ? chosen.top : chosen.top + it.h } },
    }
  }
  return out
}
