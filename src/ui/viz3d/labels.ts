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

interface Slot {
  top: number
  side: 'below' | 'above'
  row: number
  dx: number
}

/** Slots of a label, in order of preference. */
function slotsOf(it: LabelInput, diagram: boolean): Slot[] {
  const step = it.h + PAD
  const slot = (side: Slot['side'], row: number, dx = 0): Slot => ({
    top: side === 'below' ? it.below.y + GAP + row * step : it.above.y - GAP - it.h - row * step, side, row, dx,
  })
  const out: Slot[] = []
  if (diagram) {
    for (const dx of [0, 0.15, -0.15, 0.3, -0.3, 0.42, -0.42]) out.push(slot('below', 0, dx * it.w), slot('above', 0, dx * it.w))
    // Half rows: a label only moves as far as it has to.
    for (let row = 0.5; row <= MAX_ROWS; row += 0.5) for (const dx of [0, -0.4, 0.4]) out.push(slot('below', row, dx * it.w), slot('above', row, dx * it.w))
  } else {
    // The ground under the network is empty: prefer staggering downwards over covering blocks.
    for (let row = 0; row <= MAX_ROWS; row++) out.push(slot('below', row))
    for (let row = 0; row <= MAX_ROWS; row++) out.push(slot('above', row))
    // Dense networks: sideways, under the neighbouring blocks, when every row at this x is taken.
    for (let row = 0; row <= MAX_ROWS; row++) for (const dx of [0.55, -0.55, 1.1, -1.1]) out.push(slot('below', row, dx * it.w))
    for (let row = 0; row <= 2; row++) for (const dx of [0.55, -0.55, 1.1, -1.1]) out.push(slot('above', row, dx * it.w))
  }
  return out
}

export interface LabelRoom {
  /** Screen areas of the blocks: kept clear when a free slot exists. */
  avoid: Rect[]
  /** Visible area: labels stay inside when a free slot exists. */
  area: Rect
}

export interface LabelLimits {
  /** Screen rectangles that must stay uncovered (floating card, buttons): never overlapped when a free slot exists. */
  obstacles?: Rect[]
  /** Visible area (viewport): labels stay inside, and are pulled back in when no slot fits. */
  area?: Rect
}

/**
 * Without `room`, labels stagger below their block first (the ground under a network is empty).
 * With `room` (blocks on several levels), the slots closest to the block are tried first.
 */
export function placeLabels(items: LabelInput[], room?: LabelRoom, limits: LabelLimits = {}): LabelPlacement[] {
  const area = room?.area ?? limits.area
  const obstacles = limits.obstacles ?? []
  const out: LabelPlacement[] = new Array(items.length)
  const placed: Rect[] = []
  const rectOf = (it: LabelInput, c: Slot): Rect => {
    const x = (c.side === 'below' ? it.below.x : it.above.x) + c.dx - it.w / 2
    return { l: x - PAD, r: x + it.w + PAD, t: c.top, b: c.top + it.h }
  }
  const clear = (r: Rect) =>
    (!area || (r.l >= area.l && r.r <= area.r && r.t >= area.t && r.b <= area.b)) &&
    !obstacles.some((q) => overlaps(r, q)) &&
    !(room && room.avoid.some((q) => overlaps(r, q)))
  const slots = items.map((it) => slotsOf(it, !!room))
  // With room: the label with the fewest clear slots next to its block chooses first, so that a
  // label with many options never pushes it towards another block.
  const options = items.map((it, i) => (room ? slots[i].filter((c) => c.row === 0 && clear(rectOf(it, c))).length : 0))
  // Stable order: priority first, then the network order (left to right).
  const order = items.map((_, i) => i).sort((a, b) => items[b].prio - items[a].prio || options[a] - options[b] || a - b)

  for (const i of order) {
    const it = items[i]
    const free = slots[i].filter((c) => !placed.some((q) => overlaps(rectOf(it, c), q)))
    const chosen = free.find((c) => clear(rectOf(it, c))) ?? free.find((c) => !obstacles.some((q) => overlaps(rectOf(it, c), q))) ?? free[0] ?? slots[i][0]
    let rect = rectOf(it, chosen)
    // No slot fits the viewport: pull the label back inside rather than clip it.
    if (area) {
      const dx = rect.l < area.l ? area.l - rect.l : rect.r > area.r ? area.r - rect.r : 0
      const dy = rect.t < area.t ? area.t - rect.t : rect.b > area.b ? area.b - rect.b : 0
      if (dx || dy) rect = { l: rect.l + dx, r: rect.r + dx, t: rect.t + dy, b: rect.b + dy }
    }
    placed.push(rect)

    const anchor = chosen.side === 'below' ? it.below : it.above
    const x = rect.l + PAD
    out[i] = {
      x,
      y: rect.t,
      leader:
        chosen.row === 0 && rect.t === chosen.top && x === rectOf(it, chosen).l + PAD
          ? null
          : { from: { x: anchor.x, y: anchor.y }, to: { x: x + it.w / 2, y: chosen.side === 'below' ? rect.t : rect.t + it.h } },
    }
  }
  return out
}
