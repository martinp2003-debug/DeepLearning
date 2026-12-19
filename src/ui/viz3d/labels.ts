/**
 * Screen-space placement of the 3D view's HTML labels. Pure: no Three.js, no DOM.
 *
 * Try nearby slots first, then use space beside occupied rectangles. Labels that
 * cannot fit are deferred until interaction gives them higher priority.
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
  /** The viewport has no room for this label. */
  hidden?: boolean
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
function slotsOf(it: LabelInput, diagram: boolean, spread: boolean): Slot[] {
  const step = it.h + PAD
  const slot = (side: Slot['side'], row: number, dx = 0): Slot => ({
    top: side === 'below' ? it.below.y + GAP + row * step : it.above.y - GAP - it.h - row * step, side, row, dx,
  })
  const out: Slot[] = []
  if (diagram) {
    for (const dx of [0, 0.15, -0.15, 0.3, -0.3, 0.42, -0.42]) out.push(slot('below', 0, dx * it.w), slot('above', 0, dx * it.w))
    // Half rows: a label only moves as far as it has to.
    for (let row = 0.5; row <= MAX_ROWS; row += 0.5) for (const dx of [0, -0.4, 0.4]) out.push(slot('below', row, dx * it.w), slot('above', row, dx * it.w))
  } else if (spread) {
    // The demo card leaves room to either side. Use nearby gaps before jumping over a lane.
    for (let row = 0; row <= MAX_ROWS; row += 0.5) {
      for (const dx of [0, -0.3, 0.3, -0.6, 0.6, -1, 1]) out.push(slot('below', row, dx * it.w), slot('above', row, dx * it.w))
    }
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
  /** Projected geometry, avoided when possible. */
  avoid?: Rect[]
  /** Visible area (viewport): every rendered label stays inside. */
  area?: Rect
  /** Search sideways early when a card takes part of the frame. */
  spread?: boolean
}

/**
 * Without `room`, labels stagger below their block first (the ground under a network is empty).
 * With `room` (blocks on several levels), the slots closest to the block are tried first.
 */
export function placeLabels(items: LabelInput[], room?: LabelRoom, limits: LabelLimits = {}): LabelPlacement[] {
  const area = room?.area ?? limits.area
  const obstacles = limits.obstacles ?? []
  const soft = room?.avoid ?? limits.avoid ?? []
  const out: LabelPlacement[] = new Array(items.length)
  const placed: Rect[] = []
  const rectOf = (it: LabelInput, c: Slot): Rect => {
    const x = (c.side === 'below' ? it.below.x : it.above.x) + c.dx - it.w / 2
    return { l: x - PAD, r: x + it.w + PAD, t: c.top, b: c.top + it.h }
  }
  const clear = (r: Rect) =>
    (!area || (r.l >= area.l && r.r <= area.r && r.t >= area.t && r.b <= area.b)) &&
    !obstacles.some((q) => overlaps(r, q)) &&
    !soft.some((q) => overlaps(r, q))
  const slots = items.map((it) => slotsOf(it, !!room, !!limits.spread))
  // With room: the label with the fewest clear slots next to its block chooses first, so that a
  // label with many options never pushes it towards another block.
  const options = items.map((it, i) => (room ? slots[i].filter((c) => c.row === 0 && clear(rectOf(it, c))).length : 0))
  // Stable order: priority first, then the network order (left to right).
  const order = items.map((_, i) => i).sort((a, b) => items[b].prio - items[a].prio || options[a] - options[b] || a - b)

  for (const i of order) {
    const it = items[i]
    const free = (rect: Rect, avoid: Rect[]) => !avoid.some((other) => overlaps(rect, other))
    const hard = [...placed, ...obstacles]
    const candidates = slots[i].map((slot) => ({ slot, rect: rectOf(it, slot) }))
    const fits = (rect: Rect) => !area || (rect.l >= area.l && rect.r <= area.r && rect.t >= area.t && rect.b <= area.b)
    const preferred = candidates.find(({ rect }) => fits(rect) && free(rect, hard) && free(rect, soft))
    const search = (avoid: Rect[]) => {
      if (!area) return undefined
      const { slot, rect } = candidates[0]
      const w = rect.r - rect.l
      const h = rect.b - rect.t
      const maxX = area.r - w
      const maxY = area.b - h
      if (maxX < area.l || maxY < area.t) return undefined
      const clamp = (n: number, min: number, max: number) => Math.min(max, Math.max(min, n))
      // Any open rectangle has a candidate next to an obstacle or the clipped anchor.
      const xs = [clamp(rect.l, area.l, maxX), area.l, maxX]
      const ys = [clamp(rect.t, area.t, maxY), area.t, maxY]
      for (const q of avoid) {
        xs.push(clamp(q.l - w, area.l, maxX), clamp(q.r, area.l, maxX))
        ys.push(clamp(q.t - h - 1, area.t, maxY), clamp(q.b + 1, area.t, maxY))
      }
      let best: Rect | undefined
      let distance = Infinity
      for (const y of new Set(ys)) {
        const touching = avoid.filter((q) => y < q.b && y + h > q.t)
        for (const x of new Set(xs)) {
          const cost = Math.abs(x - rect.l) + Math.abs(y - rect.t)
          if (cost >= distance || touching.some((q) => x < q.r && x + w > q.l)) continue
          best = { l: x, r: x + w, t: y, b: y + h }
          distance = cost
        }
      }
      return best && { slot, rect: best }
    }
    const placement = preferred ?? search([...hard, ...soft])
      ?? (soft.length ? candidates.find(({ rect }) => fits(rect) && free(rect, hard)) ?? search(hard) : undefined)
    if (!placement) {
      out[i] = { x: 0, y: 0, leader: null, hidden: true }
      continue
    }
    const { slot: chosen, rect } = placement

    placed.push(rect)

    const anchor = chosen.side === 'below' ? it.below : it.above
    const x = rect.l + PAD
    out[i] = {
      x,
      y: rect.t,
      leader:
        chosen.row === 0 && chosen.dx === 0 && rect.t === chosen.top && x === rectOf(it, chosen).l + PAD
          ? null
          : { from: { x: anchor.x, y: anchor.y }, to: { x: x + it.w / 2, y: chosen.side === 'below' ? rect.t : rect.t + it.h } },
    }
  }
  return out
}
