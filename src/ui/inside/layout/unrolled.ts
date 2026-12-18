import type { Pt } from './route'
import type { UnrolledRecurrent } from '@/engine'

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
