import type { V3, Layout3D, Text3D, Node3D, Edge3D, Box3D, Part3D } from './types'
import type { UnrolledRecurrent } from '@/engine'
import { stepColumns } from '../layout/unrolled'
import { CELL_COLOR } from '../kinds'
import { boxOf, extent } from './parts'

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
    Array.from({ length: D }, (_, d): Part3D => ({ x, y, z: bi ? (d === 0 ? 0.45 : -0.45) : 0, w, h: 0.55, d: 0.9, kind: 'block', color: d === 0 ? CELL_COLOR.forward : CELL_COLOR.backward }))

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
          parts: [{ x: s.x, y: cellY(l), z: z(d), w: CELL[0], h: CELL[1], d: CELL[2], kind: 'block', color: d === 0 ? CELL_COLOR.forward : CELL_COLOR.backward, face: d === 0 ? `${u.cell} →` : `← ${u.cell}` }],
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
