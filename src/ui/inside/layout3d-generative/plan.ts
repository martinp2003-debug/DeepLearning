import type { InternalGraph } from '@/engine'

/** Column and row of a block. Rows go down; fractions are allowed. */
export type Cell = [col: number, row: number]

export interface CellPlan {
  cells: Map<string, Cell>
  /** Fixed grid steps in 3D units. Default: from the block and label sizes. */
  step?: { x: number; y: number }
  /** Wires from these blocks go almost everywhere: drawn faint until one of their ends is selected. */
  quiet: Set<string>
  /** Labels show the name and the shape only; the panel has the rest. */
  terse?: boolean
  /** Scale of the glass boxes with and without feature maps. Default 1. */
  scale?: { spatial: number; other: number }
}

const plan = (cells: Record<string, Cell>, extra: Partial<CellPlan> = {}): CellPlan => ({ cells: new Map(Object.entries(cells)), quiet: new Set(), ...extra })

/** The two arms of the U: level i is drawn i steps lower. */
function unetPlan(g: InternalGraph): CellPlan {
  const levels = g.nodes.filter((n) => /^down\d+$/.test(n.id)).length
  const cells: Record<string, Cell> = { x: [0, 0], conv_in: [1, 0] }
  for (let i = 0; i < levels; i++) {
    cells[`down${i}`] = [2 + i, i]
    cells[`up${i}`] = [3 + levels + i, levels - 1 - i]
  }
  const mid = 2 + levels
  const end = 3 + 2 * levels
  Object.assign(cells, { mid: [mid, levels - 0.3], norm_out: [end, 0], conv_out: [end + 1, 0], y: [end + 2, 0], t: [mid - 2, -1.5], time: [mid - 0.6, -1.5], text: [mid + 1, -1.5] })
  return plan(cells, { step: { x: 2.75, y: 3.1 }, quiet: new Set(['time', 'text']), terse: true, scale: { spatial: 1, other: 0.65 } })
}

/** Hand-made arrangement of a graph, or null for the automatic one. */
export function cellPlan(g: InternalGraph): CellPlan | null {
  const has = (id: string) => g.nodes.some((n) => n.id === id)
  let p: CellPlan | null = null
  if (g.id === 'vae') p = plan({ h: [0, 0.5], mu: [1, 0], logvar: [1, 1], sigma: [2, 1], eps: [2, 2], scale: [3, 1], add: [4, 0], z: [5, 0] })
  else if (g.id === 'vq') p = plan({ codebook: [3, 0], ze: [0, 1], flat: [1, 1], dist: [2, 1], argmin: [3, 1], pick: [4, 1], grid: [5, 1], ste: [6, 1], out: [7, 1] })
  else if (g.id === 'style') {
    const add = has('add')
    const act = has('act')
    const d = has('demod') ? 1 : 0
    p = plan({
      w: [0, 0], affine: [1, 0], weight: [1, 1], mod: [2, 0], demod: [3, 0], x: [2 + d, 1], conv: [3 + d, 0], noise: [2 + d, 2], strength: [3 + d, 1],
      add: [4 + d, 0], act: [5 + d, 0], out: [4 + d + Number(add) + Number(act), 0],
    })
  } else if (g.id === 'unet') p = unetPlan(g)
  else if (g.id === 'controlnet')
    p = plan(
      {
        x: [0, 1], locked_down: [3, 1], locked_mid: [4, 1], add_mid: [6, 1], locked_up: [7, 1], y: [8, 1],
        zero: [4.5, 2.45], add_skips: [5.6, 2],
        copy_in: [1, 3], add_hint: [2, 3], copy_down: [3, 3], copy_mid: [4, 3], zero_mid: [5, 3],
        hint: [0, 4], hint_enc: [1, 4],
        t: [1, 0.1], locked_time: [2, 0.1], text: [5, 0.1], copy_time: [2.6, 4],
      },
      { step: { x: 3.7, y: 3.6 }, quiet: new Set(['locked_time', 'copy_time', 'text', 't']), terse: true, scale: { spatial: 0.8, other: 0.6 } },
    )
  if (!p) return null
  // Optional blocks (no text, no noise…) simply leave their cell empty; an unknown block means another graph.
  if (g.nodes.some((n) => !p.cells.has(n.id))) return null
  p.cells = new Map(g.nodes.map((n) => [n.id, p.cells.get(n.id)!]))
  return p
}
