import type { InternalGraph } from '@/engine'
import { measureNode, type EdgeRoute, type GraphLayout, type NodeBox, type Pt } from './layout'

function unetCells(graph: InternalGraph) {
  const depths = graph.nodes.filter((n) => /^down\d+$/.test(n.id)).length
  const cells: Record<string, Pt> = {
    x: { x: 90, y: 48 }, conv_in: { x: 255, y: 48 },
    norm_out: { x: 604, y: 48 }, conv_out: { x: 765, y: 48 }, y: { x: 929, y: 48 },
    mid: { x: 430, y: 128 + depths * 87 },
  }
  for (let i = 0; i < depths; i++) {
    const y = 128 + i * 87
    cells[`down${i}`] = { x: 255, y }
    cells[`up${depths - i - 1}`] = { x: 604, y }
  }
  return { cells, width: 1020, height: cells.mid.y + 52 }
}

function controlCells() {
  const cells: Record<string, Pt> = {
    x: { x: 95, y: 58 }, locked_down: { x: 274, y: 58 }, add_mid: { x: 636, y: 58 },
    locked_up: { x: 822, y: 58 }, y: { x: 1002, y: 58 },
    zero: { x: 416, y: 195 }, add_skips: { x: 700, y: 195 },
    copy_in: { x: 95, y: 330 }, add_hint: { x: 274, y: 330 }, copy_down: { x: 448, y: 330 },
    copy_mid: { x: 636, y: 330 }, zero_mid: { x: 822, y: 330 },
    hint: { x: 95, y: 445 }, hint_enc: { x: 274, y: 445 },
  }
  return { cells, width: 1100, height: 495 }
}

/** Vertical U-Net arms and separate frozen and trainable ControlNet lanes. */
export function layoutDiffusion2D(graph: InternalGraph): GraphLayout | undefined {
  const isUNet = graph.id === 'unet'
  if (!isUNet && graph.id !== 'controlnet') return
  const { cells, width, height } = isUNet ? unetCells(graph) : controlCells()
  if (graph.nodes.some((n) => !Object.hasOwn(cells, n.id))) return
  const nodes = graph.nodes.map((n): NodeBox => {
    const { x, y } = cells[n.id]
    const { w } = measureNode(n)
    const h = n.detail ? 62 : 50
    return { id: n.id, rank: 0, x: x - w / 2, y: y - h / 2, w, h }
  })
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const edges = graph.edges.map((e): EdgeRoute => {
    const a = byId.get(e.from)!
    const b = byId.get(e.to)!
    const ca = cells[e.from]
    const cb = cells[e.to]
    const kind = e.kind ?? 'data'
    if (ca.y === cb.y) {
      const start = { x: a.x + a.w + 3, y: ca.y }
      const end = { x: b.x - 3, y: cb.y }
      if (e.skipCount) {
        const apex = { x: (start.x + end.x) / 2, y: ca.y - 17 }
        return { ...e, kind, points: [start, apex, end], labelAt: { x: apex.x, y: apex.y - 5 } }
      }
      return { ...e, kind, points: [start, end] }
    }
    const down = cb.y > ca.y
    const from = { x: ca.x + (a.id === 'mid' ? a.w / 4 : 0), y: (down ? a.y + a.h : a.y) + (down ? 3 : -3) }
    const to = { x: cb.x - (b.id === 'mid' ? b.w / 4 : 0), y: (down ? b.y : b.y + b.h) + (down ? -3 : 3) }
    if (e.from === 'zero_mid' && e.to === 'add_mid') {
      return { ...e, kind, points: [from, { x: 910, y: 225 }, { x: 775, y: 120 }, to], vertical: true }
    }
    if (e.from === 'locked_down' && e.to === 'add_skips') to.x -= 65
    if (e.from === 'add_skips' && e.to === 'locked_up') {
      from.x += 62
      return { ...e, kind, points: [from, to], vertical: true, labelAt: { x: 830, y: 137 } }
    }
    return { ...e, kind, points: [from, to], vertical: true }
  })
  return { dir: 'LR', nodes, edges, width, height, compact: true }
}
