import type { InternalGraph } from '@/engine'
import { measureNode, type EdgeRoute, type GraphLayout, type NodeBox, type Pt } from './layout'

/** Conditioning inputs of the U-Net: they get their own column, left of the stages. */
const CONDITIONING = new Set(['t', 'time', 'text'])
/** Width of that column; also the left routing lane that keeps the first arcs inside the viewBox. */
const COND_COLUMN = 170

function unetCells(graph: InternalGraph) {
  const depths = graph.nodes.filter((n) => /^down\d+$/.test(n.id)).length
  const shift = graph.nodes.some((n) => CONDITIONING.has(n.id)) ? COND_COLUMN : 0
  const cells: Record<string, Pt> = {
    x: { x: 90 + shift, y: 48 }, conv_in: { x: 255 + shift, y: 48 },
    norm_out: { x: 604 + shift, y: 48 }, conv_out: { x: 765 + shift, y: 48 }, y: { x: 929 + shift, y: 48 },
    mid: { x: 430 + shift, y: 128 + depths * 87 },
  }
  for (let i = 0; i < depths; i++) {
    const y = 128 + i * 87
    cells[`down${i}`] = { x: 255 + shift, y }
    cells[`up${depths - i - 1}`] = { x: 604 + shift, y }
  }
  if (shift) {
    cells.t = { x: 80, y: 128 }
    cells.time = { x: 80, y: 128 + 87 }
    cells.text = { x: 80, y: 128 + 2 * 87 }
  }
  return { cells, width: 1020 + shift, height: cells.mid.y + 52 }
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
    if (CONDITIONING.has(e.from) && ca.y !== cb.y) {
      // Conditioning reaches every stage: a straight line from the side of its node.
      return { ...e, kind, points: [{ x: a.x + a.w + 3, y: ca.y }, { x: b.x - 3, y: cb.y }] }
    }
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

const MARGIN = 18

/**
 * Generic layouts route loops (skip arcs, conditioning lines) outside the node boxes, so they can leave the
 * viewBox. Shift the layout so everything has a margin, and anchor each "N skips" label to the top of its
 * own arc (labels of arcs that overlap are stacked instead of printed on top of each other).
 */
export function padLayout(layout: GraphLayout, graph: InternalGraph): GraphLayout {
  const xs = [...layout.nodes.flatMap((n) => [n.x, n.x + n.w]), ...layout.edges.flatMap((e) => e.points.map((p) => p.x))]
  const ys = [...layout.nodes.flatMap((n) => [n.y, n.y + n.h]), ...layout.edges.flatMap((e) => e.points.map((p) => p.y))]
  const dx = Math.max(0, MARGIN - Math.min(...xs))
  const dy = Math.max(0, MARGIN + 14 - Math.min(...ys)) // room for a label above the top arc
  const move = (p: Pt): Pt => ({ x: p.x + dx, y: p.y + dy })
  const labelled = new Set(graph.edges.filter((e) => e.label && /^(?:\d+ )?skips?$/.test(e.label)).map((e) => `${e.from}>${e.to}`))
  const used: Pt[] = []
  const edges = layout.edges.map((e): EdgeRoute => {
    const points = e.points.map(move)
    if (!labelled.has(`${e.from}>${e.to}`)) return { ...e, points, labelAt: e.labelAt && move(e.labelAt) }
    // Middle of the arc's longest segment, which is clear of the node boxes at its ends.
    let mid = { x: (points[0].x + points.at(-1)!.x) / 2, y: (points[0].y + points.at(-1)!.y) / 2 }
    let longest = 0
    for (let i = 1; i < points.length; i++) {
      const len = Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y)
      if (len > longest) {
        longest = len
        mid = { x: (points[i].x + points[i - 1].x) / 2, y: (points[i].y + points[i - 1].y) / 2 }
      }
    }
    const at = { x: mid.x, y: mid.y - 6 }
    while (used.some((u) => Math.abs(u.x - at.x) < 60 && Math.abs(u.y - at.y) < 14)) at.y -= 15
    used.push({ ...at })
    return { ...e, points, labelAt: at }
  })
  const top = Math.min(...used.map((u) => u.y), Infinity)
  const lift = top < 12 ? 12 - top : 0
  return {
    ...layout,
    nodes: layout.nodes.map((n) => ({ ...n, x: n.x + dx, y: n.y + dy + lift })),
    edges: edges.map((e) => ({ ...e, points: e.points.map((p) => ({ x: p.x, y: p.y + lift })), labelAt: e.labelAt && { x: e.labelAt.x, y: e.labelAt.y + lift } })),
    width: Math.max(layout.width + dx, Math.max(...xs) + dx + MARGIN),
    height: Math.max(layout.height + dy + lift, Math.max(...ys) + dy + lift + MARGIN),
  }
}
