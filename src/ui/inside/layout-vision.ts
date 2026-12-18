import type { InternalGraph, InternalNode } from '@/engine'
import { measureNode, type GraphLayout, type EdgeRoute } from './layout'

/** Shared positions keep the scales aligned in both Inside renderers. Row increases downward. */
export function visionCells(graph: InternalGraph): Map<string, [number, number]> | undefined {
  const cells = new Map<string, [number, number]>()
  if (graph.id === 'fpn') {
    const coarse = graph.nodes.some((node) => node.id === 'p7') ? 7 : graph.nodes.some((node) => node.id === 'p6') ? 6 : 5
    cells.set('input', [0, coarse - 2])
    for (let level = 2; level <= coarse; level++) {
      const row = coarse - level
      cells.set(`c${level}`, [0, row])
      cells.set(`lateral${level}`, [1, row])
      cells.set(`merge${level}`, [2, row])
      cells.set(`p${level}`, [3, row])
    }
  } else if (graph.id === 'unet-classic') {
    const depth = graph.nodes.filter((node) => node.id.startsWith('up')).length
    cells.set('x', [0, 0])
    cells.set('logits', [4, 0])
    for (let level = 0; level < depth; level++) {
      cells.set(`down${level}`, [1, level])
      cells.set(`up${level}`, [3, level])
    }
    cells.set(`down${depth}`, [2, depth])
  } else {
    return
  }
  return new Map(graph.nodes.map(({ id }) => [id, cells.get(id)!]))
}

/** 3D only: the four Inception branches stay in the order of the paper (1×1, 3×3, 5×5, pool), top to bottom. */
export function inceptionCells(graph: InternalGraph): Map<string, [number, number]> | undefined {
  if (graph.id !== 'inception') return
  const cells = new Map<string, [number, number]>([['x', [0, 1.5]], ['branch1', [1, 0]], ['branch2', [1, 1]], ['branch3', [1, 2]], ['branch4', [1, 3]], ['out', [2, 1.5]]])
  return graph.nodes.every((n) => cells.has(n.id)) ? cells : undefined
}

export function layoutVision2D(graph: InternalGraph): GraphLayout | undefined {
  const cells = visionCells(graph)
  if (!cells) return
  const pitchX = Math.max(...graph.nodes.map((node) => measureNode(node).w)) + 36
  const pitchY = 90
  const nodes = graph.nodes.map((node) => {
    const [col, row] = cells.get(node.id)!
    const { w } = measureNode(node)
    const h = node.detail ? 62 : 50
    return { id: node.id, rank: col, w, h, x: (col + 0.5) * pitchX - w / 2, y: (row + 0.5) * pitchY - h / 2 }
  })
  const boxes = new Map(nodes.map((box) => [box.id, box]))
  const edges = graph.edges.map((edge): EdgeRoute => {
    const a = boxes.get(edge.from)!
    const b = boxes.get(edge.to)!
    const vertical = a.y + a.h / 2 !== b.y + b.h / 2
    const down = b.y > a.y
    const start = vertical ? { x: a.x + a.w / 2, y: down ? a.y + a.h + 3 : a.y - 3 } : { x: a.x + a.w + 3, y: a.y + a.h / 2 }
    const end = vertical ? { x: b.x + b.w / 2, y: down ? b.y - 3 : b.y + b.h + 3 } : { x: b.x - 3, y: b.y + b.h / 2 }
    return { ...edge, kind: edge.kind ?? 'data', points: [start, end], vertical }
  })
  return { dir: 'LR', nodes, edges, width: Math.max(...nodes.map((b) => b.x + b.w)) + 18, height: Math.max(...nodes.map((b) => b.y + b.h)) + 18, compact: true }
}

/** Example templates in normalized feature-map coordinates. */
export function spatialBoxes(spatial: InternalNode['spatial']) {
  if (spatial?.kind === 'crop') return [{ x: 0.32, y: 0.18, w: 0.49, h: 0.55 }]
  if (spatial?.kind !== 'anchors') return []
  return [[0.35, 0.4], [0.7, 0.65]].flatMap(([x, y]) =>
    [[0.22, 0.22], [0.34, 0.13], [0.13, 0.34]].map(([w, h]) => ({ x: x - w / 2, y: y - h / 2, w, h })),
  )
}
