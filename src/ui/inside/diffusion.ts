import type { InternalEdge, InternalGraph, InternalNode } from '@/engine'

const CONDITIONING = new Set(['t', 'time', 'text', 'locked_time', 'copy_time'])
const LEVEL = /^(down|up)(\d+)$/

export function hasConditioning(graph: InternalGraph): boolean {
  // The time-embedding diagram itself is entirely about conditioning.
  return graph.id !== 'time' && graph.nodes.some((n) => CONDITIONING.has(n.id))
}

export const isLocked = (id: string) => id.startsWith('locked_')

function withoutConditioning(graph: InternalGraph): InternalGraph {
  return {
    ...graph,
    nodes: graph.nodes.filter((n) => !CONDITIONING.has(n.id)),
    edges: graph.edges.filter((e) => !CONDITIONING.has(e.from) && !CONDITIONING.has(e.to)),
  }
}

function unetOverview(graph: InternalGraph): InternalGraph {
  const depths = graph.nodes.filter((n) => /^down\d+$/.test(n.id)).length
  const skips = new Map<string, number>()
  const edges = graph.edges.filter((e) => {
    if (!e.skipCount) return true
    skips.set(e.to, (skips.get(e.to) ?? 0) + e.skipCount)
    return false
  })
  for (const [to, count] of skips) {
    // Include the incoming conv or downsample skip at the resolution where it is consumed.
    const level = depths - 1 - Number(to.slice(2))
    edges.push({ from: `down${level}`, to, kind: 'residual', skipCount: count, label: `${count} skips` })
  }
  const nodes = graph.nodes.map((n) => {
    const level = LEVEL.exec(n.id)
    if (!level) return n.id === 'mid' ? { ...n, label: 'Mid block' } : n
    const [, , h, w] = n.detail!.nodes[0].shapes[0]
    // The stage's first tensor has resolution h×w; its output (shown under the label) may be resampled.
    const out = n.shapes[0]
    const resampled = out.length >= 4 && (out[out.length - 2] !== h || out[out.length - 1] !== w)
    return {
      ...n,
      label: `${level[1] === 'down' ? 'Down' : 'Up'} ${Number(level[2]) + 1} · ${h}×${w}${resampled ? ` → ${out[out.length - 2]}×${out[out.length - 1]}` : ''}`,
      note: level[1] === 'down'
        ? `${n.note} The arc groups all the skips sent across at this resolution, including the one that comes from the previous downsampling or from the input convolution.`
        : n.note,
    }
  })
  return { ...graph, nodes, edges }
}

function controlOverview(graph: InternalGraph): InternalGraph {
  const lookup = (id: string) => graph.nodes.find((node) => node.id === id)!
  const down = lookup('locked_down')
  const mid = lookup('locked_mid')
  const latent = lookup('x')
  const encoder: InternalNode = {
    ...down,
    label: 'Locked encoder',
    shapes: mid.shapes,
    note: 'The encoder and middle block of the original model, with frozen weights. They work as before: the encoder saves its skips, and the control signal of the trainable copy is added to these skips and to the output of the middle block.',
    detail: {
      id: 'locked_encoder',
      title: 'Locked encoder', subtitle: 'The first half of the original U-Net, with frozen weights. The down path shrinks the latent and saves skips; the middle block sees the widest area.',
      nodes: [latent, down, mid],
      edges: [{ from: 'x', to: down.id }, { from: down.id, to: mid.id }],
      repeat: 1,
    },
  }
  const nodes = graph.nodes.filter((n) => n.id !== mid.id).map((n) => {
    if (n.id === down.id) return encoder
    if (n.id === 'locked_up') return { ...n, label: 'Locked decoder' }
    return n
  })
  const edges: InternalEdge[] = []
  for (const e of graph.edges) {
    const from = e.from === mid.id ? down.id : e.from
    const to = e.to === mid.id ? down.id : e.to
    if (from !== to && !edges.some((edge) => edge.from === from && edge.to === to))
      edges.push({ ...e, from, to })
  }
  return { ...graph, nodes, edges }
}

/** Present a compact overview without changing the engine graph or the drill-downs. */
export function diffusionGraph(graph: InternalGraph, showConditioning: boolean): InternalGraph {
  const overview = graph.id === 'unet' ? unetOverview(graph)
    : graph.id === 'controlnet' ? controlOverview(graph)
      : graph
  if (showConditioning || !hasConditioning(overview)) return overview
  return withoutConditioning(overview)
}
