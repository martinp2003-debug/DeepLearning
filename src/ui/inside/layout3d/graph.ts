import type { InternalGraph, InternalNode } from '@/engine'
import { shapesText } from '../layout/measure'
import { splitTextCompact, nodeSplit, splitText } from '../paramSplit'
import type { Layout3D, Node3D, Edge3D, V3, Part3D, Box3D, Text3D } from './types'
import { visionCells, inceptionCells } from '../layout-vision'
import { cellPlan, type CellPlan } from '../layout3d-generative/plan'
import { nodeParts, scaled, boxOf, extent, moveTo } from './parts'
import { visibleLength } from '../text'
import { layoutGraph } from '../layout/graph'
import { gateIndex, arc, bridge } from './routes'

/** Pixels of the 2D layout engine per 3D unit. */
const PX = 40

/** Room kept under a block for its label, in 3D units (matrices have more lines of text than vectors). */
const hasMatrices = (g: InternalGraph) => g.nodes.some((n) => (n.shapes[0]?.length ?? 0) > 2)

const labelRoom = (g: InternalGraph) => (hasMatrices(g) ? 2.7 : 1.6)

/** Typical width / height of the dialog canvas. */
const ASPECT = 1.7

const MAX_GHOSTS = 2

function labelLines(n: InternalNode, g: InternalGraph, terse = false): string[] {
  const out = [shapesText(n.shapes)]
  if (terse) {
    // Terse diagrams still say where the weights are: composite blocks carry a compact count.
    const compactCount = n.detail ? splitTextCompact(nodeSplit(n)) : null
    if (compactCount) out.push(compactCount)
    return out
  }
  const fromLayer = n.id === 'x' ? /^h_t\^\((\d+)\)$/.exec(n.label)?.[1] : undefined
  if (fromLayer !== undefined) out.push(`from layer ${fromLayer}`)
  if (n.heads && n.heads > 1) {
    const a = g.attention
    out.push(a && n.kind === 'split' ? `${n.heads} heads, d_k = ${a.dk}` : `${n.heads} heads`)
  }
  if (n.channelGroups) out.push(`${n.channelGroups} groups`)
  const split = nodeSplit(n)
  const p = splitText(split)
  if (p) out.push(p)
  return out
}

/** Layered 3D layout of one graph: ranks along X, branches along Y. */
export function layoutGraph3D(g: InternalGraph): Layout3D {
  const vision = visionCells(g) ?? inceptionCells(g)
  // Stacked branches / pyramid levels need a taller pitch than the default so each label stays under its own block.
  const planned = vision ? { cells: vision, quiet: new Set<string>(), terse: true, scale: { spatial: 0.68, other: 0.68 }, ...(g.id === 'inception' ? { step: { x: 3.4, y: 3.2 } } : g.id === 'fpn' ? { step: { x: 3.4, y: 3.5 } } : {}) } : cellPlan(g)
  const shrink = (n: InternalNode) => (n.detail && planned?.scale ? planned.scale[n.shapes[0].length === 4 ? 'spatial' : 'other'] : 1)
  const parts = new Map(g.nodes.map((n) => [n.id, nodeParts(n, g).map((p) => scaled(p, shrink(n)))]))
  const size = new Map([...parts].map(([id, p]) => [id, boxOf(extent(p))]))
  const labelH = labelRoom(g)
  // Neighbours can put their labels on opposite sides, so a label only claims part of its width.
  const claim = hasMatrices(g) ? 0.95 : 0.65
  const measure = (n: InternalNode) => {
    const s = size.get(n.id)!
    const text = Math.max(visibleLength(n.label) * 8, ...labelLines(n, g).map((l) => l.length * 6.8))
    // Depth shows sideways too.
    return { w: Math.max((s.w + s.d * 0.3) * PX, text * claim), h: (s.h + labelH) * PX }
  }
  if (planned) return layoutCells(g, planned, measure, parts, size)
  // One left→right row, or two like lines of text when that shows the blocks clearly bigger.
  const [one, two] = [1, 2].map((bands) => layoutGraph(g, 'LR', bands, measure))
  const scale = (l: { width: number; height: number }) => Math.min(ASPECT / l.width, 1 / l.height)
  const flat = scale(two) > scale(one) * 1.1 ? two : one
  const streams = streamRows(g)
  if (streams.length > 1 && streamsAreChains(g, streams)) return layoutStreams(g, streams, measure, parts, size)

  const nodes = flat.nodes.map((b): Node3D => {
    const n = g.nodes.find((x) => x.id === b.id)!
    const s = size.get(b.id)!
    // 2D y goes down; the label room is under the block.
    return placeNode(n, g, parts.get(n.id)!, s, (b.x + b.w / 2) / PX, -(b.y / PX + s.h / 2))
  })
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const source = new Map(g.nodes.map((n) => [n.id, n]))

  const edges = flat.edges.map((e): Edge3D => {
    const a = byId.get(e.from)!
    const b = byId.get(e.to)!
    const port = (n: Node3D, y2d: number) => {
      const f = flat.nodes.find((q) => q.id === n.id)!
      const off = -(y2d - (f.y + f.h / 2)) / PX
      return n.y + Math.max(-n.h * 0.4, Math.min(n.h * 0.4, off))
    }
    const pts = e.points
    const from = source.get(e.from)!
    const slice = from.kind === 'split' ? gateIndex(from.gates, e.to, g.edges.find((x) => x.from === e.from && x.to === e.to)?.label) : -1
    const y0 = slice >= 0 ? a.parts[slice].y : port(a, pts[0].y)
    const start: V3 = [a.x + a.w / 2 + 0.08, y0, 0]
    // Arrive at the front edge: the camera looks from the right, a block hides the middle of its left side.
    const end: V3 = [b.x - b.w / 2 - 0.1, port(b, pts[pts.length - 1].y), b.d / 2]
    const mid = pts.slice(1, -1).map((p): V3 => [p.x / PX, -p.y / PX, 0])
    return { from: e.from, to: e.to, kind: e.kind, axis: 'x', points: [start, ...mid, end] }
  })

  return finish(g, nodes, edges)
}

const placeNode = (n: InternalNode, g: InternalGraph, parts: Part3D[], s: Box3D, x: number, y: number, terse = false): Node3D => ({
  id: n.id, key: n.id, label: n.label, lines: labelLines(n, g, terse), composite: !!n.detail,
  parts: parts.map((p) => moveTo(p, x, y, 0)), x, y, z: 0, w: s.w, h: s.h, d: s.d,
})

/**
 * Rows of a graph with several streams (nn.Transformer: source → memory, target → output). A new
 * input listed after computing steps starts a new row. One row = an ordinary graph.
 */
export function streamRows(g: InternalGraph): InternalNode[][] {
  const rows: InternalNode[][] = [[]]
  for (const n of g.nodes) {
    const row = rows[rows.length - 1]
    if (n.kind === 'input' && row.some((x) => x.kind !== 'input')) rows.push([n])
    else row.push(n)
  }
  return rows
}

/** In a row, an arrow that jumps over a block would look like it goes through it: such graphs use the general layout. */
function streamsAreChains(g: InternalGraph, rows: InternalNode[][]): boolean {
  return g.edges.every((e) =>
    rows.every((r) => {
      const [i, j] = [e.from, e.to].map((id) => r.findIndex((n) => n.id === id))
      return i < 0 || j < 0 || j === i + 1
    }),
  )
}

/** Blocks at the cells of a hand-made plan. Arrows never cross a block of their own row: they arch over it. */
function layoutCells(g: InternalGraph, plan: CellPlan, measure: (n: InternalNode) => { w: number; h: number }, parts: Map<string, Part3D[]>, size: Map<string, Box3D>): Layout3D {
  const cols = [...new Set([...plan.cells.values()].map(([c]) => c))].sort((a, b) => a - b)
  const xOf = new Map<number, number>()
  let cursor = 0
  for (const c of cols) {
    const w = Math.max(...g.nodes.filter((n) => plan.cells.get(n.id)![0] === c).map((n) => measure(n).w / PX))
    xOf.set(c, plan.step ? c * plan.step.x : cursor + w / 2)
    cursor += w + 1.1
  }
  const pitch = plan.step?.y ?? Math.max(...[...size.values()].map((s) => s.h)) + labelRoom(g) * 0.8
  const nodes = g.nodes.map((n) => {
    const [c, r] = plan.cells.get(n.id)!
    return placeNode(n, g, parts.get(n.id)!, size.get(n.id)!, xOf.get(c)!, -r * pitch, plan.terse)
  })
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const bottom = Math.max(...[...plan.cells.values()].map(([, r]) => r))
  const edges = g.edges.map((e): Edge3D => {
    const [a, b] = [byId.get(e.from)!, byId.get(e.to)!]
    const [[ca, ra], [cb, rb]] = [plan.cells.get(e.from)!, plan.cells.get(e.to)!]
    const common = { from: e.from, to: e.to, kind: e.kind ?? 'data', quiet: plan.quiet.has(e.from) }
    const between = ra === rb ? nodes.filter((n) => plan.cells.get(n.id)![1] === ra && n.x > a.x && n.x < b.x) : []
    if (between.length) return { ...common, axis: 'free', points: arc(a, b, between, ra === 0 || ra !== bottom) }
    // Across the open U: a low bridge, above the labels of the next level.
    if (e.kind === 'residual' && ra === rb) return { ...common, axis: 'free', points: bridge(a, b) }
    if (cb > ca) return { ...common, axis: 'x', points: [[a.x + a.w / 2 + 0.08, a.y, 0], [b.x - b.w / 2 - 0.1, b.y, b.d / 2]] }
    const s = rb > ra ? -1 : 1
    return { ...common, axis: 'y', points: [[a.x, a.y + s * (a.h / 2 + 0.08), a.d / 2], [b.x, b.y - s * (b.h / 2 + 0.1), 0]] }
  })
  return finish(g, nodes, edges)
}

/** Each stream left→right on its own level, in shared columns; edges between streams go down. */
function layoutStreams(g: InternalGraph, rows: InternalNode[][], measure: (n: InternalNode) => { w: number; h: number }, parts: Map<string, Part3D[]>, size: Map<string, Box3D>): Layout3D {
  const nCols = Math.max(...rows.map((r) => r.length))
  const colW = Array.from({ length: nCols }, (_, c) => Math.max(...rows.map((r) => (r[c] ? measure(r[c]).w / PX : 0))))
  const nodes: Node3D[] = []
  let top = 0
  for (const row of rows) {
    const h = Math.max(...row.map((n) => size.get(n.id)!.h))
    let x = 0
    row.forEach((n, c) => {
      nodes.push(placeNode(n, g, parts.get(n.id)!, size.get(n.id)!, x + colW[c] / 2, top - h / 2))
      x += colW[c] + 1.3
    })
    top -= h + labelRoom(g) + 0.6
  }
  const byId = new Map(nodes.map((n) => [n.id, n]))
  const edges = g.edges.map((e): Edge3D => {
    const a = byId.get(e.from)!
    const b = byId.get(e.to)!
    const same = rows.some((r) => r.some((n) => n.id === e.from) && r.some((n) => n.id === e.to))
    const points: V3[] = same
      ? [[a.x + a.w / 2 + 0.08, a.y, 0], [b.x - b.w / 2 - 0.1, b.y, b.d / 2]]
      : [[a.x, a.y - a.h / 2 - 0.08, a.d / 2], [b.x, b.y + b.h / 2 + 0.1, 0]]
    return { from: e.from, to: e.to, kind: e.kind ?? 'data', axis: same ? 'x' : 'y', points }
  })
  return finish(g, nodes, edges)
}

/** Copies behind the diagram, free texts and bounds. */
function finish(g: InternalGraph, nodes: Node3D[], edges: Edge3D[]): Layout3D {
  const depth = Math.max(...nodes.map((n) => n.d))
  const ghosts = Array.from({ length: Math.min(g.repeat - 1, MAX_GHOSTS) }, (_, k) =>
    nodes.map(({ x, y, w, h, d }): Box3D => ({ x, y, z: -(k + 1) * (depth + 0.9), w, h, d })),
  )
  // A block that repeats inside (Encoder × N): its copies peek out behind it.
  for (const n of nodes) {
    const copies = Math.min((g.nodes.find((x) => x.id === n.id)?.detail?.repeat ?? 1) - 1, MAX_GHOSTS)
    for (let k = 1; k <= copies; k++) (ghosts[k - 1] ??= []).push({ ...n.parts[0], y: n.y + 0.22 * k, z: n.z - 0.8 * k })
  }
  const all = extent([...nodes, ...ghosts.flat()])
  const texts: Text3D[] = []
  if (g.repeat > 1) {
    const back = extent(ghosts[ghosts.length - 1])
    texts.push({ text: (g.repeatLabel ?? `× ${g.repeat}`).replace(/\s*\(.*\)$/, ''), at: [back.max[0], back.max[1] + 0.5, back.min[2]] })
  }
  g.edges.forEach((e) => {
    const edge = e.label ? edges.find((x) => x.from === e.from && x.to === e.to) : undefined
    // The legend already says what an orange arrow is; keep labels that add a number.
    if (!edge || e.label === 'skip') return
    const pts = edge.points
    const at = edge.axis === 'free' ? pts[pts.length >> 1] : ([0, 1, 2].map((i) => (pts[0][i] + pts[pts.length - 1][i]) / 2) as V3)
    texts.push({ text: e.label!, at })
  })
  for (const e of edges)
    for (const p of e.points) {
      all.min[1] = Math.min(all.min[1], p[1])
      all.max[1] = Math.max(all.max[1], p[1])
    }
  all.min[1] -= 1
  return { nodes, edges, ghosts, texts, min: all.min, max: all.max }
}
