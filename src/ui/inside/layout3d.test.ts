import { describe, expect, it } from 'vitest'
import { runArchitecture, type Architecture, type Framework, type InternalGraph, type Internals } from '@/engine'
import { MAX_SLICES, gateSlices, headSlices, layoutGraph3D, layoutUnrolled3D, streamRows, type Box3D, type Layout3D } from './layout3d'

const internals = (type: string, params: Record<string, unknown>, input: number[], framework: Framework = 'pytorch'): Internals =>
  runArchitecture({ version: 1, framework, input, layers: [{ id: 'a', type, params: params as never }] } as Architecture).layers[0].internals!

/** A graph and every graph nested in its blocks. */
const all = (g: InternalGraph): InternalGraph[] => [g, ...g.nodes.flatMap((n) => (n.detail ? all(n.detail) : []))]

const roots: [string, Internals][] = [
  ['LSTM', internals('LSTM', { hidden_size: 64, bidirectional: true }, [32, 100, 128])],
  ['LSTM proj', internals('LSTM', { hidden_size: 64, proj_size: 16 }, [32, 100, 128])],
  ['LSTM keras', internals('LSTM', { hidden_size: 128, num_layers: 2 }, [32, 50, 16], 'keras')],
  ['GRU', internals('GRU', { hidden_size: 16 }, [4, 7, 10])],
  ['GRU keras, reset before', internals('GRU', { hidden_size: 16, reset_after: false }, [4, 7, 10], 'keras')],
  ['RNN', internals('RNN', { hidden_size: 16 }, [4, 7, 10])],
  ['Attention', internals('MultiheadAttention', { num_heads: 8 }, [16, 64, 256])],
  ['Encoder', internals('TransformerEncoder', { nhead: 8, num_layers: 2 }, [16, 64, 256])],
  ['Decoder', internals('TransformerDecoder', { nhead: 4, num_layers: 6 }, [16, 10, 256])],
  ['Decoder pre-norm', internals('TransformerDecoder', { nhead: 8, norm_first: true }, [16, 64, 256])],
  ['Transformer', internals('Transformer', {}, [16, 64, 512])],
  ['FeedForward', internals('FeedForward', {}, [16, 64, 256])],
  ['Embedding', internals('Embedding', {}, [16, 64])],
]
const graphs = roots.flatMap(([name, i]) => i.graphs.flatMap(all).map((g): [string, InternalGraph] => [`${name} / ${g.id}`, g]))

const EPS = 1e-6
const hit = (a: Box3D, b: Box3D) =>
  Math.abs(a.x - b.x) < (a.w + b.w) / 2 - EPS && Math.abs(a.y - b.y) < (a.h + b.h) / 2 - EPS && Math.abs(a.z - b.z) < (a.d + b.d) / 2 - EPS

function expectSeparate(boxes: (Box3D & { id?: string })[]) {
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) expect(hit(boxes[i], boxes[j]), `${boxes[i].id ?? i} overlaps ${boxes[j].id ?? j}`).toBe(false)
}
const node = (l: Layout3D, id: string) => l.nodes.find((n) => n.id === id)!
const attention = (params: Record<string, unknown>, input: number[]) => layoutGraph3D(internals('MultiheadAttention', params, input).graphs[0])

describe('layoutGraph3D', () => {
  it.each(graphs)('%s: one block per node, no overlap, every edge drawn, data flows to the right', (_, g) => {
    const l = layoutGraph3D(g)
    expect(l.nodes.map((n) => n.id).sort()).toEqual(g.nodes.map((n) => n.id).sort())
    expectSeparate(l.nodes)
    for (const n of l.nodes) if (!n.composite) expectSeparate(n.parts)
    expect(l.edges).toHaveLength(g.edges.length)
    for (const v of [...l.min, ...l.max, ...l.edges.flatMap((e) => e.points.flat())]) expect(Number.isFinite(v)).toBe(true)
    // Within a row of the diagram: the target is to the right of the source.
    for (const e of l.edges) if (e.axis === 'x' && e.points.length <= 4) expect(node(l, e.to).x).toBeGreaterThan(node(l, e.from).x)
  })

  it('repeated layers and directions are ghost copies behind the diagram', () => {
    const l = layoutGraph3D(roots.find(([n]) => n === 'Encoder')![1].graphs[0])
    expect(l.ghosts).toHaveLength(1)
    const back = Math.min(...l.nodes.map((n) => n.z - n.d / 2))
    for (const b of l.ghosts[0]) expect(b.z + b.d / 2).toBeLessThan(back)
    expect(l.texts.map((t) => t.text)).toContain('× 2 layers')
  })

  it('nn.Transformer: the source and target streams are two rows, joined by the memory edge', () => {
    const g = roots.find(([n]) => n === 'Transformer')![1].graphs[0]
    expect(streamRows(g).map((r) => r.map((n) => n.id))).toEqual([
      ['src', 'encoder', 'encoder_norm', 'memory'],
      ['tgt', 'decoder', 'decoder_norm', 'y'],
    ])
    const l = layoutGraph3D(g)
    expect(node(l, 'encoder').y).toBeGreaterThan(node(l, 'decoder').y)
    expect(l.edges.filter((e) => e.axis === 'y').map((e) => `${e.from}>${e.to}`)).toEqual(['memory>decoder'])
    expect(node(l, 'encoder').composite).toBe(true)
    expect(l.ghosts.length).toBeGreaterThan(0)
  })
})

describe('attention', () => {
  it.each([1, 2, 8, 16])('%i heads: one slice per head, as wide as E / h', (h) => {
    const l = attention({ num_heads: h }, [16, 64, 256])
    for (const id of ['qh', 'kh', 'vh', 'scores', 'softmax', 'av']) expect(node(l, id).parts, id).toHaveLength(h)
    expect(node(l, 'concat').parts).toHaveLength(1)
    expect(node(l, 'concat').w).toBeCloseTo(node(l, 'q').w)
    if (h <= 8) expect(node(l, 'qh').w * h).toBeCloseTo(node(l, 'q').w)
  })

  it('caps the number of drawn slices, not the label', () => {
    expect(headSlices(128, 1, 1)).toHaveLength(MAX_SLICES)
    expect(node(attention({ num_heads: 64 }, [1, 8, 256]), 'scores').lines).toContain('64 heads')
  })

  it('score slabs are square for self-attention and grow with L', () => {
    const [small, big] = [16, 256].map((L) => node(attention({ num_heads: 4 }, [2, L, 64]), 'scores'))
    expect(small.w).toBeCloseTo(small.h)
    expect(big.w).toBeGreaterThan(small.w * 1.3)
  })

  it('cross-attention scores are L high and S wide; the causal mask is drawn', () => {
    const dec = internals('Transformer', { tgt_len: 8 }, [2, 200, 512]).graphs[0].nodes.find((n) => n.id === 'decoder')!.detail!
    const detail = (id: string) => dec.nodes.find((n) => n.id === id)!.detail!
    const { queryLength: L, keyLength: S } = detail('ca').attention!
    const scores = node(layoutGraph3D(detail('ca')), 'scores')
    expect([L, S]).toEqual([8, 200])
    expect(scores.w).toBeGreaterThan(scores.h)
    expect(scores.parts[0].grid!.masked).toBe(false)
    expect(node(layoutGraph3D(detail('sa')), 'scores').parts[0].grid!.masked).toBe(true)
  })
})

describe('gate slices', () => {
  it('are G equal bars, in order from top to bottom', () => {
    const s = gateSlices(4, 1, 0.2)
    expect(s).toHaveLength(4)
    expectSeparate(s)
    expect(s.map((b) => b.y)).toEqual([...s.map((b) => b.y)].sort((a, b) => b - a))
    expect(s.reduce((a, b) => a + b.y, 0)).toBeCloseTo(0)
  })

  it('LSTM: the G·H column is 4 slices the size of one gate, and each slice feeds its gate', () => {
    const l = layoutGraph3D(roots[0][1].graphs[0])
    for (const id of ['ih', 'hh', 'sum', 'split']) expect(node(l, id).parts, id).toHaveLength(4)
    expect(node(l, 'sum').parts.map((p) => p.face)).toEqual(['i', 'f', 'g', 'o'])
    expect(node(l, 'sum').h).toBeCloseTo(4 * node(l, 'f').h)
    node(l, 'split').parts.forEach((p) => {
      expect(l.edges.find((e) => e.from === 'split' && e.to === p.face)!.points[0][1]).toBeCloseTo(p.y)
    })
  })

  it('GRU: 3 slices in the weight order of each framework', () => {
    const faces = (fw: Framework) => node(layoutGraph3D(internals('GRU', { hidden_size: 16 }, [4, 7, 10], fw).graphs[0]), 'split_i').parts.map((p) => p.face)
    expect(faces('pytorch')).toEqual(['r', 'z', 'n'])
    expect(faces('keras')).toEqual(['z', 'r', 'h'])
  })
})

describe('layoutUnrolled3D', () => {
  const cases: [string, Record<string, unknown>, number, number][] = [
    ['one layer', {}, 1, 1],
    ['bidirectional', { bidirectional: true }, 1, 2],
    ['3 layers, all steps', { num_layers: 3, return_sequences: true }, 3, 1],
    ['2 layers × 2 directions, all steps', { num_layers: 2, bidirectional: true, return_sequences: true }, 2, 2],
    ['2 layers × 2 directions, last step', { num_layers: 2, bidirectional: true, return_sequences: false }, 2, 2],
  ]
  it.each(cases)('%s: layers × directions × shown steps, no overlap', (_, params, layers, dirs) => {
    const u = internals('LSTM', { hidden_size: 64, ...params }, [32, 100, 16]).unrolled!
    const l = layoutUnrolled3D(u)
    const cells = l.nodes.filter((n) => n.key)
    const steps = new Set(cells.map((c) => c.x))
    expect(steps.size).toBe(4)
    expect(new Set(cells.map((c) => c.y)).size).toBe(layers)
    expect(new Set(cells.map((c) => c.z)).size).toBe(dirs)
    expect(cells).toHaveLength(layers * dirs * steps.size)
    expectSeparate(l.nodes)
    // Time arrows: steps − 1 per layer and direction, backward ones pointing left.
    const time = l.edges.filter((e) => e.kind === 'time')
    expect(time).toHaveLength(layers * dirs * 3)
    for (const e of time) expect(Math.sign(e.points[1][0] - e.points[0][0])).toBe(/^l\d+b/.test(e.from) ? -1 : 1)
  })

  it('forward runs in front, backward behind, and the output joins both halves', () => {
    const l = layoutUnrolled3D(roots[0][1].unrolled!)
    expect(node(l, 'l0ft1').z).toBeGreaterThan(node(l, 'l0bt1').z)
    const outs = l.nodes.filter((n) => n.id.startsWith('y'))
    expect(outs.length).toBeGreaterThan(0)
    for (const y of outs) expect(y.parts).toHaveLength(2)
  })

  it('a short sequence shows every step, without a gap', () => {
    const l = layoutUnrolled3D(internals('RNN', { hidden_size: 4 }, [1, 3, 2]).unrolled!)
    expect(l.nodes.filter((n) => n.key)).toHaveLength(3)
    expect(l.texts).toEqual([])
  })
})
