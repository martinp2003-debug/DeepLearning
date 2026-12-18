import { describe, expect, it } from 'vitest'
import { runArchitecture, type Architecture, type Framework, type InternalGraph, type LayerResult } from '@/engine'
import { bandSplit, bestLayout, computeRanks, layoutGraph, layoutUnrolled, shapesText, stepColumns, type GraphLayout } from './layout'
import { subscriptRuns } from './text'

const layer = (type: string, params: Record<string, unknown>, input: number[], framework: Framework = 'pytorch'): LayerResult =>
  runArchitecture({ version: 1, framework, input, layers: [{ id: 'a', type, params: params as never }] } as Architecture).layers[0]

const graphs: [string, InternalGraph][] = [
  ['LSTM', layer('LSTM', { hidden_size: 64, bidirectional: true }, [32, 100, 128]).internals!.graphs[0]],
  ['LSTM proj', layer('LSTM', { hidden_size: 64, proj_size: 16 }, [32, 100, 128]).internals!.graphs[0]],
  ['GRU keras', layer('GRU', { hidden_size: 16, reset_after: false }, [4, 7, 10], 'keras').internals!.graphs[0]],
  ['GRU', layer('GRU', { hidden_size: 16 }, [4, 7, 10]).internals!.graphs[0]],
  ['RNN', layer('RNN', { hidden_size: 16 }, [4, 7, 10]).internals!.graphs[0]],
  ['MHA', layer('MultiheadAttention', { num_heads: 8 }, [16, 64, 256]).internals!.graphs[0]],
  ['Encoder', layer('TransformerEncoder', { nhead: 8 }, [16, 64, 256]).internals!.graphs[0]],
  ['Decoder', layer('TransformerDecoder', { nhead: 8 }, [16, 64, 256]).internals!.graphs[0]],
  ['Decoder pre-norm', layer('TransformerDecoder', { nhead: 8, norm_first: true }, [16, 64, 256]).internals!.graphs[0]],
  ['Embedding', layer('Embedding', {}, [16, 64]).internals!.graphs[0]],
]
const cross = graphs.find(([n]) => n === 'Decoder')![1].nodes.find((n) => n.id === 'ca')!.detail!
graphs.push(['Cross-attention', cross])

function noOverlap(l: GraphLayout) {
  for (let i = 0; i < l.nodes.length; i++)
    for (let j = i + 1; j < l.nodes.length; j++) {
      const a = l.nodes[i]
      const b = l.nodes[j]
      const overlap = a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
      expect(overlap, `${a.id} overlaps ${b.id}`).toBe(false)
    }
}

describe('subscriptRuns', () => {
  it('reads braces, bare subscripts and keeps snake_case words literal', () => {
    expect(subscriptRuns('h_{t-1}')).toEqual([{ text: 'h', sub: false }, { text: 't-1', sub: true }])
    expect(subscriptRuns('W_ih·x_t')).toEqual([
      { text: 'W', sub: false },
      { text: 'ih', sub: true },
      { text: '·x', sub: false },
      { text: 't', sub: true },
    ])
    expect(subscriptRuns('norm_first = False')).toEqual([{ text: 'norm_first = False', sub: false }])
    expect(subscriptRuns('in_proj_weight')).toEqual([{ text: 'in_proj_weight', sub: false }])
    expect(subscriptRuns('h_t^(0)')).toEqual([
      { text: 'h', sub: false },
      { text: 't', sub: true },
      { text: '(0)', sub: false, sup: true },
    ])
  })
})

describe('shapesText', () => {
  it('collapses equal outputs', () => {
    expect(shapesText([[32, 64], [32, 64], [32, 64], [32, 64]])).toBe('4 × (32, 64)')
    expect(shapesText([[16, 8, 64, 64]])).toBe('(16, 8, 64, 64)')
  })
})

describe('layoutGraph', () => {
  it('pulls a source next to its first consumer (c_{t-1} beside the gates)', () => {
    const g = graphs[0][1]
    const r = computeRanks(g)
    expect(r.get('c_prev')).toBe(r.get('fc')! - 1)
    expect(r.get('x')).toBe(0)
    expect(r.get('split')).toBe(r.get('sum')! + 1)
  })

  it.each(graphs)('%s: no overlapping boxes, edges start and end on their boxes (LR, TB, wrapped)', (_, g) => {
    for (const l of [layoutGraph(g, 'LR'), layoutGraph(g, 'TB'), layoutGraph(g, 'LR', 2), layoutGraph(g, 'LR', 3)]) {
      noOverlap(l)
      const box = new Map(l.nodes.map((n) => [n.id, n]))
      for (const e of l.edges) {
        const a = box.get(e.from)!
        const b = box.get(e.to)!
        const p0 = e.points[0]
        const p1 = e.points[e.points.length - 1]
        if (l.dir === 'LR') {
          expect(p0.x).toBeCloseTo(a.x + a.w)
          expect(p1.x).toBeCloseTo(b.x)
        } else {
          expect(p0.y).toBeCloseTo(a.y + a.h)
          expect(p1.y).toBeCloseTo(b.y)
        }
      }
      expect(Math.min(...l.nodes.map((n) => n.x))).toBeGreaterThan(0)
      expect(Math.min(...l.nodes.map((n) => n.y))).toBeGreaterThan(0)
      expect(Math.max(...l.nodes.map((n) => n.x + n.w))).toBeLessThanOrEqual(l.width)
      expect(Math.max(...l.nodes.map((n) => n.y + n.h))).toBeLessThanOrEqual(l.height)
    }
  })

  it('a straight post-norm chain keeps the residual skip off the boxes (detour lane)', () => {
    const l = layoutGraph(graphs.find(([n]) => n === 'Encoder')![1], 'LR')
    const skip = l.edges.find((e) => e.kind === 'residual' && e.from === 'x')!
    expect(skip.points).toHaveLength(4)
    const sa = l.nodes.find((n) => n.id === 'sa')!
    const lane = skip.points[1].y
    expect(lane < sa.y || lane > sa.y + sa.h).toBe(true)
  })

  it('wraps a long decoder chain where only one edge crosses (after a residual add)', () => {
    const g = graphs.find(([n]) => n === 'Decoder')![1]
    const rank = computeRanks(g)
    const n = Math.max(...rank.values()) + 1
    const bands = bandSplit(g, rank, n, 3)
    const crossings = g.edges.filter((e) => bands[rank.get(e.from)!] !== bands[rank.get(e.to)!])
    expect(crossings.map((e) => `${e.from}>${e.to}`)).toEqual(['add1>norm1', 'add2>norm2'])
    // The memory input stays in the band of its consumer.
    expect(bands[rank.get('mem')!]).toBe(bands[rank.get('ca')!])
  })

  it('bestLayout wraps when the box is narrow and tall', () => {
    const g = graphs.find(([n]) => n === 'Decoder')![1]
    const wide = bestLayout(g, 3000, 400)
    const narrow = bestLayout(g, 900, 700)
    expect(wide.dir).toBe('LR')
    expect(narrow.height / narrow.width).toBeGreaterThan(wide.height / wide.width)
  })
})

describe('layoutUnrolled', () => {
  it('shows the first steps, a gap and the last step', () => {
    expect(stepColumns(3)).toEqual([{ kind: 'step', t: 1 }, { kind: 'step', t: 2 }, { kind: 'step', t: 3 }])
    expect(stepColumns(100).map((c) => (c.kind === 'gap' ? '…' : c.t))).toEqual([1, 2, 3, '…', 100])
  })

  it('BiLSTM, last step: one output fed by →h_L and ←h_1; vertical arrows avoid the other direction', () => {
    const u = layer('LSTM', { hidden_size: 64, bidirectional: true, return_sequences: false }, [32, 100, 128]).internals!.unrolled!
    const l = layoutUnrolled(u)
    expect(l.cells).toHaveLength(2 * 4)
    const outs = l.boxes.filter((b) => b.kind === 'output')
    expect(outs).toHaveLength(1)
    expect(outs[0].shape).toBe('(32, 128)')
    expect(l.arrows.filter((a) => a.label === '→h_L' || a.label === '←h_1')).toHaveLength(2)
    for (const a of l.arrows.filter((x) => x.kind === 'up' && x.from.x === x.to.x)) {
      const lo = Math.min(a.from.y, a.to.y)
      const hi = Math.max(a.from.y, a.to.y)
      for (const c of l.cells) {
        const inside = a.from.x > c.x && a.from.x < c.x + c.w && c.y > lo && c.y + c.h < hi
        expect(inside, `arrow at x=${a.from.x} crosses ${c.id}`).toBe(false)
      }
    }
  })

  it('stacked + return_sequences: concat boxes (N, 2H) feed the next layer, one output per step', () => {
    const u = layer('GRU', { hidden_size: 8, num_layers: 2, bidirectional: true }, [4, 3, 5]).internals!.unrolled!
    const l = layoutUnrolled(u)
    expect(l.boxes.filter((b) => b.kind === 'concat').map((b) => b.shape)).toEqual(Array(6).fill('(4, 16)'))
    expect(l.boxes.filter((b) => b.kind === 'output')).toHaveLength(3)
    expect(l.rows.map((r) => r.label).sort()).toEqual(['layer 0 →', 'layer 0 ←', 'layer 1 →', 'layer 1 ←'].sort())
  })
})
