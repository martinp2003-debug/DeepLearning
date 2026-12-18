import { describe, expect, it } from 'vitest'
import { internalsParamTotal, ownedTensorCounts, runArchitecture } from './index'
import type { Architecture, Framework, InternalGraph, LayerResult } from './types'

const run1 = (type: string, params: Record<string, unknown>, input: number[], framework: Framework = 'pytorch'): LayerResult => {
  const r = runArchitecture({ version: 1, framework, input, layers: [{ id: 'a', type, params: params as never }] } as Architecture)
  expect(r.errors).toEqual([])
  return r.layers[0]
}

/** Every param of the layer is owned once: totals match, and slices of each tensor add up to it. */
function checkAccounting(l: LayerResult) {
  const i = l.internals!
  expect(i).toBeDefined()
  expect(internalsParamTotal(i)).toBe(l.trainable + l.nonTrainable)
  const groups = new Map(l.params.map((g) => [g.name, g.count]))
  for (const [name, count] of ownedTensorCounts(i)) {
    expect(groups.has(name), `unknown tensor ${name}`).toBe(true)
    expect(count, name).toBe(groups.get(name))
  }
  // Edges reference existing nodes.
  const visit = (g: InternalGraph) => {
    const ids = new Set(g.nodes.map((x) => x.id))
    for (const e of g.edges) {
      expect(ids.has(e.from), `${g.id}: ${e.from}`).toBe(true)
      expect(ids.has(e.to), `${g.id}: ${e.to}`).toBe(true)
    }
    g.nodes.forEach((x) => x.detail && visit(x.detail))
  }
  i.graphs.forEach(visit)
  if (i.unrolled) {
    const sum = i.unrolled.layers.flatMap((x) => x.directions).reduce((a, d) => a + d.total, 0)
    expect(sum).toBe(l.trainable + l.nonTrainable)
  }
}

const shapeOf = (g: InternalGraph, id: string) => g.nodes.find((x) => x.id === id)?.shapes

describe('internals: params add up to the layer total', () => {
  const rnnCases: [string, Record<string, unknown>, Framework][] = []
  for (const type of ['RNN', 'LSTM', 'GRU'])
    for (const fw of ['pytorch', 'keras'] as Framework[])
      for (const bidirectional of [false, true])
        for (const bias of [true, false])
          rnnCases.push([type, { hidden_size: 12, num_layers: 2, bidirectional, bias }, fw])
  rnnCases.push(['LSTM', { hidden_size: 12, num_layers: 3, bidirectional: true, proj_size: 5 }, 'pytorch'])
  rnnCases.push(['GRU', { hidden_size: 12, reset_after: false }, 'keras'])
  rnnCases.push(['GRU', { hidden_size: 12, reset_after: false, bidirectional: true }, 'keras'])
  rnnCases.push(['RNN', { hidden_size: 12, nonlinearity: 'relu' }, 'pytorch'])

  it.each(rnnCases)('%s %j %s', (type, params, fw) => {
    checkAccounting(run1(type, params, [4, 7, 10], fw))
  })

  const tfCases: [string, Record<string, unknown>, number[]][] = [
    ['Embedding', { num_embeddings: 100, embedding_dim: 16 }, [4, 7]],
    ['MultiheadAttention', { num_heads: 4 }, [4, 7, 16]],
    ['MultiheadAttention', { num_heads: 2, bias: false }, [4, 7, 16]],
    ['FeedForward', { dim_feedforward: 32 }, [4, 7, 16]],
    ['FeedForward', { dim_feedforward: 32, bias: false, activation: 'gelu' }, [4, 7, 16]],
    ['TransformerEncoder', { num_layers: 3, nhead: 4, dim_feedforward: 32 }, [4, 7, 16]],
    ['TransformerEncoder', { num_layers: 1, nhead: 4, dim_feedforward: 32, norm_first: true }, [4, 7, 16]],
    ['TransformerDecoder', { num_layers: 2, nhead: 4, dim_feedforward: 32 }, [4, 7, 16]],
    ['TransformerDecoder', { num_layers: 2, nhead: 4, dim_feedforward: 32, norm_first: true }, [4, 7, 16]],
    ['TransformerDecoder', { num_layers: 2, nhead: 4, dim_feedforward: 32, cross_attention: false }, [4, 7, 16]],
    ['Transformer', { num_encoder_layers: 2, num_decoder_layers: 3, nhead: 4, dim_feedforward: 32, tgt_len: 5 }, [4, 7, 16]],
    ['Transformer', { num_encoder_layers: 1, num_decoder_layers: 1, nhead: 4, dim_feedforward: 32, norm_first: true }, [4, 7, 16]],
    ['Transformer', { num_encoder_layers: 3, num_decoder_layers: 2, nhead: 4, dim_feedforward: 32, bias: false }, [4, 7, 16]],
    ['VAEBottleneck', { latent_dim: 5 }, [4, 30]],
    ['VectorQuantizer', { num_embeddings: 20, embedding_dim: 8 }, [2, 8, 4, 4]],
    ['ModulatedConv2d', {}, [2, 8, 4, 4]],
    ['ModulatedConv2d', { demodulate: true, bias: false }, [2, 8, 4, 4]],
    ['StyleBlock', {}, [2, 8, 4, 4]],
    ['StyleBlock', { noise: false }, [2, 8, 4, 4]],
    ['PatchEmbed', { patch_size: 2, embed_dim: 16 }, [2, 3, 8, 8]],
    ['DiTConditioning', { num_classes: 10 }, [2, 4, 16]],
    ['DiTConditioning', { num_classes: 0 }, [2, 4, 16]],
    ['DiTBlock', { num_layers: 3, num_heads: 4 }, [2, 4, 16]],
    ['DiTFinalLayer', {}, [2, 4, 16]],
    ['UNet2D', {}, [1, 4, 64, 64]],
    ['UNet2D', { block_out_channels: [16, 32], attention_levels: [0, 1], cross_attention_dim: 0, num_heads: 4, norm_num_groups: 8 }, [2, 3, 8, 8]],
    ['ControlNet', {}, [1, 4, 64, 64]],
    ['ControlNet', { block_out_channels: 16, attention_levels: 0, layers_per_block: 1, num_heads: 4, norm_num_groups: 8, hint_channels: 8 }, [1, 4, 8, 8]],
  ]
  it.each(tfCases)('%s %j', (type, params, input) => {
    checkAccounting(run1(type, params, input))
  })
})

describe('internals: key shapes', () => {
  it('LSTM: gate pre-activations (N, 4H) before the split, gates (N, H)', () => {
    const l = run1('LSTM', { hidden_size: 64, bidirectional: true, return_sequences: false }, [32, 100, 128])
    const g = l.internals!.graphs[0]
    expect(g.repeat).toBe(2)
    expect(shapeOf(g, 'sum')).toEqual([[32, 256]])
    expect(shapeOf(g, 'split')).toEqual([[32, 64], [32, 64], [32, 64], [32, 64]])
    expect(shapeOf(g, 'f')).toEqual([[32, 64]])
    expect(shapeOf(g, 'x')).toEqual([[32, 128]])
    const u = l.internals!.unrolled!
    expect(u.directions).toBe(2)
    expect(u.output).toEqual([32, 128])
    expect(u.layers[0].directions.map((d) => d.total)).toEqual([49664, 49664])
  })

  it('stacked LSTM: layer 1 input is D·H_out and labelled h_t^(0); proj_size shrinks h', () => {
    const l = run1('LSTM', { hidden_size: 20, num_layers: 2, bidirectional: true, proj_size: 8 }, [4, 7, 10])
    const [g0, g1] = l.internals!.graphs
    expect(shapeOf(g0, 'x')).toEqual([[4, 10]])
    expect(shapeOf(g1, 'x')).toEqual([[4, 16]])
    expect(g0.nodes.find((x) => x.id === 'x')!.label).toBe('x_t')
    expect(g1.nodes.find((x) => x.id === 'x')!.label).toBe('h_t^(0)')
    expect(g1.nodes.find((x) => x.id === 'ih')!.label).toBe('W_ih·h_t^(0) + b_ih')
    expect(shapeOf(g0, 'h_prev')).toEqual([[4, 8]])
    expect(shapeOf(g0, 'proj')).toEqual([[4, 8]])
    expect(l.internals!.unrolled!.layers.map((x) => x.inputSize)).toEqual([10, 16])
  })

  it('Keras LSTM: one bias on the sum node', () => {
    const l = run1('LSTM', { hidden_size: 20 }, [4, 7, 10], 'keras')
    const g = l.internals!.graphs[0]
    expect(g.nodes.find((x) => x.id === 'sum')!.params.map((p) => p.name)).toEqual(['bias'])
    expect(g.nodes.find((x) => x.id === 'ih')!.params.map((p) => p.name)).toEqual(['kernel'])
  })

  it('GRU: (N, 3H) projections split into r, z, n', () => {
    const g = run1('GRU', { hidden_size: 16 }, [4, 7, 10]).internals!.graphs[0]
    expect(shapeOf(g, 'ih')).toEqual([[4, 48]])
    expect(shapeOf(g, 'split_h')).toHaveLength(3)
  })

  it('MultiheadAttention: Q (N,L,E), heads (N,h,L,d_k), scores (N,h,L,L)', () => {
    const g = run1('MultiheadAttention', { num_heads: 8 }, [16, 64, 256]).internals!.graphs[0]
    expect(shapeOf(g, 'q')).toEqual([[16, 64, 256]])
    expect(shapeOf(g, 'qh')).toEqual([[16, 8, 64, 32]])
    expect(shapeOf(g, 'scores')).toEqual([[16, 8, 64, 64]])
    expect(shapeOf(g, 'av')).toEqual([[16, 8, 64, 32]])
    expect(shapeOf(g, 'concat')).toEqual([[16, 64, 256]])
    expect(g.attention).toMatchObject({ heads: 8, dk: 32, scoreElements: 16 * 8 * 64 * 64 })
  })

  it('TransformerEncoder: post-norm order and × num_layers', () => {
    const g = run1('TransformerEncoder', { num_layers: 2, nhead: 8, dim_feedforward: 1024 }, [16, 64, 256]).internals!.graphs[0]
    expect(g.repeat).toBe(2)
    expect(g.nodes.map((x) => x.id)).toEqual(['x', 'sa', 'add1', 'norm1', 'ffn', 'add2', 'norm2', 'y'])
    expect(g.edges).toContainEqual({ from: 'x', to: 'add1', kind: 'residual' })
    const ffn = g.nodes.find((x) => x.id === 'ffn')!.detail!
    expect(shapeOf(ffn, 'l1')).toEqual([[16, 64, 1024]])
  })

  it('TransformerEncoder norm_first: LayerNorm before each block', () => {
    const g = run1('TransformerEncoder', { num_layers: 1, nhead: 8, norm_first: true }, [2, 5, 64]).internals!.graphs[0]
    expect(g.nodes.map((x) => x.id)).toEqual(['x', 'norm1', 'sa', 'add1', 'norm2', 'ffn', 'add2', 'y'])
  })

  it('TransformerDecoder: masked self-attention, cross-attention fed by memory, 3 norms', () => {
    const g = run1('TransformerDecoder', { num_layers: 2, nhead: 8 }, [16, 64, 256]).internals!.graphs[0]
    expect(g.nodes.filter((x) => x.kind === 'norm')).toHaveLength(3)
    expect(g.edges).toContainEqual({ from: 'mem', to: 'ca' })
    expect(g.nodes.find((x) => x.id === 'sa')!.detail!.attention!.masked).toBe(true)
    expect(g.nodes.find((x) => x.id === 'ca')!.detail!.attention!.cross).toBe(true)
  })

  it('Transformer: both stacks drill down, memory (N, S, E) feeds the cross-attention', () => {
    const g = run1('Transformer', { num_encoder_layers: 2, num_decoder_layers: 3, nhead: 4, dim_feedforward: 64, tgt_len: 5 }, [2, 9, 32]).internals!.graphs[0]
    expect(shapeOf(g, 'tgt')).toEqual([[2, 5, 32]])
    expect(shapeOf(g, 'memory')).toEqual([[2, 9, 32]])
    expect(shapeOf(g, 'y')).toEqual([[2, 5, 32]])
    expect(g.edges.some((e) => e.from === 'memory' && e.to === 'decoder')).toBe(true)
    const enc = g.nodes.find((x) => x.id === 'encoder')!.detail!
    const dec = g.nodes.find((x) => x.id === 'decoder')!.detail!
    expect([enc.repeat, dec.repeat]).toEqual([2, 3])
    expect(shapeOf(dec, 'mem')).toEqual([[2, 9, 32]])
    const att = (graph: InternalGraph, id: string) => graph.nodes.find((x) => x.id === id)!.detail!.attention!
    expect(att(enc, 'sa').scoreShape).toEqual([2, 4, 9, 9])
    expect(att(dec, 'sa')).toMatchObject({ scoreShape: [2, 4, 5, 5], masked: true })
    expect(att(dec, 'ca')).toMatchObject({ scoreShape: [2, 4, 5, 9], cross: true })
  })

  it('Embedding: (N, L) → (N, L, E) with the V×E table', () => {
    const g = run1('Embedding', { num_embeddings: 10000, embedding_dim: 128 }, [32, 100]).internals!.graphs[0]
    expect(shapeOf(g, 'ids')).toEqual([[32, 100]])
    expect(shapeOf(g, 'lookup')).toEqual([[32, 100, 128]])
    expect(g.nodes[1].params[0]).toMatchObject({ name: 'weight', shape: [10000, 128], count: 1_280_000 })
  })

  it('simple layers have no internals', () => {
    expect(run1('Linear', { out_features: 3 }, [2, 4]).internals).toBeUndefined()
  })
})
