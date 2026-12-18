/**
 * Numbers verified with real torch modules (PyTorch 2.x):
 *  TransformerEncoderLayer(512, 8, 2048) = 3 152 384, TransformerDecoderLayer(512, 8, 2048) = 4 204 032,
 *  TransformerEncoder(layer, 3) = 9 457 152, MultiheadAttention(512, 8) = 1 050 624,
 *  Embedding(10000, 512) = 5 120 000, TransformerEncoderLayer(64, 4, 128) = 33 472,
 *  TransformerDecoderLayer(64, 4, 128) = 50 240.
 */
import { describe, expect, it } from 'vitest'
import { runArchitecture } from '../index'
import type { Architecture } from '../types'

const run = (input: number[], type: string, params: Record<string, unknown>) =>
  runArchitecture({ version: 1, framework: 'pytorch', input, layers: [{ id: 'a', type, params: params as never }] } as Architecture)

describe('Embedding', () => {
  it('(N, L) → (N, L, E), V·E params', () => {
    const r = run([4, 30], 'Embedding', { num_embeddings: 10000, embedding_dim: 512 })
    expect(r.output).toEqual([4, 30, 512])
    expect(r.totalTrainable).toBe(5_120_000)
  })
  it('rejects rank-3 input', () => {
    const r = run([4, 30, 512], 'Embedding', {})
    expect(r.ok).toBe(false)
    expect(r.layers[0].error).toMatch(/rank-2/)
  })
})

describe('MultiheadAttention', () => {
  it('E=512, h=8: 1 050 624 params, d_k = 64', () => {
    const r = run([2, 10, 512], 'MultiheadAttention', { num_heads: 8 })
    expect(r.totalTrainable).toBe(1_050_624)
    expect(r.output).toEqual([2, 10, 512])
    expect(r.layers[0].params[0]).toMatchObject({ name: 'in_proj_weight', shape: [1536, 512] })
    expect(JSON.stringify(r.layers[0].explain)).toContain('d_k')
  })
  it('E not divisible by heads → error', () => {
    const r = run([2, 10, 100], 'MultiheadAttention', { num_heads: 8 })
    expect(r.ok).toBe(false)
    expect(r.layers[0].error).toMatch(/divisible/)
  })
  it('bias=false', () => {
    const result = run([1, 4, 8], 'MultiheadAttention', { num_heads: 2, bias: false })
    expect(result.totalTrainable).toBe(4 * 64)
    const steps = result.layers[0].explain.find(({ title }) => title === 'Parameters')!.steps
    expect(steps.slice(1).map(({ formula }) => formula)).toEqual(['3E \\times E', 'E \\times E', '4E^2'])
  })
  it('bias-free feed-forward math shows only its weights', () => {
    const { layers: [layer], totalTrainable } = run([1, 4, 8], 'FeedForward', { dim_feedforward: 12, bias: false })
    expect(totalTrainable).toBe(192)
    expect(layer.explain.find(({ title }) => title === 'Parameters')!.steps[0]).toMatchObject({ formula: 'E F + F E', result: '192' })
  })
})

describe('FeedForward', () => {
  it('E·F + F + F·E + E', () => {
    expect(run([1, 4, 512], 'FeedForward', {}).totalTrainable).toBe(2 * 512 * 2048 + 2048 + 512)
  })
})

describe('TransformerEncoder', () => {
  it('one layer (512, 8, 2048) = 3 152 384', () => {
    const r = run([2, 10, 512], 'TransformerEncoder', { num_layers: 1, nhead: 8, dim_feedforward: 2048 })
    expect(r.totalTrainable).toBe(3_152_384)
    expect(r.output).toEqual([2, 10, 512])
  })
  it('3 layers = 9 457 152 with grouped names', () => {
    const r = run([2, 10, 512], 'TransformerEncoder', { num_layers: 3, nhead: 8, dim_feedforward: 2048 })
    expect(r.totalTrainable).toBe(9_457_152)
    const names = r.layers[0].params.map((g) => g.name)
    expect(names).toContain('layers.0.self_attn.in_proj_weight')
    expect(names).toContain('layers.2.norm2.bias')
    expect(names).not.toContain('layers.0.norm3.weight')
  })
  it('small config (64, 4, 128) = 33 472', () => {
    expect(run([1, 5, 64], 'TransformerEncoder', { nhead: 4, dim_feedforward: 128 }).totalTrainable).toBe(33_472)
  })
  it('indivisible heads and wrong rank → error', () => {
    expect(run([1, 5, 63], 'TransformerEncoder', { nhead: 4 }).ok).toBe(false)
    expect(run([1, 63], 'TransformerEncoder', { nhead: 3 }).ok).toBe(false)
  })
})

describe('TransformerDecoder', () => {
  it('one layer (512, 8, 2048) = 4 204 032 (torch)', () => {
    const r = run([2, 10, 512], 'TransformerDecoder', { num_layers: 1, nhead: 8, dim_feedforward: 2048 })
    expect(r.totalTrainable).toBe(4_204_032)
    const names = r.layers[0].params.map((g) => g.name)
    expect(names).toContain('layers.0.multihead_attn.out_proj.weight')
    expect(names).toContain('layers.0.norm3.weight')
  })
  it('small config (64, 4, 128), 2 layers = 2 × 50 240', () => {
    expect(run([1, 5, 64], 'TransformerDecoder', { num_layers: 2, nhead: 4, dim_feedforward: 128 }).totalTrainable).toBe(100_480)
  })
  it('cross_attention = true is the PyTorch default (explicit true gives the same count)', () => {
    const base = { num_layers: 2, nhead: 8, dim_feedforward: 1024 }
    const implicit = run([1, 5, 256], 'TransformerDecoder', base)
    const explicit = run([1, 5, 256], 'TransformerDecoder', { ...base, cross_attention: true })
    expect(explicit.totalTrainable).toBe(implicit.totalTrainable)
  })
  it('cross_attention = false (GPT decoder-only) drops cross-attention + norm3 (2 × (263 168 + 512) = 527 360 params at E = 256, 2 layers)', () => {
    const base = { num_layers: 2, nhead: 8, dim_feedforward: 1024 }
    const withCross = run([1, 5, 256], 'TransformerDecoder', base)
    const gpt = run([1, 5, 256], 'TransformerDecoder', { ...base, cross_attention: false })
    expect(withCross.totalTrainable - gpt.totalTrainable).toBe(2 * (4 * 256 * 256 + 4 * 256 + 2 * 256))
    const names = gpt.layers[0].params.map((g) => g.name)
    expect(names).not.toContain('layers.0.multihead_attn.out_proj.weight')
    expect(names).not.toContain('layers.0.norm3.weight')
    expect(names).toContain('layers.0.norm2.weight')
    const text = JSON.stringify(gpt.layers[0].explain)
    expect(text).not.toContain('Cross-attention')
    // per layer: self-attention + FFN + 2 LayerNorm; the table total matches the explanation
    const E = 256, F = 1024
    expect(gpt.totalTrainable).toBe(2 * ((4 * E * E + 4 * E) + (2 * E * F + F + E) + 4 * E))
  })
  it('cross_attention = false removes cross-attention and the memory input from the Inside graph', () => {
    const r = run([1, 5, 64], 'TransformerDecoder', { num_layers: 1, nhead: 4, dim_feedforward: 128, cross_attention: false })
    const g = r.layers[0].internals!.graphs[0]
    const ids = g.nodes.map((x) => x.id)
    expect(ids).not.toContain('mem')
    expect(ids).not.toContain('ca')
    expect(ids).toContain('sa')
    expect(ids).toContain('norm2')
    expect(ids).not.toContain('norm3')
  })
})

describe('Transformer (nn.Transformer)', () => {
  const small = { nhead: 4, num_encoder_layers: 2, num_decoder_layers: 3, dim_feedforward: 64 }

  it('default config = 44 140 544 (torch), tgt_len 0 keeps the source length', () => {
    const r = run([2, 10, 512], 'Transformer', {})
    expect(r.errors).toEqual([])
    expect(r.totalTrainable).toBe(44_140_544)
    expect(r.output).toEqual([2, 10, 512])
  })
  it('small config: stacks + one final LayerNorm each, output length = tgt_len', () => {
    const r = run([2, 10, 32], 'Transformer', { ...small, tgt_len: 7 })
    const attn = 4 * 32 * 32 + 4 * 32
    const ffn = 2 * 32 * 64 + 64 + 32
    expect(r.totalTrainable).toBe(2 * (attn + ffn + 4 * 32) + 64 + 3 * (2 * attn + ffn + 6 * 32) + 64)
    expect(r.output).toEqual([2, 7, 32])
    const names = r.layers[0].params.map((g) => g.name)
    expect(names).toContain('encoder.layers.1.self_attn.in_proj_weight')
    expect(names).toContain('decoder.layers.2.multihead_attn.out_proj.bias')
    expect(names).toContain('encoder.norm.weight')
    expect(names).toContain('decoder.norm.bias')
  })
  it('norm_first and the target length do not change the count', () => {
    const base = run([2, 10, 32], 'Transformer', small).totalTrainable
    expect(run([2, 10, 32], 'Transformer', { ...small, norm_first: true }).totalTrainable).toBe(base)
    expect(run([2, 10, 32], 'Transformer', { ...small, tgt_len: 99 }).totalTrainable).toBe(base)
  })
  it('bias=false removes every bias, LayerNorm included', () => {
    const r = run([2, 10, 32], 'Transformer', { ...small, bias: false })
    expect(r.totalBiases).toBe(0)
    expect(r.layers[0].params.some((g) => g.name.endsWith('bias'))).toBe(false)
  })
  it('the explained total is the computed total', () => {
    for (const bias of [true, false]) {
      const l = run([2, 10, 32], 'Transformer', { ...small, bias }).layers[0]
      const last = l.explain.find((s) => s.title === 'Parameters')!.steps.at(-1)!
      expect(last.result!.replaceAll('\\,', '')).toBe(String(l.trainable))
    }
  })
  it('indivisible heads and token ids without embedding → error', () => {
    expect(run([2, 10, 100], 'Transformer', { nhead: 8 }).layers[0].error).toMatch(/divisible/)
    expect(run([2, 10], 'Transformer', {}).layers[0].error).toMatch(/Embedding/)
  })
})

describe('PositionalEncoding', () => {
  it('sinusoidal: shape preserved, 0 params', () => {
    const r = run([2, 10, 32], 'PositionalEncoding', {})
    expect(r.output).toEqual([2, 10, 32])
    expect(r.totalTrainable).toBe(0)
    expect(JSON.stringify(r.layers[0].explain)).toContain('10000^{2i/E}')
  })
  it('learned: max_len × E', () => {
    expect(run([2, 10, 32], 'PositionalEncoding', { learned: true, max_len: 64 }).totalTrainable).toBe(64 * 32)
  })
  it('L = max_len is fine, L > max_len is an error', () => {
    expect(run([2, 64, 32], 'PositionalEncoding', { max_len: 64 }).ok).toBe(true)
    expect(run([2, 65, 32], 'PositionalEncoding', { max_len: 64 }).layers[0].error).toMatch(/max_len = 64/)
  })
})
