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
    expect(run([1, 4, 8], 'MultiheadAttention', { num_heads: 2, bias: false }).totalTrainable).toBe(4 * 64)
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
})
