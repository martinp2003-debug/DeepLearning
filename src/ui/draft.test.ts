import { describe, expect, it } from 'vitest'
import { buildArchitecture, inputLabels } from './draft'

describe('inputLabels', () => {
  it('uses channels-first letters for images and conv inputs', () => {
    expect(inputLabels(4, 'Conv2d')).toEqual(['N', 'C', 'H', 'W'])
    expect(inputLabels(3, 'Conv1d')).toEqual(['N', 'C', 'L'])
    expect(inputLabels(5)).toEqual(['N', 'C', 'D', 'H', 'W'])
  })
  it('labels token ids (N, L) for an Embedding and (N, F) for a plain vector', () => {
    expect(inputLabels(2, 'Embedding')).toEqual(['N', 'L'])
    expect(inputLabels(2, 'Linear')).toEqual(['N', 'F'])
    expect(inputLabels(2)).toEqual(['N', 'F'])
  })
  it('labels sequences (N, L, F) for recurrent and transformer layers', () => {
    expect(inputLabels(3, 'LSTM')).toEqual(['N', 'L', 'F'])
    expect(inputLabels(3, 'TransformerEncoder')).toEqual(['N', 'L', 'F'])
  })
  it('falls back to d1, d2… past rank 5', () => {
    expect(inputLabels(6)).toEqual(['N', 'd1', 'd2', 'd3', 'd4', 'd5'])
  })
  it('names the dimension in parse errors', () => {
    const { errors } = buildArchitecture({ framework: 'pytorch', input: ['16', ''], layers: [{ id: 'e', type: 'Embedding', params: { num_embeddings: '10', embedding_dim: '4' } }] })
    expect(errors.input[1]).toMatch(/Input L/)
  })
})
