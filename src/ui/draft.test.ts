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

describe('reset / clear / undo', () => {
  it('reset restores the loaded architecture for any model, clear removes layers, undo brings edits back', async () => {
    const { reducer, initState, draftFromArchitecture } = await import('./draft')
    const { bilstm } = await import('@/presets')
    let s = initState()
    s = reducer(s, { type: 'load', draft: draftFromArchitecture(bilstm), calculate: true })
    const loaded = s.committed!.result.totalTrainable
    const recurrentIndex = bilstm.layers.findIndex((layer) => layer.type === 'LSTM')
    const id = s.draft.layers[recurrentIndex].id
    s = reducer(s, { type: 'setParam', id, key: 'hidden_size', value: '7' })
    s = reducer(s, { type: 'calculate' })
    expect(s.committed!.result.totalTrainable).not.toBe(loaded)

    s = reducer(s, { type: 'reset' })
    expect(s.committed!.result.totalTrainable).toBe(loaded)
    expect(s.draft.layers[recurrentIndex].params.hidden_size).not.toBe('7')

    s = reducer(s, { type: 'undoReset' })
    expect(s.draft.layers[recurrentIndex].params.hidden_size).toBe('7')
    expect(s.undo).toBeUndefined()

    s = reducer(s, { type: 'clearLayers' })
    expect(s.draft.layers).toEqual([])
    expect(s.draft.input.length).toBeGreaterThan(0)
    s = reducer(s, { type: 'undoReset' })
    expect(s.draft.layers.length).toBe(bilstm.layers.length)
  })
})
