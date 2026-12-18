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

describe('create and add', () => {
  it('adding a layer computes at once, except while a field is invalid', async () => {
    const { reducer, initState } = await import('./draft')
    let s = reducer(initState(), { type: 'create', input: ['16', '784'] })
    expect(s.committed!.result.output).toEqual([16, 784])
    s = reducer(s, { type: 'addLayer', layerType: 'Linear', id: 'a' })
    expect(s.committed!.result.layers).toHaveLength(1)
    s = reducer(s, { type: 'setParam', id: 'a', key: 'out_features', value: '' })
    const before = s.committed
    s = reducer(s, { type: 'addLayer', layerType: 'ReLU' })
    expect(s.draft.layers).toHaveLength(2)
    expect(s.committed).toBe(before)
    expect(s.errors.layers).toEqual({}) // not reported before Calculate
  })

  it('replacing a hand-made network can be undone, with what Reset restores', async () => {
    const { reducer, initState, draftFromArchitecture } = await import('./draft')
    const { bilstm, lenet5 } = await import('@/presets')
    const loaded = reducer(initState(), { type: 'load', draft: draftFromArchitecture(bilstm), calculate: true })
    // Untouched models are one click away in Home: no undo to offer.
    expect(reducer(loaded, { type: 'create', input: ['1', '2'] }).undo).toBeUndefined()

    const edited = reducer(loaded, { type: 'removeLayer', id: bilstm.layers[0].id })
    for (const replaced of [reducer(edited, { type: 'create', input: ['1', '2'] }), reducer(edited, { type: 'load', draft: draftFromArchitecture(lenet5), calculate: true })]) {
      const back = reducer(replaced, { type: 'undoReset' })
      expect(back.draft).toBe(edited.draft)
      expect(reducer(back, { type: 'reset' }).draft).toBe(loaded.draft)
    }
  })
})
