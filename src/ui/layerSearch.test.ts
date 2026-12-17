import { describe, expect, it } from 'vitest'
import { listLayerDefs } from '@/engine'
import { helpFor } from './glossary'
import { fitsRank, guessRank, searchLayers } from './layerSearch'

const first = (q: string, rank = 4) => searchLayers(listLayerDefs(), q, rank)[0]?.type
const layer = (type: string, params = {}) => ({ id: type, type, params })

describe('searchLayers', () => {
  it('prefers the variant that fits the current tensor', () => {
    expect(first('conv')).toBe('Conv2d')
    expect(first('conv', 3)).toBe('Conv1d')
    expect(first('maxpool')).toBe('MaxPool2d')
    expect(first('batch norm')).toBe('BatchNorm2d')
  })
  it('an exact name always wins', () => {
    expect(first('conv1d')).toBe('Conv1d')
    expect(first('lstm')).toBe('LSTM')
  })
  it('knows Keras and lecture names', () => {
    for (const q of ['dense', 'fc', 'fully connected']) expect(first(q, 2)).toBe('Linear')
    expect(first('global average', 4)).toBe('AdaptiveAvgPool2d')
  })
  it('lists everything without a query and nothing for nonsense', () => {
    expect(searchLayers(listLayerDefs(), '', 4)).toHaveLength(listLayerDefs().length)
    expect(first('')).toBe('Conv2d')
    expect(first('zzz')).toBeUndefined()
  })
})

describe('guessRank', () => {
  it('follows the layers that change the rank', () => {
    expect(guessRank(4, [layer('Conv2d'), layer('MaxPool2d')])).toBe(4)
    expect(guessRank(4, [layer('Conv2d'), layer('Flatten')])).toBe(2)
    expect(guessRank(2, [layer('Embedding')])).toBe(3)
    expect(guessRank(3, [layer('LSTM', { return_sequences: false })])).toBe(2)
    expect(guessRank(2, [layer('Reshape', { shape: '64,7,7' })])).toBe(4)
  })
  it('layers without a fixed rank always fit', () => {
    expect(fitsRank('Linear', 2) && fitsRank('ReLU', 5)).toBe(true)
    expect(fitsRank('LSTM', 4)).toBe(false)
  })
})

it('every hyperparameter has a help text', () => {
  const missing = listLayerDefs().flatMap((d) => d.params.filter((p) => !helpFor(d.type, p)).map((p) => `${d.type}.${p.key}`))
  expect(missing).toEqual([])
})
