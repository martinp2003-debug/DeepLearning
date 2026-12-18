import { describe, expect, it } from 'vitest'
import { listLayerDefs } from '@/engine'
import { helpFor } from './glossary'
import { categoryKey } from './categories'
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

describe('picker sections', () => {
  const all = searchLayers(listLayerDefs(), '', 4).map((d) => d.type)
  const section = (key: string) => all.filter((t) => categoryKey(t) === key)
  it('lists Conv2d first, then the other core convolution primitives', () => {
    expect(all[0]).toBe('Conv2d')
    // Layers that do not fit the current tensor rank sink to the end of their section.
    expect(section('conv').slice(0, 4)).toEqual(['Conv2d', 'ConvTranspose2d', 'Upsample', 'ModulatedConv2d'])
    expect(section('conv').slice(4)).toEqual(['Conv1d', 'Conv3d'])
    expect(searchLayers(listLayerDefs(), '', 3)[0].type).toBe('Conv1d')
  })
  it('puts composite blocks in their own sections', () => {
    expect(section('vision').sort()).toEqual(['BasicBlock', 'Bottleneck', 'FPN', 'Inception', 'InvertedResidual', 'RPN', 'RetinaNetHead', 'RoIHeads', 'UNetClassic', 'YOLOv1Head'])
    expect(section('generative').sort()).toEqual(['ControlNet', 'DiTBlock', 'DiTConditioning', 'DiTFinalLayer', 'PatchEmbed', 'StyleBlock', 'UNet2D', 'VAEBottleneck', 'VectorQuantizer'])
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
