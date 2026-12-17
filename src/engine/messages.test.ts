/** Error messages must name the cause and a way out: a student recovers from the text alone. */
import { describe, expect, it } from 'vitest'
import { getLayerDef, parseParams, runArchitecture } from './index'

const error = (type: string, input: number[], params: Record<string, never | number | boolean> = {}) =>
  runArchitecture({ version: 1, framework: 'pytorch', input, layers: [{ id: 'a', type, params }] }).layers[0].error

describe('dimension errors', () => {
  it('wrong rank: names the layer that fits', () => {
    expect(error('Conv1d', [16, 3, 128, 128])).toBe(
      'Conv1d expects a rank-3 tensor (N, C, L), but receives (16, 3, 128, 128) (rank 4). Use Conv2d for this shape.',
    )
    expect(error('MaxPool1d', [16, 3, 8, 8])).toMatch(/Use MaxPool2d/)
    expect(error('BatchNorm2d', [16, 3, 8])).toMatch(/Use BatchNorm1d/)
    expect(error('Conv2d', [16, 10])).toMatch(/before Flatten/)
    expect(error('LSTM', [16, 10])).toMatch(/Embedding/)
  })
  it('kernel larger than the input', () => {
    expect(error('Conv2d', [16, 3, 128, 128], { kernel_size: 200 })).toBe(
      'The kernel does not fit: along H it is 200, but the input is only 128. Reduce kernel_size, or increase padding.',
    )
    expect(error('Conv2d', [1, 3, 8, 8], { kernel_size: 5, dilation: 3, padding: 1 })).toBe(
      'The kernel does not fit: along H it covers 13 (kernel_size 5, dilation 3), but the input is only 8 + 2·1 = 10. Reduce kernel_size or dilation, or increase padding.',
    )
  })
  it('groups: lists the values that work', () => {
    expect(error('Conv2d', [1, 12, 8, 8], { out_channels: 8, groups: 5 })).toBe(
      'groups = 5 must divide in_channels = 12. Values that work here: groups = 1, 2, 4.',
    )
    expect(error('Conv2d', [1, 3, 8, 8], { out_channels: 64, groups: 2 })).toMatch(/groups = 1\.$/)
  })
})

describe('field errors', () => {
  const err = (kernel_size: string) => parseParams(getLayerDef('Conv2d')!, { kernel_size }).errors.kernel_size
  it('say what to type', () => {
    expect(err('')).toBe('kernel_size is empty: enter a whole number ≥ 1, or one per dimension such as 3,5')
    expect(err('abc')).toMatch(/“abc” is not valid, enter a whole number ≥ 1/)
    expect(err('0')).toBe('kernel_size must be at least 1 (got 0)')
  })
})
