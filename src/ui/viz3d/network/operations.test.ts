import { describe, expect, it } from 'vitest'
import { runArchitecture, type LayerInstance } from '@/engine'
import { computeLayout, scaleDim } from '../layout'
import { operationFor } from './operation-spec'
import { windowGeometry } from './operations'

function layerRun(type: string, input: number[], params: LayerInstance['params']) {
  const layer = { id: 'target', type, params }
  const result = runArchitecture({ version: 1, framework: 'pytorch', input, layers: [layer] })
  expect(result.errors).toEqual([])
  return { layer, result, computed: result.layers[0] }
}

describe('operation windows', () => {
  it.each([
    ['Conv1d', [1, 4, 12], [3]],
    ['Conv2d', [1, 4, 12, 16], [3, 5]],
    ['Conv3d', [1, 4, 8, 12, 16], [2, 3, 5]],
    ['ConvTranspose2d', [1, 4, 12, 16], [3, 5]],
  ] as const)('reads %s weight shape after the channel axes', (type, input, kernel) => {
    const { computed, layer, result } = layerRun(type, [...input], { out_channels: 8, groups: 2, kernel_size: [...kernel], dilation: 2 })
    expect(operationFor(computed)).toMatchObject({ kind: 'window', size: kernel, reverse: type === 'ConvTranspose2d' })
    expect(operationFor(computed, layer)).toMatchObject({ span: kernel.map((n) => 2 * n - 1) })
    if (type === 'Conv1d') {
      const [source, target] = computeLayout(result).blocks
      expect(source.w).toBe(scaleDim(4))
      expect(target.w).toBe(scaleDim(8))
      expect(source.h).toBe(scaleDim(12))
    }
  })

  it('uses the committed kernel when a successful convolution has no weight metadata', () => {
    const { computed, layer } = layerRun('Conv2d', [1, 4, 12, 16], { out_channels: 8, kernel_size: 3 })
    expect(operationFor({ ...computed, params: [] }, layer)).toMatchObject({ size: [3, 3] })
  })

  it('reads committed pooling windows and estimates them from shape without parameters', () => {
    const { computed, result, layer } = layerRun('MaxPool2d', [1, 4, 24, 30], { kernel_size: [3, 5], stride: 2 })
    expect(computed.params).toEqual([])
    expect(computeLayout(result, undefined, [layer]).blocks[1].operation).toMatchObject({ size: [3, 5], role: 'pooling' })
    expect(operationFor(computed)).toMatchObject({ size: [3, 3], label: '≈3×3 window' })
  })

  it('samples a central adaptive pooling bin and reads upsampling factors', () => {
    const adaptive = layerRun('AdaptiveAvgPool2d', [1, 4, 8, 12], { output_size: [3, 2] })
    expect(operationFor(adaptive.computed, adaptive.layer)).toMatchObject({ size: [4, 6], reverse: false })
    const upsample = layerRun('Upsample', [1, 4, 8, 12], { scale_factor: [2, 3] })
    for (const layer of [undefined, upsample.layer]) {
      expect(operationFor(upsample.computed, layer)).toMatchObject({ size: [2, 3], reverse: true })
    }
  })
})

describe('window geometry', () => {
  it.each(['MaxPool2d', 'Upsample'])('keeps %s patches on opposing faces and places the wide window on the correct side', (type) => {
    const { result, layer } = layerRun(type, [1, 4, 128, 128],
      type === 'Upsample' ? { scale_factor: 2 } : { kernel_size: 2, stride: 2 })
    const [a, b] = computeLayout(result, undefined, [layer]).blocks
    const operation = b.operation
    if (operation?.kind !== 'window') throw new Error('Expected a spatial window')
    const { input, output } = windowGeometry(a, b, operation)
    for (const [quad, block, side] of [[input, a, 1], [output, b, -1]] as const) {
      for (const [x, y, z] of quad) {
        expect(x).toBeCloseTo(block.x + side * (block.w / 2 + 0.008))
        expect(y).toBeGreaterThanOrEqual(0)
        expect(y).toBeLessThanOrEqual(block.h)
        expect(Math.abs(z)).toBeLessThanOrEqual(block.d / 2)
      }
    }
    expect(input[1][2] - input[0][2] > output[1][2] - output[0][2]).toBe(type === 'MaxPool2d')
  })
})
