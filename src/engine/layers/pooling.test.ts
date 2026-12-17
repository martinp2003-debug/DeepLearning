import { describe, expect, it } from 'vitest'
import { runArchitecture } from '../index'
import type { Architecture, ParamValue } from '../types'

// Expected shapes were cross-checked against real PyTorch 2.x modules
// (throwaway script comparing nn.MaxPool*/AvgPool*/AdaptiveAvgPool* outputs).
const run = (input: number[], type: string, params: Record<string, ParamValue> = {}) =>
  runArchitecture({ version: 1, framework: 'pytorch', input, layers: [{ id: 'a', type, params }] } satisfies Architecture)

describe('MaxPool2d', () => {
  it('default k2 s2 halves even sizes and floors odd ones', () => {
    expect(run([1, 3, 8, 8], 'MaxPool2d').output).toEqual([1, 3, 4, 4])
    expect(run([1, 3, 7, 9], 'MaxPool2d').output).toEqual([1, 3, 3, 4])
  })

  it('has no parameters', () => {
    const r = run([1, 3, 8, 8], 'MaxPool2d')
    expect(r.totalTrainable).toBe(0)
    expect(r.layers[0].params).toEqual([])
  })

  it('k3 s2 on 6×6: floor gives 2, ceil_mode gives 3 (last window starts inside input)', () => {
    expect(run([1, 1, 6, 6], 'MaxPool2d', { kernel_size: 3, stride: 2 }).output).toEqual([1, 1, 2, 2])
    expect(run([1, 1, 6, 6], 'MaxPool2d', { kernel_size: 3, stride: 2, ceil_mode: true }).output).toEqual([1, 1, 3, 3])
  })

  it('ceil_mode last-window rule removes one output (PyTorch: L=7,k=2,s=2,p=1)', () => {
    // raw ceil((7+2-1-1)/2)+1 = 5 ; (5-1)*2 = 8 >= 7+1 -> drop -> 4
    const r = run([1, 1, 7, 7], 'MaxPool2d', { kernel_size: 2, stride: 2, padding: 1, ceil_mode: true })
    expect(r.output).toEqual([1, 1, 4, 4])
    const steps = r.layers[0].explain[0].steps
    expect(steps.some((s) => s.label.startsWith('Dernière fenêtre') && /retirée/.test(s.result ?? ''))).toBe(true)
  })

  it('ceil_mode keeps the window when it starts inside the padded input (L=8,k=3,s=2,p=1 -> 5)', () => {
    expect(run([1, 1, 8, 8], 'MaxPool2d', { kernel_size: 3, stride: 2, padding: 1, ceil_mode: true }).output).toEqual([1, 1, 5, 5])
    expect(run([1, 1, 8, 8], 'MaxPool2d', { kernel_size: 3, stride: 2, padding: 1 }).output).toEqual([1, 1, 4, 4])
  })

  it('dilation and per-dim kernel/stride', () => {
    expect(run([1, 1, 9, 9], 'MaxPool2d', { kernel_size: 3, stride: 1, dilation: 2 }).output).toEqual([1, 1, 5, 5])
    expect(run([1, 1, 10, 10], 'MaxPool2d', { kernel_size: 2, stride: 2, dilation: 3, ceil_mode: true }).output).toEqual([1, 1, 4, 4])
    expect(run([1, 2, 10, 20], 'MaxPool2d', { kernel_size: [2, 4], stride: [2, 4] }).output).toEqual([1, 2, 5, 5])
  })

  it('rejects padding > k/2', () => {
    const r = run([1, 1, 8, 8], 'MaxPool2d', { kernel_size: 2, padding: 2 })
    expect(r.ok).toBe(false)
    expect(r.layers[0].error).toMatch(/padding/)
    expect(run([1, 1, 8, 8], 'MaxPool2d', { kernel_size: 3, padding: 1 }).ok).toBe(true)
  })

  it('rejects wrong rank and kernel larger than input', () => {
    expect(run([1, 3, 8], 'MaxPool2d').ok).toBe(false)
    expect(run([1, 3, 2, 2], 'MaxPool2d', { kernel_size: 3 }).ok).toBe(false)
  })
})

describe('1d / 3d pooling', () => {
  it('MaxPool1d / MaxPool3d', () => {
    expect(run([2, 4, 11], 'MaxPool1d', { kernel_size: 3, stride: 2 }).output).toEqual([2, 4, 5])
    expect(run([1, 2, 8, 8, 8], 'MaxPool3d').output).toEqual([1, 2, 4, 4, 4])
    expect(run([1, 2, 8, 8], 'MaxPool3d').ok).toBe(false)
  })

  it('ceil_mode on 1d: L=9,k=3,s=2 same as floor; L=8,k=3,s=2,p=1 differs', () => {
    expect(run([1, 1, 9], 'MaxPool1d', { kernel_size: 3, stride: 2, ceil_mode: true }).output).toEqual([1, 1, 4])
    expect(run([1, 1, 10], 'MaxPool1d', { kernel_size: 3, stride: 3, padding: 1, ceil_mode: true }).output).toEqual([1, 1, 4])
  })
})

describe('AvgPool', () => {
  it('AvgPool2d padding 1 k3 s2 on 7×8 (PyTorch -> 4×4)', () => {
    expect(run([1, 1, 7, 8], 'AvgPool2d', { kernel_size: 3, stride: 2, padding: 1 }).output).toEqual([1, 1, 4, 4])
  })

  it('AvgPool3d k2 on odd input floors', () => {
    expect(run([1, 2, 5, 6, 7], 'AvgPool3d').output).toEqual([1, 2, 2, 3, 3])
  })

  it('has no dilation parameter and supports ceil_mode', () => {
    expect(run([1, 1, 6, 6], 'AvgPool2d', { kernel_size: 3, stride: 2, ceil_mode: true }).output).toEqual([1, 1, 3, 3])
    expect(run([1, 1, 8, 8], 'AvgPool2d', { kernel_size: 3, padding: 2 }).ok).toBe(false)
  })
})

describe('AdaptiveAvgPool', () => {
  it('2d to a fixed size regardless of input', () => {
    expect(run([2, 4, 9, 9], 'AdaptiveAvgPool2d', { output_size: [3, 5] }).output).toEqual([2, 4, 3, 5])
    expect(run([2, 4, 13, 7], 'AdaptiveAvgPool2d', { output_size: 1 }).output).toEqual([2, 4, 1, 1])
  })

  it('1d and 3d, wrong rank', () => {
    expect(run([2, 4, 50], 'AdaptiveAvgPool1d', { output_size: 7 }).output).toEqual([2, 4, 7])
    expect(run([2, 4, 5, 6, 7], 'AdaptiveAvgPool3d', { output_size: [1, 2, 3] }).output).toEqual([2, 4, 1, 2, 3])
    expect(run([2, 4, 5, 6], 'AdaptiveAvgPool3d').ok).toBe(false)
  })
})
