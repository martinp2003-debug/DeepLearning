import { describe, expect, it } from 'vitest'
import { runArchitecture } from '../index'
import type { ParamValue } from '../types'

// Expected values cross-checked against real torch.nn.ConvTranspose2d (PyTorch 2.x):
// output shapes and sum(p.numel() for p in m.parameters()).
const run = (input: number[], params: Record<string, ParamValue>) =>
  runArchitecture({ version: 1, framework: 'pytorch', input, layers: [{ id: 'a', type: 'ConvTranspose2d', params }] })

describe('ConvTranspose2d', () => {
  it('k3 s2 p1 output_padding 1 doubles the size; 8·16·9 + 16 = 1168 params', () => {
    const r = run([1, 8, 5, 5], { out_channels: 16, kernel_size: 3, stride: 2, padding: 1, output_padding: 1 })
    expect(r.output).toEqual([1, 16, 10, 10])
    expect(r.totalTrainable).toBe(1168)
    expect(r.layers[0].params[0].shape).toEqual([8, 16, 3, 3])
  })

  it('without output_padding the size is odd (k3 s2 p1 on 5 -> 9)', () => {
    expect(run([1, 8, 5, 5], { out_channels: 16, kernel_size: 3, stride: 2, padding: 1 }).output).toEqual([1, 16, 9, 9])
  })

  it('stride 3 with output_padding 2 -> 17', () => {
    expect(run([1, 4, 5, 5], { out_channels: 6, kernel_size: 3, stride: 3, output_padding: 2 }).output).toEqual([1, 6, 17, 17])
  })

  it('mixed per-dim hyperparameters, dilation and groups (PyTorch: 14×17, 360 params)', () => {
    const r = run([1, 8, 6, 7], {
      out_channels: 12,
      kernel_size: [3, 5],
      stride: [2, 1],
      padding: [1, 2],
      output_padding: [1, 2],
      dilation: [2, 3],
      groups: 4,
      bias: false,
    })
    expect(r.output).toEqual([1, 12, 14, 17])
    expect(r.totalTrainable).toBe(360)
  })

  it('rejects output_padding >= max(stride, dilation) (PyTorch raises)', () => {
    const r = run([1, 4, 5, 5], { out_channels: 4, kernel_size: 3, stride: 2, output_padding: 2 })
    expect(r.ok).toBe(false)
    expect(r.layers[0].error).toMatch(/output_padding/)
  })

  it('rejects groups mismatch and wrong rank', () => {
    expect(run([1, 6, 5, 5], { out_channels: 8, groups: 4 }).ok).toBe(false)
    expect(run([1, 6, 5], { out_channels: 8 }).ok).toBe(false)
  })
})
