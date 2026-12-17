import { describe, expect, it } from 'vitest'
import { runArchitecture } from '../index'
import type { Architecture } from '../types'

const arch = (input: number[], layers: Architecture['layers']): Architecture => ({
  version: 1,
  framework: 'pytorch',
  input,
  layers,
})

describe('Conv2d', () => {
  it('3→64, k7 s1 p3 on 128×128 keeps size and has 9 472 params', () => {
    const r = runArchitecture(
      arch([16, 3, 128, 128], [{ id: 'a', type: 'Conv2d', params: { out_channels: 64, kernel_size: 7, stride: 1, padding: 3 } }]),
    )
    expect(r.ok).toBe(true)
    expect(r.output).toEqual([16, 64, 128, 128])
    expect(r.layers[0].weights).toBe(9408)
    expect(r.layers[0].biases).toBe(64)
    expect(r.totalTrainable).toBe(9472)
  })

  it('odd input with stride 2 floors', () => {
    const r = runArchitecture(arch([1, 3, 33, 32], [{ id: 'a', type: 'Conv2d', params: { out_channels: 8, kernel_size: 3, stride: 2, padding: 1 } }]))
    // floor((33+2-2-1)/2)+1 = 17 ; floor((32+2-2-1)/2)+1 = 16
    expect(r.output).toEqual([1, 8, 17, 16])
  })

  it('dilation and per-dim kernel', () => {
    const r = runArchitecture(
      arch([1, 4, 20, 20], [{ id: 'a', type: 'Conv2d', params: { out_channels: 4, kernel_size: [3, 5], dilation: 2, padding: 0 } }]),
    )
    // H: 20 - 2*2 = 16 ; W: 20 - 2*4 = 12
    expect(r.output).toEqual([1, 4, 16, 12])
  })

  it('grouped convolution divides weight params', () => {
    const r = runArchitecture(
      arch([1, 32, 10, 10], [{ id: 'a', type: 'Conv2d', params: { out_channels: 64, kernel_size: 3, groups: 4, bias: false } }]),
    )
    expect(r.totalTrainable).toBe(64 * 8 * 9)
  })

  it('rejects channels not divisible by groups', () => {
    const r = runArchitecture(arch([1, 30, 10, 10], [{ id: 'a', type: 'Conv2d', params: { out_channels: 64, groups: 4 } }]))
    expect(r.ok).toBe(false)
    expect(r.layers[0].error).toMatch(/groups/)
  })

  it('rejects wrong rank and kernel larger than input', () => {
    expect(runArchitecture(arch([1, 3, 10], [{ id: 'a', type: 'Conv2d', params: {} }])).ok).toBe(false)
    expect(runArchitecture(arch([1, 3, 2, 2], [{ id: 'a', type: 'Conv2d', params: { kernel_size: 5 } }])).ok).toBe(false)
  })

  it('Conv1d and Conv3d', () => {
    expect(runArchitecture(arch([2, 16, 100], [{ id: 'a', type: 'Conv1d', params: { out_channels: 32, kernel_size: 5 } }])).output).toEqual([2, 32, 96])
    const r3 = runArchitecture(arch([1, 1, 8, 16, 16], [{ id: 'a', type: 'Conv3d', params: { out_channels: 4, kernel_size: 3, padding: 1 } }]))
    expect(r3.output).toEqual([1, 4, 8, 16, 16])
    expect(r3.totalTrainable).toBe(4 * 27 + 4)
  })
})
