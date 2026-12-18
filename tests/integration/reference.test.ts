import { describe, expect, it } from 'vitest'
import { runArchitecture, bytesFor, toMB } from '@/engine'
import { referenceCnn } from '@/presets'
import type { Architecture } from '@/engine'

describe('reference CNN (spec)', () => {
  const r = runArchitecture(referenceCnn)

  it('is valid with output (16, 10)', () => {
    expect(r.errors).toEqual([])
    expect(r.ok).toBe(true)
    expect(r.output).toEqual([16, 10])
  })

  it('has 3136 features after Flatten', () => {
    const flat = r.layers.find((l) => l.id === 'f')!
    expect(flat.output).toEqual([16, 3136])
  })

  it('has 1 676 602 trainable params and 6.706408 MB in FP32', () => {
    expect(r.totalTrainable).toBe(1_676_602)
    expect(toMB(bytesFor(r.totalTrainable, 'fp32'))).toBeCloseTo(6.706408, 6)
  })
})

describe('LeNet-5', () => {
  // Same count as the equivalent PyTorch model (61 706).
  const lenet: Architecture = {
    version: 1,
    framework: 'pytorch',
    input: [1, 1, 32, 32],
    layers: [
      { id: 'c1', type: 'Conv2d', params: { out_channels: 6, kernel_size: 5 } },
      { id: 't1', type: 'Tanh', params: {} },
      { id: 'p1', type: 'AvgPool2d', params: { kernel_size: 2, stride: 2 } },
      { id: 'c2', type: 'Conv2d', params: { out_channels: 16, kernel_size: 5 } },
      { id: 't2', type: 'Tanh', params: {} },
      { id: 'p2', type: 'AvgPool2d', params: { kernel_size: 2, stride: 2 } },
      { id: 'f', type: 'Flatten', params: {} },
      { id: 'l1', type: 'Linear', params: { out_features: 120 } },
      { id: 'l2', type: 'Linear', params: { out_features: 84 } },
      { id: 'l3', type: 'Linear', params: { out_features: 10 } },
    ],
  }
  it('has 61 706 params and output (1, 10)', () => {
    const r = runArchitecture(lenet)
    expect(r.errors).toEqual([])
    expect(r.layers.find((l) => l.id === 'f')!.output).toEqual([1, 400])
    expect(r.totalTrainable).toBe(61_706)
    expect(r.output).toEqual([1, 10])
  })
})
