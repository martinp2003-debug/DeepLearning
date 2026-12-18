import { describe, expect, it } from 'vitest'
import { runArchitecture } from '@/engine'
import type { Architecture } from '@/engine'
import { boxDims, computeLayout, INPUT_ID, isMarkerType, scaleDim, shapeLabel } from './layout'

describe('scaleDim', () => {
  it('is monotonic and clamped', () => {
    expect(scaleDim(1)).toBeLessThan(scaleDim(10))
    expect(scaleDim(10)).toBeLessThan(scaleDim(128))
    expect(scaleDim(1_000_000)).toBe(scaleDim(1024))
    expect(scaleDim(0)).toBe(scaleDim(1))
    expect(scaleDim(Number.NaN)).toBe(scaleDim(1))
  })
})

describe('boxDims', () => {
  it('maps (C,H,W) to depth/height/width', () => {
    const b = boxDims([64, 32, 128])
    expect(b.d).toBeCloseTo(scaleDim(64))
    expect(b.h).toBeCloseTo(scaleDim(32))
    expect(b.w).toBeCloseTo(scaleDim(128))
  })
  it('makes a slab for sequences and a thin bar for vectors', () => {
    const seq = boxDims([50, 512])
    expect(seq.d).toBeCloseTo(scaleDim(50))
    expect(seq.h).toBeCloseTo(scaleDim(512))
    const bar = boxDims([10])
    expect(bar.h).toBeCloseTo(scaleDim(10))
    expect(bar.w).toBeLessThan(0.5)
  })
  it('merges (D,H) for 5D tensors', () => {
    expect(boxDims([4, 8, 16, 16]).h).toBeCloseTo(scaleDim(8 * 16))
  })
})

describe('markers', () => {
  it('flags shape-preserving layers', () => {
    for (const t of ['ReLU', 'Dropout', 'BatchNorm2d', 'LayerNorm', 'Softmax']) expect(isMarkerType(t)).toBe(true)
    for (const t of ['Conv2d', 'Linear', 'Flatten', 'LSTM']) expect(isMarkerType(t)).toBe(false)
  })
})

// Conv-only network: pooling/classic layers may live on another branch.
const referenceCnn: Architecture = {
  version: 1,
  framework: 'pytorch',
  input: [16, 3, 128, 128],
  layers: [
    { id: 'c1', type: 'Conv2d', params: { out_channels: 64, kernel_size: 7, stride: 1, padding: 3 } },
    { id: 'c2', type: 'Conv2d', params: { out_channels: 32, kernel_size: 5, stride: 2, padding: 0 } },
    { id: 'c3', type: 'Conv2d', params: { out_channels: 16, kernel_size: 3, stride: 1, padding: 0 } },
  ],
}

describe('computeLayout', () => {
  it('places input first then one block per layer, left to right without overlap', () => {
    const r = runArchitecture(referenceCnn)
    const l = computeLayout(r)
    expect(l.truncated).toBeNull()
    expect(l.blocks).toHaveLength(referenceCnn.layers.length + 1)
    expect(l.blocks[0].id).toBe(INPUT_ID)
    expect(l.blocks[0].shape).toEqual([3, 128, 128])
    for (let i = 1; i < l.blocks.length; i++) {
      const a = l.blocks[i - 1]
      const b = l.blocks[i]
      expect(b.x - b.w / 2).toBeGreaterThan(a.x + a.w / 2)
      expect(b.y).toBeCloseTo(b.h / 2)
    }
  })
  it('stops before the first failing layer', () => {
    const r = runArchitecture({
      ...referenceCnn,
      layers: [referenceCnn.layers[0], { id: 'bad', type: 'Conv2d', params: { kernel_size: 999 } }, referenceCnn.layers[1]],
    })
    const l = computeLayout(r)
    expect(l.blocks.map((b) => b.id)).toEqual([INPUT_ID, 'c1'])
    expect(l.truncated?.index).toBe(1)
  })
})

describe('loss link', () => {
  const info = { name: 'cross-entropy', against: { title: 'Target', detail: 'the true class' } }
  it('faces the output with a ghost of the same size, inside the framed bounds', () => {
    const l = computeLayout(runArchitecture(referenceCnn), info)
    const { w, h, d, x, y } = l.blocks[l.blocks.length - 1]
    expect(l.loss!.ghost).toMatchObject({ w, h, d, y })
    expect(l.loss!.from).toBeCloseTo(x + w / 2)
    expect(l.loss!.to).toBeGreaterThan(l.loss!.from)
    expect(l.max[0]).toBeCloseTo(l.loss!.ghost.x + w / 2)
    // The error travels back over every block.
    for (const b of l.blocks) expect(l.loss!.returnY).toBeGreaterThan(b.h)
    expect(l.max[1]).toBe(l.loss!.returnY)
  })
  it('is absent without a known loss, without layers and after an error', () => {
    expect(computeLayout(runArchitecture(referenceCnn)).loss).toBeNull()
    expect(computeLayout(runArchitecture({ ...referenceCnn, layers: [] }), info).loss).toBeNull()
    const bad = { ...referenceCnn, layers: [{ id: 'bad', type: 'Conv2d', params: { kernel_size: 999 } }] }
    expect(computeLayout(runArchitecture(bad), info).loss).toBeNull()
  })
})

describe('shapeLabel', () => {
  it('joins with ×', () => {
    expect(shapeLabel([64, 128, 128])).toBe('(64×128×128)')
  })
})

import { hashSeed, rng, sketchBoxEdges } from './sketch'

describe('sketch', () => {
  it('is deterministic and produces 2 strokes x 12 edges', () => {
    const a = sketchBoxEdges([0, 1, 0], [2, 2, 2], 'c1', 2, 0.03)
    const b = sketchBoxEdges([0, 1, 0], [2, 2, 2], 'c1', 2, 0.03)
    expect(a).toEqual(b)
    expect(a.length).toBe(2 * 12 * 6)
    expect(sketchBoxEdges([0, 1, 0], [2, 2, 2], 'c2', 2, 0.03)).not.toEqual(a)
  })
  it('rng stays in [0,1)', () => {
    const r = rng(hashSeed('x'))
    for (let i = 0; i < 100; i++) {
      const v = r()
      expect(v).toBeGreaterThanOrEqual(0)
      expect(v).toBeLessThan(1)
    }
  })
})
