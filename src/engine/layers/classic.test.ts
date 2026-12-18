import { describe, expect, it } from 'vitest'
import { runArchitecture } from '../index'
import type { Architecture, Framework, ParamValue } from '../types'

// Counts and shapes cross-checked against real PyTorch 2.x modules
// (nn.Linear, nn.Flatten, nn.BatchNorm2d, nn.LayerNorm).
const run = (input: number[], type: string, params: Record<string, ParamValue> = {}, framework: Framework = 'pytorch') =>
  runArchitecture({ version: 1, framework, input, layers: [{ id: 'a', type, params }] } satisfies Architecture)

describe('Linear', () => {
  it('2D input: W out×F + b', () => {
    const r = run([16, 3136], 'Linear', { out_features: 512 })
    expect(r.output).toEqual([16, 512])
    expect(r.totalTrainable).toBe(3136 * 512 + 512)
  })

  it('acts on the last dim of a 4D tensor (allowed, like PyTorch) with a warning', () => {
    const r = run([2, 3, 4, 5], 'Linear', { out_features: 7, bias: false })
    expect(r.ok).toBe(true)
    expect(r.output).toEqual([2, 3, 4, 7])
    expect(r.totalTrainable).toBe(35)
    expect(r.layers[0].warnings.length).toBe(1)
  })

  it('rejects a rank-1 input', () => {
    expect(run([16], 'Linear').ok).toBe(false)
  })
})

describe('Flatten', () => {
  it('default flattens everything after the batch', () => {
    expect(run([2, 3, 4, 5], 'Flatten').output).toEqual([2, 60])
  })
  it('start_dim / end_dim, negative indices (PyTorch: Flatten(1,2) -> (2,12,5))', () => {
    expect(run([2, 3, 4, 5], 'Flatten', { start_dim: 1, end_dim: 2 }).output).toEqual([2, 12, 5])
    expect(run([2, 3, 4, 5], 'Flatten', { start_dim: -3, end_dim: -2 }).output).toEqual([2, 12, 5])
    expect(run([2, 3, 4, 5], 'Flatten', { start_dim: 0 }).output).toEqual([120])
  })
  it('start_dim = end_dim is a no-op; rank-2 input stays unchanged', () => {
    expect(run([2, 3, 4], 'Flatten', { start_dim: 1, end_dim: 1 }).output).toEqual([2, 3, 4])
    expect(run([2, 9], 'Flatten').output).toEqual([2, 9])
  })
  it('rejects bad dims', () => {
    expect(run([2, 3, 4], 'Flatten', { start_dim: 3 }).ok).toBe(false)
    expect(run([2, 3, 4], 'Flatten', { start_dim: -4 }).ok).toBe(false)
    expect(run([2, 3, 4], 'Flatten', { end_dim: 5 }).ok).toBe(false)
    expect(run([2, 3, 4, 5], 'Flatten', { start_dim: 2, end_dim: 1 }).ok).toBe(false)
    expect(run([2, 3, 4, 5], 'Flatten', { start_dim: 3, end_dim: -3 }).ok).toBe(false)
  })
})

describe('Reshape', () => {
  it('explicit shape and one inferred -1', () => {
    expect(run([4, 3136], 'Reshape', { shape: [64, 7, 7] }).output).toEqual([4, 64, 7, 7])
    expect(run([4, 3136], 'Reshape', { shape: [64, -1] }).output).toEqual([4, 64, 49])
    expect(run([4, 3, 4, 5], 'Reshape', { shape: -1 }).output).toEqual([4, 60])
  })
  it('rejects element count mismatch, two -1, zero, non divisible -1', () => {
    expect(run([4, 10], 'Reshape', { shape: [3, 3] }).ok).toBe(false)
    expect(run([4, 12], 'Reshape', { shape: [-1, -1] }).ok).toBe(false)
    expect(run([4, 12], 'Reshape', { shape: [0, 12] }).ok).toBe(false)
    expect(run([4, 10], 'Reshape', { shape: [3, -1] }).ok).toBe(false)
  })
})

describe('Dropout / activations / Softmax', () => {
  it.each(['ReLU', 'Sigmoid', 'Tanh', 'GELU', 'LeakyReLU', 'Dropout', 'Softmax'])('%s keeps the shape and has no params', (t) => {
    const r = run([2, 3, 5, 5], t)
    expect(r.output).toEqual([2, 3, 5, 5])
    expect(r.totalTrainable).toBe(0)
  })
  it('Dropout p must be in [0, 1)', () => {
    expect(run([2, 4], 'Dropout', { p: 0 }).ok).toBe(true)
    expect(run([2, 4], 'Dropout', { p: 1 }).ok).toBe(false)
    expect(run([2, 4], 'Dropout', { p: 1.5 }).ok).toBe(false)
  })
  it('Softmax dim out of range is rejected, negative dims allowed', () => {
    expect(run([2, 10], 'Softmax', { dim: 2 }).ok).toBe(false)
    expect(run([2, 10], 'Softmax', { dim: -3 }).ok).toBe(false)
    expect(run([2, 10], 'Softmax', { dim: -2 }).ok).toBe(true)
    expect(run([2, 10], 'Softmax', { dim: 1 }).ok).toBe(true)
  })
  it('Softmax over the batch dim warns', () => {
    expect(run([2, 10], 'Softmax', { dim: 0 }).layers[0].warnings.length).toBe(1)
  })
})

describe('BatchNorm', () => {
  it('BatchNorm2d C=7: PyTorch parameters() = 14, buffers = 14 (non trainable)', () => {
    const r = run([8, 7, 5, 5], 'BatchNorm2d')
    expect(r.output).toEqual([8, 7, 5, 5])
    expect(r.totalTrainable).toBe(14)
    expect(r.totalNonTrainable).toBe(14)
    const g = r.layers[0].params
    expect(g.map((x) => [x.name, x.kind, x.trainable])).toEqual([
      ['weight', 'weight', true],
      ['bias', 'bias', true],
      ['running_mean', 'buffer', false],
      ['running_var', 'buffer', false],
    ])
  })
  it('explain differs between PyTorch and Keras; counts are the same', () => {
    const pt = run([8, 7, 5, 5], 'BatchNorm2d', {}, 'pytorch')
    const kr = run([8, 7, 5, 5], 'BatchNorm2d', {}, 'keras')
    expect(kr.totalTrainable + kr.totalNonTrainable).toBe(28) // Keras: 4C
    const label = (r: typeof pt) => r.layers[0].explain[1].steps.at(-1)!.label
    expect(label(pt)).toBe('Buffers (not trained)')
    expect(label(kr)).toBe('Total Keras (Param #)')
  })
  it('Keras separates trainable from non-trainable and agrees with the table', () => {
    const kr = run([8, 7, 5, 5], 'BatchNorm2d', {}, 'keras')
    const steps = kr.layers[0].explain[1].steps
    const train = steps.find((x) => x.label.startsWith('Trainable'))!
    const non = steps.find((x) => x.label.startsWith('Non-trainable'))!
    expect(train.result).toBe(String(kr.totalTrainable))
    expect(non.result).toBe(String(kr.totalNonTrainable))
  })
  it('formulas follow affine / track_running_stats instead of a hardcoded 4C', () => {
    const tex = (o: Record<string, boolean>, fw: 'pytorch' | 'keras') => JSON.stringify(run([8, 7, 5, 5], 'BatchNorm2d', o, fw).layers[0].explain)
    expect(tex({ affine: false }, 'keras')).not.toContain('4C')
    expect(tex({ affine: false }, 'keras')).toContain('0 + 2C')
    expect(tex({ track_running_stats: false }, 'keras')).toContain('2C + 0')
    expect(tex({ affine: false }, 'pytorch')).not.toContain('2C \\\\;;')
    const noAffine = run([8, 7, 5, 5], 'BatchNorm2d', { affine: false }).layers[0].explain[0].steps[0]
    expect(noAffine.formula).not.toContain('\\gamma')
  })
  it('affine=False / track_running_stats=False', () => {
    const r = run([8, 7, 5, 5], 'BatchNorm2d', { affine: false })
    expect([r.totalTrainable, r.totalNonTrainable]).toEqual([0, 14])
    const r2 = run([8, 7, 5, 5], 'BatchNorm2d', { track_running_stats: false })
    expect([r2.totalTrainable, r2.totalNonTrainable]).toEqual([14, 0])
  })
  it('BatchNorm1d accepts rank 2 and 3; rejects 4', () => {
    expect(run([8, 20], 'BatchNorm1d').totalTrainable).toBe(40)
    expect(run([8, 20, 30], 'BatchNorm1d').ok).toBe(true)
    expect(run([8, 20, 3, 3], 'BatchNorm1d').ok).toBe(false)
  })
  it('BatchNorm2d on a 3D input is an error; BatchNorm3d needs rank 5', () => {
    const r = run([8, 7, 5], 'BatchNorm2d')
    expect(r.ok).toBe(false)
    expect(r.layers[0].error).toMatch(/BatchNorm2d/)
    expect(run([1, 4, 2, 3, 3], 'BatchNorm3d').totalTrainable).toBe(8)
    expect(run([1, 4, 3, 3], 'BatchNorm3d').ok).toBe(false)
  })
})

describe('LayerNorm explanation never chains into "= 0"', () => {
  const steps = (p: Record<string, boolean>) => run([3, 4, 5], 'LayerNorm', { normalized_dims: 2, ...p }).layers[0].explain[1].steps
  it.each([
    [{ elementwise_affine: false }, 0],
    [{ bias: false }, 20],
  ])('%j', (p, gamma) => {
    const [, g, b, total] = steps(p)
    // a step with a substitution must not also be a disabled parameter (that rendered "20 = 0")
    for (const st of [g, b]) if (st.result === '0') expect(st.substitution).toBeUndefined()
    expect(Number(g.result)).toBe(gamma)
    expect(b.result).toBe('0')
    expect(total.result).toBe(String(gamma))
  })
})

describe('LayerNorm', () => {
  it('normalized_dims = 2 on (N,4,5): γ 20 + β 20 = 40 (PyTorch LayerNorm([4,5]))', () => {
    const r = run([3, 4, 5], 'LayerNorm', { normalized_dims: 2 })
    expect(r.output).toEqual([3, 4, 5])
    expect(r.totalTrainable).toBe(40)
  })
  it('bias=False -> 20; elementwise_affine=False -> 0; default normalizes last dim', () => {
    expect(run([3, 4, 5], 'LayerNorm', { normalized_dims: 2, bias: false }).totalTrainable).toBe(20)
    expect(run([3, 4, 5], 'LayerNorm', { elementwise_affine: false }).totalTrainable).toBe(0)
    expect(run([3, 4, 5], 'LayerNorm').totalTrainable).toBe(10)
  })
  it('rejects normalizing more dims than available (batch excluded)', () => {
    expect(run([3, 4, 5], 'LayerNorm', { normalized_dims: 3 }).ok).toBe(false)
  })
})
