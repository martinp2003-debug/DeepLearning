import katex from 'katex'
import { describe, expect, it } from 'vitest'
import { runArchitecture } from '../index'
import type { InternalGraph, LayerResult, ParamValue } from '../types'

// Shapes and counts are also checked against torch in torch-fixtures.test.ts.
const run = (input: number[], type: string, params: Record<string, ParamValue> = {}): LayerResult =>
  runArchitecture({ version: 1, framework: 'pytorch', input, layers: [{ id: 'a', type, params }] }).layers[0]
const ok = (l: LayerResult) => {
  expect(l.error).toBeNull()
  return l
}

describe('Upsample', () => {
  it('multiplies H and W, one factor or one per dimension, no parameters', () => {
    expect(ok(run([2, 3, 5, 6], 'Upsample')).output).toEqual([2, 3, 10, 12])
    const l = ok(run([2, 3, 5, 6], 'Upsample', { scale_factor: [1, 4], mode: 'bilinear' }))
    expect(l.output).toEqual([2, 3, 5, 24])
    expect(l.trainable).toBe(0)
  })
  it('needs a feature map', () => expect(run([2, 3], 'Upsample').error).toMatch(/rank-4/))
})

describe('GroupNorm / InstanceNorm2d', () => {
  it('GroupNorm: 2C parameters whatever the number of groups', () => {
    expect(ok(run([2, 64, 8, 8], 'GroupNorm', { num_groups: 1 })).trainable).toBe(128)
    expect(ok(run([2, 64, 8, 8], 'GroupNorm', { num_groups: 64 })).trainable).toBe(128)
    expect(ok(run([2, 64], 'GroupNorm', { affine: false })).trainable).toBe(0)
  })
  it('GroupNorm: C must be a multiple of num_groups, and the message lists values that work', () => {
    expect(run([2, 12, 8, 8], 'GroupNorm', { num_groups: 5 }).error).toBe(
      'num_groups = 5 must divide the number of channels C = 12. Values that work here: 1, 2, 3, 4, 6, 12.',
    )
  })
  it('InstanceNorm2d: no parameters by default, unlike BatchNorm2d; buffers when tracking', () => {
    expect(ok(run([2, 16, 8, 8], 'InstanceNorm2d')).trainable).toBe(0)
    const l = ok(run([2, 16, 8, 8], 'InstanceNorm2d', { affine: true, track_running_stats: true }))
    expect([l.trainable, l.nonTrainable]).toEqual([32, 32])
    expect(ok(run([2, 16, 1, 1], 'InstanceNorm2d')).warnings[0]).toMatch(/training/)
    expect(run([2, 16, 8], 'InstanceNorm2d').error).toMatch(/rank-4/)
  })
})

describe('VAEBottleneck', () => {
  it('two Linear heads, output (N, z)', () => {
    const l = ok(run([64, 1568], 'VAEBottleneck', { latent_dim: 20 }))
    expect(l.output).toEqual([64, 20])
    expect(l.trainable).toBe(2 * (1568 * 20 + 20))
  })
  it('asks for Flatten after convolutions', () => expect(run([2, 32, 7, 7], 'VAEBottleneck').error).toMatch(/Flatten/))
  it('inside: both heads and the noise meet in z', () => {
    const g = run([4, 10], 'VAEBottleneck', { latent_dim: 3 }).internals!.graphs[0]
    const into = (id: string) => g.edges.filter((e) => e.to === id).map((e) => e.from).sort()
    expect(into('add')).toEqual(['mu', 'scale'])
    expect(into('scale')).toEqual(['eps', 'sigma'])
  })
})

describe('VectorQuantizer', () => {
  it('keeps the shape, K·D parameters, (N, H, W) indices inside', () => {
    const l = ok(run([8, 64, 16, 16], 'VectorQuantizer'))
    expect(l.output).toEqual([8, 64, 16, 16])
    expect(l.trainable).toBe(512 * 64)
    const g = l.internals!.graphs[0]
    expect(g.nodes.find((x) => x.id === 'argmin')!.shapes).toEqual([[8, 16, 16]])
    expect(g.nodes.find((x) => x.id === 'dist')!.shapes).toEqual([[2048, 512]])
  })
  it('channels must equal embedding_dim, with two ways out', () => {
    expect(run([8, 32, 16, 16], 'VectorQuantizer').error).toMatch(/Set embedding_dim to 32, or add a Conv2d with out_channels = 64/)
  })
})

describe('StyleBlock / ModulatedConv2d', () => {
  it('affine + weights + noise strength + bias', () => {
    const l = ok(run([4, 512, 64, 64], 'StyleBlock', { out_channels: 256 }))
    expect(l.output).toEqual([4, 256, 64, 64])
    expect(l.trainable).toBe(512 * 512 + 512 + 256 * 512 * 9 + 1 + 256)
    expect(l.params.find((g) => g.name === 'noise_strength')).toMatchObject({ shape: [], count: 1 })
  })
  it('toRGB: no demodulation, no noise', () => {
    const l = ok(run([4, 256, 8, 8], 'ModulatedConv2d'))
    expect(l.output).toEqual([4, 3, 8, 8])
    expect(l.trainable).toBe(512 * 256 + 256 + 3 * 256 + 3)
    expect(l.internals!.graphs[0].nodes.some((x) => x.id === 'demod' || x.id === 'noise')).toBe(false)
  })
  it('odd kernels only', () => expect(run([4, 8, 8, 8], 'StyleBlock', { kernel_size: 4 }).error).toMatch(/must be odd/))
})

describe('DiT layers', () => {
  it('PatchEmbed: T = HW / p², same parameters as Conv2d', () => {
    const l = ok(run([2, 4, 32, 32], 'PatchEmbed', { patch_size: 2, embed_dim: 384 }))
    expect(l.output).toEqual([2, 256, 384])
    expect(l.trainable).toBe(run([2, 4, 32, 32], 'Conv2d', { out_channels: 384, kernel_size: 2, stride: 2 }).trainable)
    expect(run([2, 4, 33, 32], 'PatchEmbed').error).toMatch(/must divide H = 33/)
  })
  it('DiTBlock: 18E² + 15E per block with mlp_ratio 4', () => {
    const E = 384
    const l = ok(run([2, 256, E], 'DiTBlock', { num_layers: 3 }))
    expect(l.output).toEqual([2, 256, E])
    expect(l.trainable).toBe(3 * (18 * E * E + 15 * E))
    expect(l.internals!.graphs[0].repeat).toBe(3)
  })
  it('DiTBlock errors: heads, missing PatchEmbed', () => {
    expect(run([2, 256, 100], 'DiTBlock', { num_heads: 6 }).error).toMatch(/divisible by the number of heads/)
    expect(run([2, 4, 32, 32], 'DiTBlock').error).toMatch(/PatchEmbed/)
  })
  it('DiTConditioning: tokens pass through; the null class is one more row', () => {
    const E = 32
    const mlp = 256 * E + E + E * E + E
    expect(ok(run([2, 9, E], 'DiTConditioning', { num_classes: 10 }))).toMatchObject({ output: [2, 9, E], trainable: mlp + 11 * E })
    expect(ok(run([2, 9, E], 'DiTConditioning', { num_classes: 10, null_class: false })).trainable).toBe(mlp + 10 * E)
    expect(ok(run([2, 9, E], 'DiTConditioning', { num_classes: 0 })).trainable).toBe(mlp)
    expect(run([2, 9, E], 'DiTConditioning', { frequency_dim: 5 }).error).toMatch(/even/)
  })
  it('DiTFinalLayer: undoes PatchEmbed, square grid by default', () => {
    expect(ok(run([2, 256, 384], 'DiTFinalLayer', { out_channels: 4 })).output).toEqual([2, 4, 32, 32])
    expect(run([2, 12, 8], 'DiTFinalLayer').error).toMatch(/square grid/)
    expect(ok(run([2, 12, 8], 'DiTFinalLayer', { grid_size: [3, 4], out_channels: 1 })).output).toEqual([2, 1, 6, 8])
    expect(run([2, 12, 8], 'DiTFinalLayer', { grid_size: [3, 5] }).error).toMatch(/does not match/)
  })
})

describe('explanations of the generative layers', () => {
  const cases: [string, number[], Record<string, ParamValue>][] = [
    ['Upsample', [2, 3, 4, 4], {}],
    ['Upsample', [2, 3, 4, 4], { mode: 'bilinear' }],
    ['GroupNorm', [2, 64, 4, 4], {}],
    ['GroupNorm', [2, 64, 4, 4], { affine: false }],
    ['InstanceNorm2d', [2, 64, 4, 4], { track_running_stats: true }],
    ['SiLU', [2, 3], {}],
    ['Identity', [2, 3], {}],
    ['VAEBottleneck', [2, 30], {}],
    ['VectorQuantizer', [2, 64, 4, 4], {}],
    ['ModulatedConv2d', [2, 8, 4, 4], {}],
    ['StyleBlock', [2, 8, 4, 4], {}],
    ['PatchEmbed', [2, 3, 8, 8], {}],
    ['DiTConditioning', [2, 4, 12], {}],
    ['DiTConditioning', [2, 4, 12], { num_classes: 0 }],
    ['DiTBlock', [2, 4, 12], {}],
    ['DiTFinalLayer', [2, 4, 12], {}],
  ]
  it.each(cases)('%s %j %j: sections, valid KaTeX, plain-text labels', (type, input, params) => {
    const l = ok(run(input, type, params))
    expect(l.explain.map((s) => s.title)).toEqual(expect.arrayContaining(['Dimensions', 'Parameters']))
    const tex: string[] = []
    for (const st of l.explain.flatMap((s) => s.steps)) {
      tex.push(...[st.formula, st.substitution, st.result].filter((x) => x !== undefined))
      if (!/^[A-Z]_\{out\}$/.test(st.label)) expect(st.label).not.toMatch(/[\\{}]/)
    }
    const visit = (g: InternalGraph) => {
      tex.push(...(g.facts ?? []).map((f) => f.tex))
      for (const x of g.nodes) {
        if (x.formula) tex.push(x.formula)
        expect(x.label).not.toMatch(/[\\{}]/)
        if (x.detail) visit(x.detail)
      }
    }
    l.internals?.graphs.forEach(visit)
    for (const t of tex) expect(() => katex.renderToString(t, { throwOnError: true, strict: 'ignore' }), t).not.toThrow()
    // The total shown in the explanation is the total that is counted.
    const last = l.explain.find((s) => s.title === 'Parameters')!.steps.filter((s) => /Total|Trainable|Codebook/.test(s.label)).pop()!
    expect(last.result!.replace(/\\,/g, '')).toBe(String(l.trainable))
  })
})
