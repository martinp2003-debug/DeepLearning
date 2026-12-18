import katex from 'katex'
import { describe, expect, it } from 'vitest'
import '../engine'
import { exportArchitecture, importArchitecture } from '../engine/io/json'
import { runArchitecture } from '../engine'
import fixtures from '../../tests/fixtures/torch.json'
import { PRESET_GROUPS, presets } from './index'

describe('presets', () => {
  it('has the expected ids', () => {
    expect(presets.map((p) => p.id)).toEqual([
      'reference-cnn', 'cnn-classifier', 'lenet5', 'mlp', 'lstm-stacked', 'bilstm', 'transformer-encoder', 'transformer-decoder',
      'transformer-full', 'transformer-base-vaswani',
      'alexnet', 'vgg16', 'googlenet', 'resnet18', 'resnet50', 'resnext50-32x4d', 'se-resnet50', 'mobilenet-v2', 'efficientnet-b0',
      'faster-rcnn', 'yolov1', 'retinanet', 'fpn', 'unet-2015', 'mask-rcnn',
      'ae-mnist', 'vae-mnist', 'vqvae',
      'dcgan-generator', 'dcgan-discriminator', 'wgan-critic', 'wgan-gp-critic', 'stylegan-mapping', 'stylegan-synthesis-block',
      'dit-s2', 'dit-xl2', 'ldm-sd15-unet', 'controlnet-sd15',
    ])
  })

  it('every menu group has presets, listed together', () => {
    const order = presets.map((p) => PRESET_GROUPS.indexOf(p.group))
    expect(order).toEqual([...order].sort((a, b) => a - b))
    expect(new Set(order).size).toBe(PRESET_GROUPS.length)
  })

  it('every generative preset states its training objective or mechanism, in valid KaTeX', () => {
    for (const p of presets.filter((x) => x.group.startsWith('Generative'))) {
      expect(p.objective, p.id).toBeTruthy()
      expect(() => katex.renderToString(p.objective!, { throwOnError: true }), p.id).not.toThrow()
    }
  })

  for (const p of presets) {
    describe(p.id, () => {
      it('has unique layer ids and a name/description', () => {
        const ids = p.architecture.layers.map((l) => l.id)
        expect(new Set(ids).size).toBe(ids.length)
        expect(p.name.length).toBeGreaterThan(0)
        expect(p.description.length).toBeGreaterThan(0)
      })
      it('survives export → import without errors', () => {
        const r = importArchitecture(exportArchitecture(p.architecture))
        expect(r.ok).toBe(true)
        if (r.ok) expect(r.architecture.layers.map((l) => l.id)).toEqual(p.architecture.layers.map((l) => l.id))
      })
      it('computes without error, also after a JSON round trip', () => {
        const direct = runArchitecture(p.architecture)
        expect(direct.errors).toEqual([])
        const r = importArchitecture(exportArchitecture(p.architecture))
        expect(r.ok && runArchitecture(r.architecture).totalTrainable).toBe(direct.totalTrainable)
      })
    })
  }

  // Totals checked with torch: same models in tests/fixtures/torch.json.
  it.each([
    ['transformer-full', 10_660_624, [16, 48, 10000]],
    ['transformer-base-vaswani', 82_065_544, [16, 64, 37000]],
    ['dcgan-generator', 3_576_704, [16, 3, 64, 64]],
    ['dcgan-discriminator', 2_765_568, [16, 1, 1, 1]],
    ['wgan-critic', 2_765_568, [16, 1, 1, 1]],
    ['wgan-gp-critic', 2_765_568, [16, 1, 1, 1]],
    ['stylegan-mapping', 2_101_248, [16, 512]],
    ['stylegan-synthesis-block', 2_296_069, [4, 3, 128, 128]],
    ['dit-s2', 32_865_056, [2, 8, 32, 32]],
    ['dit-xl2', 674_834_720, [2, 8, 32, 32]],
    ['ldm-sd15-unet', 859_520_964, [1, 4, 64, 64]],
    ['controlnet-sd15', 361_279_120, [1, 4, 64, 64]],
  ] as const)('%s: %i params', (id, total, output) => {
    const r = runArchitecture(presets.find((p) => p.id === id)!.architecture)
    expect(r.totalTrainable).toBe(total)
    expect(r.output).toEqual(output)
  })

  it('transformer-base-vaswani: the shared-matrix count quoted in its description', () => {
    const p = presets.find((x) => x.id === 'transformer-base-vaswani')!
    const [embedding, , transformer] = runArchitecture(p.architecture).layers
    expect(embedding.trainable + transformer.trainable).toBe(63_084_544)
    expect(p.description).toContain('63 084 544')
  })

  // Same architectures in scripts/torch_ref.py: a preset and its torch twin must not drift apart.
  it.each(presets.filter((p) => p.group.startsWith('Generative')).map((p) => [p.id, p] as const))('%s matches its torch fixture', (id, p) => {
    const twin = fixtures.cases.find((c) => c.name.endsWith(`(preset ${id})`))
    expect(twin).toBeDefined()
    const r = runArchitecture(p.architecture)
    expect(p.architecture.input).toEqual(twin!.architecture.input)
    expect(r.layers.map((l) => [l.type, l.output, l.trainable, l.nonTrainable])).toEqual(
      twin!.expected.layers.map((l, i) => [twin!.architecture.layers[i].type, l.output, l.trainable, l.non_trainable]),
    )
  })

  it('auto-encoders rebuild the shape of their input', () => {
    for (const id of ['ae-mnist', 'vae-mnist', 'vqvae']) {
      const a = presets.find((p) => p.id === id)!.architecture
      expect(runArchitecture(a).output, id).toEqual(a.input)
    }
  })

  it('DiT: adding the fixed position table gives the totals of the paper', () => {
    for (const [id, total] of [['dit-s2', 32_963_360], ['dit-xl2', 675_129_632]] as const) {
      const r = runArchitecture(presets.find((p) => p.id === id)!.architecture)
      const [, tokens, E] = r.layers[1].output!
      expect(r.totalTrainable + tokens * E).toBe(total)
    }
  })

  it('transformer-decoder is GPT-style decoder-only: no cross-attention or norm3 is counted', () => {
    const p = presets.find((x) => x.id === 'transformer-decoder')!
    const layer = p.architecture.layers.find((l) => l.id === 'decoder')!
    expect(layer.params.cross_attention).toBe(false)
    const decoder = runArchitecture(p.architecture).layers.find((l) => l.id === 'decoder')!
    const names = decoder.params.map((g) => g.name)
    expect(names.some((x) => x.includes('multihead_attn') || x.includes('norm3'))).toBe(false)
    // per layer: self-attention 263 168 + FFN 525 568 + 2 LayerNorm 1 024, two layers
    expect(decoder.trainable).toBe(2 * (263_168 + 525_568 + 1_024))
  })

  it('reference-cnn computes (Conv2d is registered)', () => {
    const ref = presets[0].architecture
    const r = runArchitecture({ ...ref, layers: ref.layers.slice(0, 1) })
    expect(r.totalTrainable).toBe(9472)
  })
})
