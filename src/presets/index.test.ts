import katex from 'katex'
import { describe, expect, it } from 'vitest'
import '../engine'
import { exportArchitecture, importArchitecture } from '../engine/io/json'
import { runArchitecture } from '../engine'
import fixtures from '../../tests/fixtures/torch.json'
import { PRESET_GROUPS, presets, referenceCnn } from './index'
import { workedExamples } from './examples'

describe('presets', () => {
  it('has the expected ids', () => {
    expect(presets.map((p) => p.id)).toEqual([
      'reference-cnn', 'lenet5', 'mlp',
      'bilstm',
      'transformer-full',
      'googlenet', 'resnet18', 'resnet50', 'efficientnet-b0',
      'yolov1', 'retinanet',
      'unet-2015', 'mask-rcnn',
      'vae-mnist', 'vqvae',
      'dcgan-generator', 'wgan-gp-critic', 'stylegan-synthesis-block',
      'dit-s2', 'ldm-sd15-unet', 'controlnet-sd15',
    ])
  })

  it('has exactly one worked demo per preset', () => {
    expect(workedExamples.map((e) => e.presetId).sort()).toEqual(presets.map((p) => p.id).sort())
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
    ['dcgan-generator', 3_576_704, [16, 3, 64, 64]],
    ['wgan-gp-critic', 2_765_568, [16, 1, 1, 1]],
    ['stylegan-synthesis-block', 2_296_069, [4, 3, 128, 128]],
    ['dit-s2', 32_865_056, [2, 8, 32, 32]],
    ['ldm-sd15-unet', 859_520_964, [1, 4, 64, 64]],
    ['controlnet-sd15', 361_279_120, [1, 4, 64, 64]],
  ] as const)('%s: %i params', (id, total, output) => {
    const r = runArchitecture(presets.find((p) => p.id === id)!.architecture)
    expect(r.totalTrainable).toBe(total)
    expect(r.output).toEqual(output)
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
    for (const id of ['vae-mnist', 'vqvae']) {
      const a = presets.find((p) => p.id === id)!.architecture
      expect(runArchitecture(a).output, id).toEqual(a.input)
    }
  })

  it('DiT: adding the fixed position table gives the totals of the paper', () => {
    const r = runArchitecture(presets.find((p) => p.id === 'dit-s2')!.architecture)
    const [, tokens, E] = r.layers[1].output!
    expect(r.totalTrainable + tokens * E).toBe(32_963_360)
  })

  it('reference-cnn computes (Conv2d is registered)', () => {
    const r = runArchitecture({ ...referenceCnn, layers: referenceCnn.layers.slice(0, 1) })
    expect(r.totalTrainable).toBe(9472)
  })
})
