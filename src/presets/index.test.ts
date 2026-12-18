import { describe, expect, it } from 'vitest'
import '../engine'
import { exportArchitecture, importArchitecture } from '../engine/io/json'
import { runArchitecture } from '../engine'
import { presets } from './index'

describe('presets', () => {
  it('has the expected ids', () => {
    expect(presets.map((p) => p.id)).toEqual([
      'reference-cnn', 'cnn-classifier', 'lenet5', 'mlp', 'lstm-stacked', 'bilstm', 'transformer-encoder', 'transformer-decoder',
      'transformer-full', 'transformer-base-vaswani',
    ])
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

  it('reference-cnn computes (Conv2d is registered)', () => {
    const ref = presets[0].architecture
    const r = runArchitecture({ ...ref, layers: ref.layers.slice(0, 1) })
    expect(r.totalTrainable).toBe(9472)
  })
})
