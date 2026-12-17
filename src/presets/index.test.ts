import { describe, expect, it } from 'vitest'
import '../engine'
import { exportArchitecture, importArchitecture } from '../engine/io/json'
import { runArchitecture } from '../engine'
import { presets } from './index'

describe('presets', () => {
  it('has the 8 expected ids', () => {
    expect(presets.map((p) => p.id)).toEqual([
      'reference-cnn', 'cnn-classifier', 'lenet5', 'mlp', 'lstm-stacked', 'bilstm', 'transformer-encoder', 'transformer-decoder',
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
    })
  }

  it('reference-cnn computes (Conv2d is registered)', () => {
    const ref = presets[0].architecture
    const r = runArchitecture({ ...ref, layers: ref.layers.slice(0, 1) })
    expect(r.totalTrainable).toBe(9472)
  })
})
