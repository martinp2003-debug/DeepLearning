import { describe, expect, it } from 'vitest'
import { presets } from '@/presets'
import { workedExamples, type Visual } from './index'

function numbers(v: Visual): number[] {
  switch (v.kind) {
    case 'image': return v.channels.flatMap((g) => [...g.data])
    case 'maps': return v.maps.flatMap((g) => [...g.data])
    case 'vector': return [...v.values]
    case 'vectors': return v.rows.flatMap((r) => [...r.values])
    case 'probs': return v.items.map((i) => i.p)
    case 'tokens': return v.weights ?? []
    case 'attention': return [...v.weights.data]
  }
}

describe('worked examples', () => {
  it('have unique preset ids', () => {
    const ids = workedExamples.map((e) => e.presetId)
    expect(new Set(ids).size).toBe(ids.length)
  })

  for (const ex of workedExamples) {
    describe(ex.presetId, () => {
      const preset = presets.find((p) => p.id === ex.presetId)
      it('refers to an existing preset', () => expect(preset).toBeDefined())
      it('steps refer to layers of the preset, in order', () => {
        const ids = preset!.architecture.layers.map((l) => l.id)
        const idx = ex.steps.map((s) => ids.indexOf(s.layerId))
        expect(idx.every((i) => i >= 0)).toBe(true)
        const keys = ex.steps.map((s) => `${s.layerId}/${s.part ?? ''}`)
        expect(new Set(keys).size).toBe(keys.length)
        for (const s of ex.steps) if (s.shape) expect(s.part).toBeDefined()
        expect([...idx].sort((a, b) => a - b)).toEqual(idx)
      })
      it('has short texts', () => {
        expect(ex.title.length).toBeLessThanOrEqual(60)
        for (const s of ex.steps) expect(s.text.length).toBeLessThanOrEqual(320)
      })
      it('builds every visual, deterministically, with finite numbers', () => {
        const builders = [ex.input.visual, ...ex.steps.map((s) => s.visual)].filter(Boolean) as (() => Visual)[]
        for (const b of builders) {
          const v = b()
          expect(JSON.stringify(numbers(v))).toBe(JSON.stringify(numbers(b())))
          expect(numbers(v).every(Number.isFinite)).toBe(true)
        }
      })
    })
  }
})
