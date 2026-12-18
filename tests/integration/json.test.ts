import { describe, expect, it } from 'vitest'
import { exportArchitecture, importArchitecture, KNOWN_LAYER_TYPES } from '@/engine/io/json'
import '@/engine' // registers the built-in layers
import { referenceCnn } from '@/presets'

const valid = {
  version: 1,
  framework: 'pytorch',
  input: [1, 3, 32, 32],
  layers: [{ id: 'a', type: 'Conv2d', params: { out_channels: 8 } }],
}
const imp = (o: unknown) => importArchitecture(JSON.stringify(o))

describe('JSON import/export', () => {
  it('round-trips the reference CNN', () => {
    const r = importArchitecture(exportArchitecture(referenceCnn))
    expect(r.ok).toBe(true)
    if (!r.ok) return
    expect(r.architecture.input).toEqual(referenceCnn.input)
    expect(r.architecture.layers.map((l) => [l.id, l.type])).toEqual(referenceCnn.layers.map((l) => [l.id, l.type]))
    expect(r.architecture.layers[0].params).toMatchObject(referenceCnn.layers[0].params)
  })

  it('exports pretty JSON with stable key order', () => {
    const s = exportArchitecture(referenceCnn)
    expect(s).toContain('\n  "version": 1')
    expect(Object.keys(JSON.parse(s))).toEqual(['version', 'name', 'framework', 'input', 'layers'])
  })

  it('never throws on invalid JSON', () => {
    expect(importArchitecture('{nope')).toMatchObject({ ok: false })
    expect(importArchitecture('null')).toMatchObject({ ok: false })
    expect(importArchitecture('[]')).toMatchObject({ ok: false })
  })

  it('validates version, framework and input', () => {
    expect(imp({ ...valid, version: 2 })).toMatchObject({ ok: false })
    expect(imp({ ...valid, framework: 'jax' })).toMatchObject({ ok: false })
    expect(imp({ ...valid, input: [1, 0, 3] })).toMatchObject({ ok: false })
    expect(imp({ ...valid, input: [1, 2.5] })).toMatchObject({ ok: false })
    expect(imp({ ...valid, input: [1, Number.MAX_SAFE_INTEGER + 1] })).toMatchObject({ ok: false })
    expect(imp({ ...valid, input: [] })).toMatchObject({ ok: false })
    expect(imp({ ...valid, layers: 'x' })).toMatchObject({ ok: false })
  })

  it('reports unknown layer types', () => {
    const r = imp({ ...valid, layers: [{ id: 'a', type: 'Warp', params: {} }] })
    expect(r.ok).toBe(false)
    if (!r.ok) expect(r.errors[0]).toMatch(/Warp/)
  })

  it('regenerates missing and duplicate ids without collisions', () => {
    const r = imp({
      ...valid,
      layers: [
        { id: 'l1', type: 'ReLU', params: {} },
        { type: 'ReLU', params: {} },
        { id: 'l1', type: 'Tanh', params: {} },
      ],
    })
    expect(r.ok).toBe(true)
    if (!r.ok) return
    const ids = r.architecture.layers.map((l) => l.id)
    expect(new Set(ids).size).toBe(3)
    expect(ids[0]).toBe('l1')
    expect(r.warnings.length).toBe(2)
  })

  it('validates params when the layer is registered (Conv2d)', () => {
    const r = imp({ ...valid, layers: [{ id: 'a', type: 'Conv2d', params: { out_channels: 0 } }] })
    expect(r.ok).toBe(false)
  })

  it('rejects non-object params and invalid values', () => {
    expect(imp({ ...valid, layers: [{ id: 'a', type: 'ReLU', params: 3 }] })).toMatchObject({ ok: false })
    expect(imp({ ...valid, layers: [{ id: 'a', type: 'ReLU', params: { x: { y: 1 } } }] })).toMatchObject({ ok: false })
  })

  it('KNOWN_LAYER_TYPES has no duplicates', () => {
    expect(new Set(KNOWN_LAYER_TYPES).size).toBe(KNOWN_LAYER_TYPES.length)
  })
})
