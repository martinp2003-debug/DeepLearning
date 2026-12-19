import { describe, expect, it } from 'vitest'
import { presets } from '@/presets'
import { grid } from './synth'
import { workedExamples, type Grid, type Visual } from './index'

/** Every number a visual draws, its nested panels included. */
function numbers(v: Visual): number[] {
  const data = (gs: Grid[]) => gs.flatMap((g) => [...g.data])
  switch (v.kind) {
    case 'image': return data(v.channels)
    case 'maps': return data(v.maps)
    case 'vector': return [...v.values]
    case 'vectors': return v.rows.flatMap((r) => [...r.values])
    case 'probs': return v.items.map((i) => i.p)
    case 'tokens': return v.weights ?? []
    case 'attention': return [...v.weights.data]
    case 'overlay':
      return [
        ...data(v.base), ...(v.regions ?? []).flatMap((r) => [...r.mask.data]),
        ...(v.lattice ? [v.lattice.cols, v.lattice.rows, ...(v.lattice.active ?? []).flat(), ...(v.lattice.heat?.data ?? [])] : []),
        ...(v.boxes ?? []).flatMap((b) => [b.x, b.y, b.w, b.h, b.score ?? 0]),
      ]
    case 'latent':
      return v.space === 'gaussian'
        ? [v.mu, v.sigma, v.z, ...(v.samples ?? []), ...(v.others ?? []).flatMap((o) => [o.mu, o.sigma])].flat()
        : [...v.codes.flat(), ...v.vectors.flatMap((q) => [...q.at, q.code])]
    case 'flow':
      switch (v.diagram) {
        case 'residual': return data([v.x, v.fx, v.sum])
        case 'branches': return [...data([v.input, ...v.branches.map((b) => b.map)]), ...v.branches.map((b) => b.channels)]
        case 'skips': return data([...v.levels.flatMap((l) => [l.down, l.up]), v.bottom.map])
        case 'bidirectional': return [...v.forward, ...v.backward, v.link?.from ?? 0, v.link?.to ?? 0, v.verdict?.p ?? 0]
        case 'generation': return [...v.predicted.map((q) => q.p), v.current ?? 0]
      }
      break
    case 'compare': return [...numbers(v.left.visual), ...numbers(v.right.visual)]
    case 'strip': return v.frames.flatMap((f) => numbers(f.visual))
  }
  throw new Error('Unknown visual')
}

/** What would draw wrongly even with finite numbers: sizes that disagree, references to nothing, fractions out of range. */
function problems(v: Visual): string[] {
  const out: string[] = []
  const check = (ok: boolean, message: string) => { if (!ok) out.push(`${v.kind}: ${message}`) }
  const unit = (n: number) => n >= 0 && n <= 1
  const gridOk = (g: Grid, name: string) => check(g.w > 0 && g.h > 0 && g.data.length === g.w * g.h, `${name} has ${g.data.length} values for ${g.w}×${g.h}`)
  const picture = (channels: Grid[], name: string) => {
    check(channels.length === 1 || channels.length === 3, `${name} needs 1 or 3 channels, not ${channels.length}`)
    channels.forEach((g) => gridOk(g, name))
    check(channels.every((g) => g.w === channels[0].w && g.h === channels[0].h), `the channels of ${name} differ in size`)
  }
  switch (v.kind) {
    case 'image': picture(v.channels, 'channels'); break
    case 'maps':
      check(v.maps.length > 0 && v.maps.length <= v.total, `${v.maps.length} maps shown of ${v.total}`)
      v.maps.forEach((g) => gridOk(g, 'a map'))
      break
    case 'vector': check(v.values.length > 0, 'is empty'); break
    case 'vectors': check(v.rows.length > 0 && v.rows.every((r) => r.values.length > 0), 'has an empty row'); break
    case 'probs':
      check(v.items.every((i) => unit(i.p)), 'a probability is not in 0..1')
      check(v.target === undefined || v.items.some((i) => i.label === v.target), `target "${v.target}" is not an item`)
      break
    case 'tokens': check(!v.weights || v.weights.length === v.tokens.length, 'needs one weight per token'); break
    case 'attention':
      gridOk(v.weights, 'weights')
      check(v.weights.w === v.cols.length && v.weights.h === v.rows.length, 'labels and weights differ in size')
      break
    case 'overlay': {
      picture(v.base, 'base')
      v.regions?.forEach((r) => { gridOk(r.mask, 'a mask'); check([...r.mask.data].every(unit), 'a mask value is not in 0..1') })
      v.boxes?.forEach((b) => {
        check(unit(b.x) && unit(b.y) && b.w > 0 && b.h > 0 && b.x + b.w <= 1.0001 && b.y + b.h <= 1.0001, `box "${b.label ?? ''}" leaves the picture`)
        check(b.score === undefined || unit(b.score), 'a score is not in 0..1')
      })
      const l = v.lattice
      if (l) {
        check(l.cols > 0 && l.rows > 0, 'the lattice is empty')
        check((l.active ?? []).every(([x, y]) => Number.isInteger(x) && Number.isInteger(y) && x >= 0 && y >= 0 && x < l.cols && y < l.rows), 'an active cell is outside the lattice')
        if (l.heat) check(l.heat.w === l.cols && l.heat.h === l.rows && [...l.heat.data].every(unit), 'heat needs one 0..1 value per cell')
      }
      break
    }
    case 'latent':
      if (v.space === 'gaussian') check([v, ...(v.others ?? [])].every((c) => c.sigma.every((s) => s > 0)), 'a spread must be positive')
      else check(v.codes.length > 0 && v.vectors.every((q) => Number.isInteger(q.code) && q.code >= 0 && q.code < v.codes.length), 'a vector snaps to a missing code')
      break
    case 'flow':
      switch (v.diagram) {
        case 'residual': [v.x, v.fx, v.sum].forEach((g) => gridOk(g, 'a map')); break
        case 'branches':
          check(v.branches.length >= 2 && v.branches.length <= 5, 'needs 2 to 5 branches')
          ;[v.input, ...v.branches.map((b) => b.map)].forEach((g) => gridOk(g, 'a map'))
          break
        case 'skips':
          check(v.levels.length >= 1 && v.levels.length <= 4, 'needs 1 to 4 levels')
          ;[v.bottom.map, ...v.levels.flatMap((l) => [l.down, l.up])].forEach((g) => gridOk(g, 'a map'))
          break
        case 'bidirectional': {
          const n = v.tokens.length
          check(n > 0 && v.forward.length === n && v.backward.length === n, 'needs one state per token and direction')
          check([...v.forward, ...v.backward].every((s) => Math.abs(s) <= 1), 'a state is not in -1..1')
          check(!v.link || [v.link.from, v.link.to].every((i) => Number.isInteger(i) && i >= 0 && i < n), 'the link points to a missing token')
          check(!v.verdict || unit(v.verdict.p), 'the verdict is not in 0..1')
          break
        }
        case 'generation':
          check(v.predicted.length === v.shifted.length, 'needs one prediction per target position')
          check(v.predicted.every((q) => unit(q.p)), 'a probability is not in 0..1')
          check(v.current === undefined || (Number.isInteger(v.current) && v.current >= 0 && v.current < v.shifted.length), 'the current position does not exist')
          break
      }
      break
    case 'compare': out.push(...problems(v.left.visual), ...problems(v.right.visual)); break
    case 'strip':
      check(v.frames.length >= 2 && v.frames.length <= 5, 'needs 2 to 5 frames')
      out.push(...v.frames.flatMap((f) => problems(f.visual)))
      break
  }
  return out
}

describe('worked examples', () => {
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
        for (const op of [...ex.steps.map((s) => s.op), ex.training?.op]) expect(op?.length ?? 0).toBeLessThanOrEqual(28)
      })
      it('builds every visual, deterministically, with finite numbers and valid references', () => {
        const builders = [ex.input.visual, ...ex.steps.flatMap((s) => [s.before, s.visual]), ex.outputVisual, ex.training?.visual].filter(Boolean) as (() => Visual)[]
        for (const b of builders) {
          const v = b()
          expect(JSON.stringify(numbers(v))).toBe(JSON.stringify(numbers(b())))
          expect(numbers(v).every(Number.isFinite)).toBe(true)
          expect(problems(v)).toEqual([])
        }
      })
    })
  }
})

// The checks above only mean something if they catch mistakes, for kinds no example uses yet too.
describe('visual checks', () => {
  const g = grid(4, 4, (x) => x / 4)
  const picture: Visual = { kind: 'image', channels: [g] }
  const good: Visual[] = [
    { kind: 'overlay', base: [g], boxes: [{ x: 0.1, y: 0.1, w: 0.5, h: 0.5, label: 'cat', score: 0.9 }], regions: [{ mask: g }], lattice: { cols: 7, rows: 7, active: [[6, 6]] } },
    { kind: 'compare', left: { label: 'real', visual: picture }, right: { label: 'fake', visual: picture }, relation: 'versus' },
    { kind: 'strip', frames: [{ label: 't = 900', visual: picture }, { label: 't = 0', visual: picture }] },
    { kind: 'latent', space: 'gaussian', mu: [0, 1], sigma: [0.2, 0.3], z: [0.1, 1.1], others: [{ mu: [1, 1], sigma: [1, 1], label: '8' }] },
    { kind: 'latent', space: 'codebook', codes: [[0, 0], [1, 1]], vectors: [{ at: [0.2, 0.1], code: 0 }] },
    { kind: 'flow', diagram: 'residual', x: g, fx: g, sum: g },
    { kind: 'flow', diagram: 'branches', input: g, branches: [{ label: '1×1', map: g, channels: 64 }, { label: '3×3', map: g, channels: 128 }] },
    { kind: 'flow', diagram: 'skips', levels: [{ label: '64', down: g, up: g }], bottom: { label: '128', map: g } },
    { kind: 'flow', diagram: 'bidirectional', tokens: ['not', 'bad'], forward: [-0.2, 0.6], backward: [0.6, -0.8], link: { from: 0, to: 1, label: 'flips' } },
    { kind: 'flow', diagram: 'generation', source: ['cat'], shifted: ['<s>'], predicted: [{ token: 'chat', p: 0.9 }], current: 0 },
  ]
  it('accept a valid visual of every composite kind', () => {
    for (const v of good) {
      expect(problems(v)).toEqual([])
      expect(numbers(v).length).toBeGreaterThan(0)
      expect(numbers(v).every(Number.isFinite)).toBe(true)
    }
  })
  it('reject broken references and sizes', () => {
    const bad: Visual[] = [
      { kind: 'image', channels: [g, g] },
      { kind: 'probs', items: [{ label: 'cat', p: 1 }], target: 'dog' },
      { kind: 'overlay', base: [g], boxes: [{ x: 0.8, y: 0, w: 0.5, h: 0.5 }] },
      { kind: 'overlay', base: [g], lattice: { cols: 2, rows: 2, active: [[2, 0]] } },
      { kind: 'strip', frames: [{ label: 'alone', visual: picture }] },
      { kind: 'latent', space: 'codebook', codes: [[0, 0]], vectors: [{ at: [0, 0], code: 1 }] },
      { kind: 'flow', diagram: 'bidirectional', tokens: ['a', 'b'], forward: [0], backward: [0, 0] },
      { kind: 'flow', diagram: 'generation', source: ['a'], shifted: ['<s>'], predicted: [] },
    ]
    for (const v of bad) expect(problems(v)).not.toEqual([])
  })
})
