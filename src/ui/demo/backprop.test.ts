import { describe, expect, it } from 'vitest'
import { arrivalMs, BUMP_MS, flash, spring, sweepMs, SWELL } from './backprop'

describe('backprop wave', () => {
  const times = Array.from({ length: BUMP_MS + 200 }, (_, i) => i)
  it('swells once to its peak, bounces, and comes back exactly to rest', () => {
    const values = times.map(spring)
    expect(Math.max(...values)).toBeCloseTo(1, 2)
    expect(Math.min(...values)).toBeLessThan(0) // elastic: it overshoots its rest size
    expect(Math.min(...values)).toBeGreaterThan(-0.5)
    expect([spring(-10), spring(0), spring(BUMP_MS), spring(BUMP_MS + 500)]).toEqual([0, 0, 0, 0])
    expect(Math.abs(spring(BUMP_MS - 1))).toBeLessThan(0.01) // no visible jump at the end
  })
  it('flashes between 0 and 1', () => {
    for (const t of times) expect(flash(t)).toBeGreaterThanOrEqual(0)
    expect(Math.max(...times.map(flash))).toBeCloseTo(1, 2)
  })
  it('moves trainable blocks clearly more than the others', () => {
    expect(1 + SWELL.trainable).toBeGreaterThanOrEqual(1.12)
    expect(1 + SWELL.trainable).toBeLessThanOrEqual(1.18)
    expect(SWELL.passive).toBeLessThan(SWELL.trainable / 2)
  })
  it('reaches the output first and the input last', () => {
    const d = sweepMs(10)
    const at = [20, 12, 5, 0].map((x) => arrivalMs(x, 20, 0, d))
    expect(at).toEqual([...at].sort((a, b) => a - b))
    expect(at[0]).toBe(0)
    expect(at[3]).toBe(d)
    expect(arrivalMs(3, 3, 3, d)).toBe(0)
  })
})
