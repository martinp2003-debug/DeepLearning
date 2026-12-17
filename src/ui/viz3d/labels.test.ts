import { describe, expect, it } from 'vitest'
import { placeLabels, type LabelInput } from './labels'

const label = (x: number, prio = 0): LabelInput => ({ below: { x, y: 100 }, above: { x, y: 20 }, w: 80, h: 30, prio })

const rect = (p: { x: number; y: number }, w = 80, h = 30) => ({ l: p.x, r: p.x + w, t: p.y, b: p.y + h })
const overlap = (a: ReturnType<typeof rect>, b: ReturnType<typeof rect>) => a.l < b.r && a.r > b.l && a.t < b.b && a.b > b.t

describe('placeLabels', () => {
  it('keeps a lone label right under its block, without a leader', () => {
    const [p] = placeLabels([label(200)])
    expect(p).toEqual({ x: 160, y: 106, leader: null })
  })

  it('never hides a label: colliding labels move to free slots', () => {
    const items = [label(200), label(220), label(240), label(260)]
    const out = placeLabels(items)
    expect(out).toHaveLength(4)
    for (let i = 0; i < out.length; i++)
      for (let j = i + 1; j < out.length; j++) expect(overlap(rect(out[i]), rect(out[j]))).toBe(false)
  })

  it('colliding labels stagger downwards with a leader line back to their block', () => {
    const out = placeLabels([label(200), label(210), label(220)])
    expect(out[0].y).toBe(106)
    expect(out[1].y).toBe(106 + 33) // next row down
    expect(out[1].leader).toEqual({ from: { x: 210, y: 100 }, to: { x: 210, y: 139 } })
    expect(out[2].y).toBe(106 + 66)
  })

  it('falls back to above the block once the rows below are full', () => {
    const out = placeLabels(Array.from({ length: 6 }, (_, i) => label(200 + i)))
    expect(out[5].y).toBe(20 - 6 - 30)
    expect(out[5].leader).toBeNull()
  })

  it('the selected label (higher priority) keeps the preferred slot', () => {
    const out = placeLabels([label(200), label(210, 2)])
    expect(out[1].y).toBe(106)
    expect(out[0].y).not.toBe(106)
  })
})
