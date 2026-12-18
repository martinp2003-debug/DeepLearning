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

describe('placeLabels in a diagram (room)', () => {
  const area = { l: 0, t: 0, r: 400, b: 300 }

  it('uses the slot above when a block lies below', () => {
    const item = { ...label(200), above: { x: 200, y: 60 } }
    const [p] = placeLabels([item], { avoid: [{ l: 150, r: 250, t: 104, b: 290 }], area })
    expect(p).toEqual({ x: 160, y: 60 - 6 - 30, leader: null })
  })

  it('stays inside the visible area when it can', () => {
    const [p] = placeLabels([{ ...label(200), below: { x: 200, y: 290 }, above: { x: 200, y: 200 } }], { avoid: [], area })
    expect(p.y).toBe(200 - 6 - 30)
  })

  it('still places every label when no slot is free of blocks', () => {
    const out = placeLabels([label(200), label(200)], { avoid: [{ l: -999, r: 999, t: -999, b: 999 }], area })
    expect(overlap(rect(out[0]), rect(out[1]))).toBe(false)
  })
})

describe('placement order in a diagram', () => {
  it('the label with the fewest clear slots chooses first', () => {
    const area = { l: 0, t: 0, r: 400, b: 300 }
    // B has a single clear slot (straight below); A, listed first, can also move left or above.
    const a = label(140)
    const b = label(200)
    const avoid = [{ l: 158, r: 400, t: 0, b: 99 }, { l: 244, r: 400, t: 99, b: 300 }]
    const out = placeLabels([a, b], { avoid, area })
    expect(out[1].leader).toBeNull()
    expect(out[0].leader).toBeNull()
    expect(overlap(rect(out[0]), rect(out[1]))).toBe(false)
  })
})
