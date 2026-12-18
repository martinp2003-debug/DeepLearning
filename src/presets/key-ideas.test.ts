import katex from 'katex'
import { describe, expect, it } from 'vitest'
import { keyIdeas } from './key-ideas'
import { presetInfo, presets } from './index'

describe('key ideas', () => {
  it('covers exactly the presets', () => {
    expect(Object.keys(keyIdeas).sort()).toEqual(presets.map((p) => p.id).sort())
  })

  it.each(presets.map((p) => [p.id, p] as const))('%s: short headline, valid formulas, blocks that exist in the model', (id, p) => {
    const idea = keyIdeas[id]
    expect(idea.headline.length).toBeLessThanOrEqual(115)
    expect(idea.terms.length).toBeGreaterThan(0)
    expect(!!idea.lossName).toBe(idea.formula === 'loss')
    for (const tex of [p.objective, ...idea.terms.map((t) => t.tex)])
      expect(() => katex.renderToString(tex, { throwOnError: true }), tex).not.toThrow()
    const types = p.architecture.layers.map((l) => l.type)
    for (const b of idea.blocks) expect(types).toContain(b)
  })

  it('finds a preset by the name of its network', () => {
    expect(presetInfo('YOLOv1')?.idea.blocks).toEqual(['YOLOv1Head'])
    expect(presetInfo('My network')).toBeNull()
    expect(presetInfo(undefined)).toBeNull()
  })
})
