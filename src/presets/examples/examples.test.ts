/// <reference types="node" />
import { describe, expect, it } from 'vitest'
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { presets } from '@/presets'
import { workedExamples } from './index'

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
        expect([...idx].sort((a, b) => a - b)).toEqual(idx)
      })
      it('has short texts and existing assets', () => {
        expect(ex.title.length).toBeLessThanOrEqual(60)
        for (const s of ex.steps) expect(s.text.length).toBeLessThanOrEqual(320)
        for (const a of [ex.input.asset, ...ex.steps.map((s) => s.asset)].filter(Boolean) as string[]) {
          expect(a.startsWith('/examples/')).toBe(true)
          expect(existsSync(join(process.cwd(), 'public', a))).toBe(true)
        }
      })
    })
  }
})
