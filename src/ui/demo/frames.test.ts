import { describe, expect, it } from 'vitest'
import { runArchitecture } from '@/engine'
import { presets } from '@/presets'
import { workedExamples } from '@/presets/examples'
import { keyIdeas } from '@/presets/key-ideas'
import { demoFrames } from './frames'

const frames = (id: string) => {
  const example = workedExamples.find((e) => e.presetId === id)!
  return demoFrames(example, runArchitecture(presets.find((p) => p.id === id)!.architecture), keyIdeas[id].loss)
}

describe('demoFrames', () => {
  it('goes input → layers → output → loss → backprop', () => {
    const all = frames('reference-cnn')
    expect(all[0].key).toBe('input')
    expect(all.slice(-3).map((f) => f.key)).toEqual(['output', 'loss', 'backprop'])
    expect(all.map((f) => f.phase).join()).toMatch(/^(forward,)+loss,backprop$/)
    expect(new Set(all.map((f) => f.key)).size).toBe(all.length)
  })
  it('uses the preceding network visual unless the storyboard specifies an input or skips layers', () => {
    for (const { presetId } of workedExamples) {
      const all = frames(presetId)
      const example = workedExamples.find((e) => e.presetId === presetId)!
      let previous = example.input.visual
      example.steps.forEach((s, i) => {
        const frame = all[i + 1]
        expect(frame.op, `${presetId}/${s.layerId}`).toBeTruthy()
        expect(frame.before).toBe(s.before ?? (frame.beforeShape ? undefined : previous))
        if (s.context) expect(frame.layerId).toBeNull()
        else previous = s.visual ?? previous
      })
    }
  })
  it('has no training stops without a loss or a training note', () => {
    const example = { ...workedExamples[0], training: undefined }
    expect(demoFrames(example, null).some((f) => f.phase !== 'forward')).toBe(false)
  })
})
