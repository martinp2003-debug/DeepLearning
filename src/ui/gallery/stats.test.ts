import { describe, expect, it } from 'vitest'
import { PRESET_GROUPS, presets } from '@/presets'
import { FAMILIES, compactCount, firstSentence, presetStats, sample } from './stats'

describe('model gallery stats', () => {
  it('every preset group belongs to exactly one gallery family', () => {
    const listed = FAMILIES.flatMap((f) => f.groups)
    expect([...listed].sort()).toEqual([...PRESET_GROUPS].sort())
  })

  it('formats parameter counts compactly', () => {
    expect(compactCount(25_557_032)).toBe('25.6 M')
    expect(compactCount(138_357_544)).toBe('138 M')
    expect(compactCount(61_706)).toBe('61.7 k')
    expect(compactCount(3_000_000)).toBe('3 M')
    expect(compactCount(512)).toBe('512')
  })

  it('keeps the first sentence of a description', () => {
    expect(firstSentence('A small classifier. It has 10 classes.')).toBe('A small classifier.')
    expect(firstSentence('Rates 3.5 out of 5. Next.')).toBe('Rates 3.5 out of 5.')
    expect(firstSentence('No full stop')).toBe('No full stop')
  })

  it('samples evenly and keeps both ends', () => {
    const s = sample([...Array(100).keys()], 5)
    expect(s).toHaveLength(5)
    expect(s[0]).toBe(0)
    expect(s[4]).toBe(99)
  })

  it('every preset gets a finite count, a bounded silhouette and a title the gallery can match', () => {
    const names = new Set<string | undefined>()
    for (const p of presets) {
      const st = presetStats(p)
      expect(st.params, p.id).toBeGreaterThan(0)
      expect(st.bars.length, p.id).toBeGreaterThan(0)
      expect(st.bars.length, p.id).toBeLessThanOrEqual(24)
      for (const b of st.bars) expect(b.height > 0 && b.height <= 1, p.id).toBe(true)
      expect(p.architecture.name, p.id).toBeTruthy()
      names.add(p.architecture.name)
    }
    expect(names.size).toBe(presets.length)
  })
})
