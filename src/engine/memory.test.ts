import { describe, expect, it } from 'vitest'
import { bytesFor, mbToMiB, mibToMB, toMB, toMiB } from './memory'

describe('memory', () => {
  it('reference CNN: 1 676 602 params = 6.706408 MB in FP32', () => {
    expect(toMB(bytesFor(1_676_602, 'fp32'))).toBeCloseTo(6.706408, 9)
  })
  it('MB vs MiB', () => {
    expect(toMiB(1_048_576)).toBe(1)
    expect(toMB(1_048_576)).toBeCloseTo(1.048576, 9)
    expect(mbToMiB(1)).toBeCloseTo(0.95367431640625, 12)
    expect(mibToMB(mbToMiB(42))).toBeCloseTo(42, 9)
  })
  it('bytes per dtype', () => {
    expect([bytesFor(10, 'fp64'), bytesFor(10, 'fp16'), bytesFor(10, 'bf16'), bytesFor(10, 'int8')]).toEqual([80, 20, 20, 10])
  })
})
