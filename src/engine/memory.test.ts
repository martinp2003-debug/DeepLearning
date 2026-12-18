import { describe, expect, it } from 'vitest'
import { bytesFor, estimateMemory, mbToMiB, mibToMB, toMB, toMiB } from './memory'

describe('memory', () => {
  it('reference CNN: 1 676 602 params = 6.706408 MB in FP32', () => {
    const r = estimateMemory({
      totalTrainable: 1_676_602, totalNonTrainable: 0, inputElements: 786_432, totalActivationElements: 23_584_928,
    }, { optimizer: 'adam' })
    expect(toMB(r.weights)).toBeCloseTo(6.706408, 9)
    expect(toMB(r.gradients)).toBeCloseTo(6.706408, 9)
    expect(toMB(r.optimizerState)).toBeCloseTo(13.412816, 9)
    expect(r.savedActivations).toBe(94_339_712)
    expect(r.inferenceTotal).toBe(104_191_848)
    expect(r.trainingTotal).toBe(121_165_344)
  })
  const tiny = { totalTrainable: 10, totalNonTrainable: 4, inputElements: 3, totalActivationElements: 20 }
  it('SGD and momentum allocate zero or one state tensor per trainable parameter', () => {
    expect(estimateMemory(tiny).trainingTotal).toBe(176)
    expect(estimateMemory(tiny, { optimizer: 'momentum' }).trainingTotal).toBe(216)
    expect(estimateMemory(tiny, { optimizer: 'adamw', optimizerDtype: 'fp64' }).optimizerState).toBe(160)
  })
  it.each(['fp16', 'bf16'] as const)('uses %s working copies with FP32 master weights, gradients and states', (mixedPrecision) => {
    expect(estimateMemory(tiny, { mixedPrecision, optimizer: 'adamw', optimizerDtype: 'fp64' })).toMatchObject({
      weights: 28, gradients: 40, optimizerState: 80, masterWeights: 40, savedActivations: 40,
      inferenceActivations: 46, inferenceTotal: 74, trainingTotal: 228, stateDtype: 'fp32',
    })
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
