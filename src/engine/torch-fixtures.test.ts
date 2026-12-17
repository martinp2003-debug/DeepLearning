/**
 * Validates the engine against real PyTorch modules.
 * Fixtures come from `python3 scripts/torch_ref.py` (see docs/ARCHITECTURE.md).
 */
import { describe, expect, it } from 'vitest'
import data from '../../tests/fixtures/torch.json'
import { runArchitecture } from './index'
import type { Architecture } from './types'

interface Fixture {
  name: string
  architecture: Architecture
  expected: {
    output: number[]
    total_trainable: number
    total_non_trainable: number
    layers: { output: number[]; trainable: number; non_trainable: number }[]
  }
}

const cases = data.cases as unknown as Fixture[]

describe(`PyTorch ${data.torch_version} fixtures`, () => {
  it.each(cases.map((c) => [c.name, c] as const))('%s', (_name, c) => {
    const r = runArchitecture(c.architecture)
    expect(r.errors).toEqual([])
    expect(r.layers.map((l) => ({ output: l.output, trainable: l.trainable, non_trainable: l.nonTrainable }))).toEqual(
      c.expected.layers,
    )
    expect(r.output).toEqual(c.expected.output)
    expect(r.totalTrainable).toBe(c.expected.total_trainable)
    expect(r.totalNonTrainable).toBe(c.expected.total_non_trainable)
  })
})
