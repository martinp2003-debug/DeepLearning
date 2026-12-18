import type { Architecture } from '@/engine'
import { presets } from '@/presets'
import { exampleFor, type WorkedExample } from '@/presets/examples'

export interface ExampleMatch {
  example: WorkedExample
  /** True when the committed hyperparameters differ from the preset the demo was written for. */
  modified: boolean
}

/**
 * The demo of the preset the committed architecture comes from (same layer ids and types, in order).
 * Several presets can share a structure (e.g. Transformer and Vaswani base): an exact match on
 * input and hyperparameters wins, otherwise the first structural match.
 */
export function findExample(arch: Architecture | null | undefined): ExampleMatch | null {
  if (!arch) return null
  let fallback: ExampleMatch | null = null
  for (const p of presets) {
    const a = p.architecture
    if (a.layers.length !== arch.layers.length) continue
    if (!a.layers.every((l, i) => l.id === arch.layers[i].id && l.type === arch.layers[i].type)) continue
    const example = exampleFor(p.id)
    if (!example) continue
    const modified =
      JSON.stringify(a.input) !== JSON.stringify(arch.input) ||
      a.layers.some((l, i) => Object.entries(l.params).some(([k, v]) => JSON.stringify(arch.layers[i].params[k]) !== JSON.stringify(v)))
    if (!modified) return { example, modified }
    fallback ??= { example, modified }
  }
  return fallback
}
