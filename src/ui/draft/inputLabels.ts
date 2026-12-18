import { getLayerDef } from '@/engine'

/** Full names of the input dimension letters (shown as tooltips). */
export const DIM_NAMES: Record<string, string> = {
  N: 'batch size',
  C: 'channels',
  D: 'depth',
  H: 'height',
  W: 'width',
  L: 'sequence length',
  F: 'features',
}

/**
 * Letters for the input dimensions, from the rank and the first layer:
 * (N, L) token ids for an Embedding, (N, L, F) for recurrent/transformer inputs,
 * channels-first (N, C, …) otherwise.
 */
export function inputLabels(n: number, firstLayerType?: string): string[] {
  const def = firstLayerType ? getLayerDef(firstLayerType) : undefined
  const sequence = def?.category === 'recurrent' || def?.category === 'transformer'
  const base: Record<number, string[]> = {
    1: ['N'],
    2: def?.type === 'Embedding' ? ['N', 'L'] : ['N', 'F'],
    3: sequence ? ['N', 'L', 'F'] : ['N', 'C', 'L'],
    4: ['N', 'C', 'H', 'W'],
    5: ['N', 'C', 'D', 'H', 'W'],
  }
  return base[n] ?? Array.from({ length: n }, (_, i) => (i === 0 ? 'N' : `d${i}`))
}
