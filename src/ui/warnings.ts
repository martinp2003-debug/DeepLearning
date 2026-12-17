import type { LayerResult } from '@/engine'

/** Layers whose output is a feature map: channels, then positions. */
const isSpatial = (type: string) => /^(Conv|ConvTranspose|MaxPool|AvgPool|AdaptiveAvgPool)/.test(type)
const NONE: string[] = []

/**
 * Notes worth showing without opening the explanation. Linear on a (N, L, F) sequence is normal after an
 * Embedding or an encoder, so its "only the last dimension" note is kept for feature maps.
 */
export function shownWarnings(layers: (LayerResult | undefined)[], i: number): string[] {
  const l = layers[i]
  if (!l || l.warnings.length === 0) return NONE
  if (l.type === 'Linear' && l.input?.length === 3 && !layers.slice(0, i).some((x) => x && isSpatial(x.type))) return NONE
  return l.warnings
}
