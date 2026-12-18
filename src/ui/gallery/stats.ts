import { runArchitecture, type LayerResult } from '@/engine'
import { keyBlocksOf, type Preset, type PresetGroup } from '@/presets'
import { styleOf } from '../palette'

/** One bar of a model's silhouette: its colour and height in [0, 1]. */
export interface Bar {
  color: string
  height: number
}

/** Home shows four families: the menu's finer groups would leave rows with a single card. */
export const FAMILIES: { title: string; groups: PresetGroup[] }[] = [
  { title: 'Image classification', groups: ['Classification', 'Classification · CNNs'] },
  { title: 'Detection & segmentation', groups: ['Detection', 'Segmentation'] },
  { title: 'Sequences & Transformers', groups: ['Sequences', 'Transformers'] },
  { title: 'Generative', groups: ['Generative · auto-encoders', 'Generative · GANs', 'Generative · diffusion'] },
]

export interface PresetStats {
  params: number
  bars: Bar[]
}

const MAX_BARS = 24
const cache = new Map<string, PresetStats>()

/** Elements per sample: the batch dimension is left out so every model is compared on one input. */
function perSample(shape: number[] | null): number {
  if (!shape || shape.length === 0) return 0
  return shape.slice(1).reduce((a, b) => a * b, 1) || 1
}

/** Keeps at most `max` items, spread evenly, always with the first and last one. */
export function sample<T>(items: T[], max: number): T[] {
  if (items.length <= max) return items
  return Array.from({ length: max }, (_, i) => items[Math.round((i * (items.length - 1)) / (max - 1))])
}

/**
 * Silhouette of a network: one bar per top-level layer, as tall as the log of its output size, so a
 * VGG reads as a long descending ramp and a U-Net as a valley.
 */
export function barsOf(all: LayerResult[], keyBlocks: readonly string[]): Bar[] {
  const layers = all.filter((l) => l.output)
  const sizes = layers.map((l) => Math.log10(perSample(l.output) + 1))
  const top = Math.max(...sizes, 1)
  return sample(
    layers.map((l, i) => ({ color: styleOf(l.type, keyBlocks).color, height: Math.max(0.12, sizes[i] / top) })),
    MAX_BARS,
  )
}

/** Parameter count and silhouette of a preset. */
export function presetStats(preset: Preset): PresetStats {
  const hit = cache.get(preset.id)
  if (hit) return hit
  const run = runArchitecture(preset.architecture)
  const stats = { params: run.totalTrainable, bars: barsOf(run.layers, keyBlocksOf(preset)) }
  cache.set(preset.id, stats)
  return stats
}

/** 25 557 032 → "25.6 M", 61 706 → "61.7 k". */
export function compactCount(n: number): string {
  const units: [number, string][] = [[1e9, 'B'], [1e6, 'M'], [1e3, 'k']]
  for (const [size, unit] of units) {
    if (n >= size) {
      const v = n / size
      return `${v >= 100 ? Math.round(v) : v.toFixed(1).replace(/\.0$/, '')} ${unit}`
    }
  }
  return String(n)
}

/** The first sentence of a preset description, for the card. The full text stays in the preview. */
export function firstSentence(text: string): string {
  const m = /^.*?[.!?](?=\s|$)/.exec(text)
  return m ? m[0] : text
}
