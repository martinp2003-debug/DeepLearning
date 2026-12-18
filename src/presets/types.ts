import type { Architecture } from '@/engine'

/** Sections of the Presets menu, in display order. */
export const PRESET_GROUPS = [
  'Classification',
  'Sequences',
  'Transformers',
  'Classification · CNNs',
  'Detection',
  'Segmentation',
  'Generative · auto-encoders',
  'Generative · GANs',
  'Generative · diffusion',
] as const

export type PresetGroup = (typeof PRESET_GROUPS)[number]

export interface Preset {
  id: string
  name: string
  group: PresetGroup
  description: string
  /** KaTeX: the one formula that explains how the model is trained, or how its key block works. */
  objective: string
  architecture: Architecture
}
