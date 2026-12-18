import { getLayerDef } from '@/engine'
import { styleOf } from './palette'

export interface CategoryStyle {
  label: string
  color: string
}

/** Sections of the layer picker. Keys match LayerDef.category, plus pooling, vision and generative (see categoryKey). */
export const CATEGORIES: Record<string, { label: string }> = {
  conv: { label: 'Convolution' },
  vision: { label: 'Vision blocks' },
  generative: { label: 'Generative & Diffusion' },
  pooling: { label: 'Pooling' },
  classic: { label: 'Classic' },
  recurrent: { label: 'Recurrent' },
  transformer: { label: 'Transformer' },
}
export const CATEGORY_ORDER = Object.keys(CATEGORIES)

const VISION = new Set(['BasicBlock', 'Bottleneck', 'InvertedResidual', 'Inception', 'FPN', 'RPN', 'RoIHeads', 'RetinaNetHead', 'YOLOv1Head', 'UNetClassic'])
const GENERATIVE = new Set(['VAEBottleneck', 'VectorQuantizer', 'StyleBlock', 'PatchEmbed', 'DiTConditioning', 'DiTBlock', 'DiTFinalLayer', 'UNet2D', 'ControlNet'])

/** Core convolution primitives in frequency-of-use order (the picker lists them this way). */
const CONV_ORDER = ['Conv2d', 'Conv1d', 'Conv3d', 'ConvTranspose2d', 'Upsample', 'ModulatedConv2d']
/** Position inside the layer's group: lower comes first, unlisted layers keep registry order after the listed ones. */
export const orderInGroup = (type: string): number => {
  const i = CONV_ORDER.indexOf(type)
  return i < 0 ? CONV_ORDER.length : i
}

/**
 * Picker section of a layer type. The engine files pooling, vision blocks and generative blocks under
 * conv; the picker gives each its own section.
 */
export const categoryKey = (type: string): string =>
  /Pool\dd$/.test(type) ? 'pooling' : VISION.has(type) ? 'vision' : GENERATIVE.has(type) ? 'generative' : (getLayerDef(type)?.category ?? '')

/** Picker section of a layer type, with the colour of its role (palette.ts), not of the section. */
export const categoryOf = (type: string): CategoryStyle => ({ label: CATEGORIES[categoryKey(type)]?.label ?? 'Other', color: styleOf(type).color })
