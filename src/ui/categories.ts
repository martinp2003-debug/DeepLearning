import { getLayerDef } from '@/engine'

export interface CategoryStyle {
  label: string
  color: string
}

/** Excalidraw-like pastel palette. Keys match LayerDef.category, plus pooling (see categoryKey). */
export const CATEGORIES: Record<string, CategoryStyle> = {
  conv: { label: 'Convolution', color: '#a5d8ff' },
  vision: { label: 'Vision blocks', color: '#99e9f2' },
  generative: { label: 'Generative & Diffusion', color: '#fcc2d7' },
  pooling: { label: 'Pooling', color: '#b2f2bb' },
  classic: { label: 'Classic', color: '#ffec99' },
  recurrent: { label: 'Recurrent', color: '#ffc9c9' },
  transformer: { label: 'Transformer', color: '#d0bfff' },
}
export const CATEGORY_ORDER = Object.keys(CATEGORIES)
const FALLBACK: CategoryStyle = { label: 'Other', color: '#dee2e6' }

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
 * conv; the picker gives each its own section and colour.
 */
export const categoryKey = (type: string): string =>
  /Pool\dd$/.test(type) ? 'pooling' : VISION.has(type) ? 'vision' : GENERATIVE.has(type) ? 'generative' : (getLayerDef(type)?.category ?? '')

export const categoryOf = (type: string): CategoryStyle => CATEGORIES[categoryKey(type)] ?? FALLBACK
