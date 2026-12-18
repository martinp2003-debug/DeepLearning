import { categoryKey, CATEGORIES, type CategoryStyle } from '@/ui/categories'

/**
 * Extension-local layer grouping. The shared catalogue files 20 composite blocks under `conv`;
 * here we keep `Convolution` for core conv primitives (Conv2d first) and give vision and
 * generative blocks their own sections.
 */
export const EXT_CATEGORIES: Record<string, CategoryStyle> = {
  conv: CATEGORIES.conv,
  pooling: CATEGORIES.pooling,
  classic: CATEGORIES.classic,
  recurrent: CATEGORIES.recurrent,
  transformer: CATEGORIES.transformer,
  vision: { label: 'Vision blocks', color: '#99e9f2' },
  generative: { label: 'Generative & diffusion', color: '#fcc2d7' },
}
export const EXT_CATEGORY_ORDER = Object.keys(EXT_CATEGORIES)

const VISION = [
  'BasicBlock', 'Bottleneck', 'InvertedResidual', 'Inception', 'FPN', 'RPN',
  'RoIHeads', 'RetinaNetHead', 'YOLOv1Head', 'UNetClassic',
]
const GENERATIVE = [
  'VAEBottleneck', 'VectorQuantizer', 'StyleBlock', 'PatchEmbed', 'DiTConditioning',
  'DiTBlock', 'DiTFinalLayer', 'UNet2D', 'ControlNet',
]
const CONV_FIRST = ['Conv2d', 'Conv1d', 'Conv3d', 'ConvTranspose2d', 'Upsample', 'ModulatedConv2d']

export function extCategoryKey(type: string): string {
  if (VISION.includes(type)) return 'vision'
  if (GENERATIVE.includes(type)) return 'generative'
  return categoryKey(type)
}

export const extCategoryOf = (type: string): CategoryStyle =>
  EXT_CATEGORIES[extCategoryKey(type)] ?? { label: 'Other', color: '#dee2e6' }

/** Stable sort by section, then by usefulness inside Convolution (Conv2d first). */
export function orderByCategory<T extends { type: string }>(defs: T[]): T[] {
  const sectionIdx = (t: string) => {
    const i = EXT_CATEGORY_ORDER.indexOf(extCategoryKey(t))
    return i === -1 ? EXT_CATEGORY_ORDER.length : i
  }
  const convIdx = (t: string) => {
    const i = CONV_FIRST.indexOf(t)
    return i === -1 ? CONV_FIRST.length : i
  }
  return defs
    .map((d, i) => ({ d, i }))
    .sort(
      (a, b) =>
        sectionIdx(a.d.type) - sectionIdx(b.d.type) ||
        (extCategoryKey(a.d.type) === 'conv' ? convIdx(a.d.type) - convIdx(b.d.type) : 0) ||
        a.i - b.i,
    )
    .map((x) => x.d)
}
