import { getLayerDef } from '@/engine'

export interface CategoryStyle {
  label: string
  color: string
}

/** Excalidraw-like pastel palette. Keys match LayerDef.category, plus pooling (see categoryKey). */
export const CATEGORIES: Record<string, CategoryStyle> = {
  conv: { label: 'Convolution', color: '#a5d8ff' },
  pooling: { label: 'Pooling', color: '#b2f2bb' },
  classic: { label: 'Classic', color: '#ffec99' },
  recurrent: { label: 'Recurrent', color: '#ffc9c9' },
  transformer: { label: 'Transformer', color: '#d0bfff' },
}
export const CATEGORY_ORDER = Object.keys(CATEGORIES)
const FALLBACK: CategoryStyle = { label: 'Other', color: '#dee2e6' }

/** Category of a layer type. The engine files pooling under conv; the palette gives it its own colour. */
export const categoryKey = (type: string): string => (/Pool\dd$/.test(type) ? 'pooling' : (getLayerDef(type)?.category ?? ''))

export const categoryOf = (type: string): CategoryStyle => CATEGORIES[categoryKey(type)] ?? FALLBACK
