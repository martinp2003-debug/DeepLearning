export interface CategoryStyle {
  label: string
  color: string
}

/** Excalidraw-like pastel palette. Keys match LayerDef.category (pooling may come from the engine). */
export const CATEGORIES: Record<string, CategoryStyle> = {
  conv: { label: 'Convolution', color: '#a5d8ff' },
  pooling: { label: 'Pooling', color: '#b2f2bb' },
  classic: { label: 'Classic', color: '#ffec99' },
  recurrent: { label: 'Recurrent', color: '#ffc9c9' },
  transformer: { label: 'Transformer', color: '#d0bfff' },
}
export const CATEGORY_ORDER = Object.keys(CATEGORIES)
const FALLBACK: CategoryStyle = { label: 'Other', color: '#dee2e6' }

export const categoryOf = (c: string | undefined): CategoryStyle => (c && CATEGORIES[c]) || FALLBACK
