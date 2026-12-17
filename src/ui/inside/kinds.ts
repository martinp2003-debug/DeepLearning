import type { InternalKind } from '@/engine'

/** Pastel fill (Excalidraw palette) and legend name per node kind. */
export const KIND_STYLE: Record<InternalKind, { color: string; name: string }> = {
  input: { color: '#e9ecef', name: 'input / output' },
  output: { color: '#e9ecef', name: 'input / output' },
  state: { color: '#ffd8a8', name: 'state from / to another step' },
  linear: { color: '#a5d8ff', name: 'learned projection' },
  lookup: { color: '#a5d8ff', name: 'learned projection' },
  gate: { color: '#ffc9c9', name: 'gate (sigmoid)' },
  activation: { color: '#b2f2bb', name: 'activation' },
  elementwise: { color: '#ffec99', name: 'element-wise op' },
  residual: { color: '#ffec99', name: 'element-wise op' },
  matmul: { color: '#d0bfff', name: 'matrix product' },
  softmax: { color: '#eebefa', name: 'softmax' },
  split: { color: '#c5f6fa', name: 'split / concat (reshape)' },
  concat: { color: '#c5f6fa', name: 'split / concat (reshape)' },
  norm: { color: '#c3fae8', name: 'normalization' },
  block: { color: '#d0bfff', name: 'sub-block (open it)' },
}

/** Pastel mixed into the card colour: strong in light mode, subdued in dark mode (see --inside-fill). */
export const fillFor = (kind: InternalKind) => `color-mix(in oklab, ${KIND_STYLE[kind].color} var(--inside-fill), var(--card))`
