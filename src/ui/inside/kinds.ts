import type { InternalKind } from '@/engine'

/** Why a node has no parameters, by kind. */
export const NO_PARAMS: Partial<Record<InternalKind, string>> = {
  input: 'This tensor enters the diagram. It is a value, not a parameter.',
  output: 'This tensor leaves the diagram. It is a value, not a parameter.',
  state: 'This value is carried from one time step to the next. It is computed, not learned.',
  activation: 'A fixed function applied to every value: nothing to learn.',
  softmax: 'A fixed function: nothing to learn.',
  split: 'This step only cuts or rearranges values: nothing to learn.',
  concat: 'This step only joins or rearranges values: nothing to learn.',
  matmul: 'A product of two computed tensors: nothing to learn.',
  residual: 'A sum of two tensors: nothing to learn.',
}

/** Pastel fill (Excalidraw palette) and legend name per node kind. */
export const KIND_STYLE: Record<InternalKind, { color: string; name: string }> = {
  input: { color: '#e9ecef', name: 'input / output' },
  output: { color: '#e9ecef', name: 'input / output' },
  state: { color: '#ffd8a8', name: 'memory carried between time steps' },
  linear: { color: '#a5d8ff', name: 'layer with learned weights' },
  lookup: { color: '#a5d8ff', name: 'learned table' },
  gate: { color: '#ffc9c9', name: 'gate (sigmoid)' },
  activation: { color: '#b2f2bb', name: 'activation' },
  elementwise: { color: '#ffec99', name: 'operation on each value' },
  residual: { color: '#ffec99', name: 'sum with the skip connection' },
  matmul: { color: '#ffd6e7', name: 'matrix product (nothing to learn)' },
  softmax: { color: '#eebefa', name: 'softmax' },
  split: { color: '#c5f6fa', name: 'cut, join or reshape' },
  concat: { color: '#c5f6fa', name: 'split / concat (reshape)' },
  norm: { color: '#c3fae8', name: 'normalization' },
  block: { color: '#d0bfff', name: 'group of steps (open to see inside)' },
}

/** Pastel mixed into the card colour: strong in light mode, subdued in dark mode (see --inside-fill). */
export const fillFor = (kind: InternalKind) => `color-mix(in oklab, ${KIND_STYLE[kind].color} var(--inside-fill), var(--card))`
