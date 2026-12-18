import type { InternalKind } from '@/engine'
import { ROLES, type Role } from '../palette'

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

/** Pastel mixed into the card colour: strong in light mode, subdued in dark mode (see --inside-fill). */
export const fillFor = (role: Role) => softFill(ROLES[role].color)
export const softFill = (color: string) => `color-mix(in oklab, ${color} var(--inside-fill), var(--card))`

/** An unrolled RNN repeats one openable cell: two tints of that colour tell its directions apart. */
export const CELL_COLOR = { forward: ROLES.open.color, backward: '#eee6ff' }
