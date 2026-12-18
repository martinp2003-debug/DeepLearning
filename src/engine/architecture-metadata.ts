import type { InputConstraint } from './types'

/** Read optional shape constraints from serialized models or drafts. */
export function readInputConstraints(value: unknown): InputConstraint[] | undefined {
  if (!Array.isArray(value) || !value.every((item) =>
    item && typeof item === 'object' && typeof item.argument === 'string' &&
    Number.isSafeInteger(item.axis) && Array.isArray(item.sizes) && item.sizes.length > 0 &&
    item.sizes.every((size: unknown) => Number.isSafeInteger(size) && Number(size) >= 0),
  )) return undefined
  return value.map(({ argument, axis, sizes }) => ({ argument, axis, sizes: [...sizes] }))
}

export function readImportNotes(value: unknown): string[] | undefined {
  return Array.isArray(value) && value.every((note) => typeof note === 'string') ? [...value] : undefined
}
