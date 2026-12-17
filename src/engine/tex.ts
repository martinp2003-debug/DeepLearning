/**
 * Helpers to build KaTeX strings for explanations. Pure string functions.
 */
import type { ParamGroup, ParamGroupKind, Shape } from './types'

/** 1676602 -> "1\,676\,602" (thin spaces, French/SI style). */
export function n(x: number): string {
  if (!Number.isFinite(x)) return String(x)
  const [int, dec] = String(x).split('.')
  const sign = int.startsWith('-') ? '-' : ''
  const digits = sign ? int.slice(1) : int
  const grouped = digits.replace(/\B(?=(\d{3})+(?!\d))/g, '\\,')
  return sign + grouped + (dec ? '.' + dec : '')
}

/** Plain-text thousands separator for UI: 1676602 -> "1 676 602". */
export function fmt(x: number): string {
  if (!Number.isFinite(x)) return String(x)
  const [int, dec] = String(x).split('.')
  return int.replace(/\B(?=(\d{3})+(?!\d))/g, ' ') + (dec ? '.' + dec : '')
}

/** [16,3,128,128] -> "(16, 3, 128, 128)" in TeX. */
export function shapeTex(s: Shape | number[]): string {
  return `(${s.map(n).join(',\\ ')})`
}

/** Plain-text shape. */
export function shapeStr(s: Shape | number[] | null): string {
  return s ? `(${s.join(', ')})` : '—'
}

/** "Conv1d expects a rank-3 tensor (N, C, L), but receives (16, 3, 128, 128) (rank 4)." */
export function rankMismatch(type: string, rank: string, names: string, input: Shape): string {
  return `${type} expects a rank-${rank} tensor ${names}, but receives ${shapeStr(input)} (rank ${input.length}).`
}

/** Way out of a rank error for layers that read sequences. */
export function sequenceHint(input: Shape): string {
  if (input.length === 2) return ' Token ids (N, L) need an Embedding layer first; after an RNN, turn return_sequences on.'
  if (input.length === 4) return ' Use a Reshape layer to turn the image features into a sequence.'
  return ''
}

/** Product of numbers in TeX: [3,64,7,7] -> "3 \times 64 \times 7 \times 7". */
export function prodTex(xs: number[]): string {
  return xs.length === 0 ? '1' : xs.map(n).join(' \\times ')
}

export function product(xs: number[]): number {
  return xs.reduce((a, b) => a * b, 1)
}

export function group(name: string, kind: ParamGroupKind, shape: number[], trainable = true): ParamGroup {
  return { name, kind, shape, count: product(shape), trainable }
}

/** Broadcast "k" or [k1,k2] to n spatial dims. Throws on length mismatch. */
export function expand(v: number | number[] | unknown, dims: number, key: string): number[] {
  if (typeof v === 'number') return Array(dims).fill(v)
  if (Array.isArray(v)) {
    if (v.length === 1) return Array(dims).fill(v[0])
    if (v.length === dims) return v as number[]
    throw new Error(`${key}: expected 1 or ${dims} values, got ${v.length}`)
  }
  throw new Error(`${key}: invalid value`)
}
