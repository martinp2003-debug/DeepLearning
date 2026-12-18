/**
 * Helpers for the Transformer demos (`transformers.example.ts`). Pure TS, seeded, cheap.
 * Approximations, not trained weights: embeddings are seeded random vectors, attention is a
 * hand-shaped pattern (locality + a few semantic links), positional encoding is the real formula.
 */
import type { Grid, Visual } from './types'
import { gauss, grid, rng, softmax } from './synth'

/** FNV-1a hash of a string, to seed one word's embedding. */
export function hashSeed(s: string): number {
  let h = 2166136261
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619)
  return h >>> 0
}

/** A word's embedding: a seeded random vector (same word → same vector, whatever the sentence). */
export function wordVector(word: string, dim: number): Float32Array {
  const r = rng(hashSeed(word.toLowerCase()))
  const v = new Float32Array(dim)
  for (let i = 0; i < dim; i++) v[i] = gauss(r) * 0.6
  return v
}

/** The sinusoidal positional encoding of "Attention Is All You Need" (real formula). */
export function positionalRow(pos: number, dim: number): Float32Array {
  const v = new Float32Array(dim)
  for (let i = 0; i < dim; i += 2) {
    const angle = pos / Math.pow(10000, i / dim)
    v[i] = Math.sin(angle)
    if (i + 1 < dim) v[i + 1] = Math.cos(angle)
  }
  return v
}

/** Same values as `positionalRow`, regrouped (all sines, then all cosines) so a strip reads as smooth waves. */
export function positionalStrip(pos: number, dim: number): Float32Array {
  const row = positionalRow(pos, dim)
  const out = new Float32Array(dim)
  for (let i = 0; i < dim / 2; i++) {
    out[i] = row[2 * i]
    out[dim / 2 + i] = row[2 * i + 1]
  }
  return out
}

/**
 * Plausible cross-attention: each target token (row) looks at the source tokens (columns)
 * it translates. `pairs[row]` = [source index, strength] list; a little noise elsewhere.
 */
export function crossAttention(rows: number, cols: number, pairs: Record<number, [number, number][]>, seed = 1): Grid {
  const r = rng(seed)
  const out = grid(cols, rows)
  for (let y = 0; y < rows; y++) {
    const scores = Array.from({ length: cols }, () => r() * 0.6)
    for (const [x, k] of pairs[y] ?? []) scores[x] += k
    out.data.set(softmax(scores), y * cols)
  }
  return out
}

/** Rows of a vectors visual: one embedding per token. */
export function embeddingVisual(tokens: string[], dim: number, caption: string): Visual {
  return {
    kind: 'vectors',
    rows: tokens.map((token) => ({ label: token, values: wordVector(token, dim) })),
    caption,
  }
}

/** Probabilities from (label, logit) pairs, as a 'probs' visual. */
export function probsVisual(entries: [string, number][], caption: string): Visual {
  const p = softmax(entries.map(([, l]) => l))
  return { kind: 'probs', items: entries.map(([label], i) => ({ label, p: p[i] })), caption }
}
