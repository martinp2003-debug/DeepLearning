/**
 * Helpers for the sequence demos (LSTM family): a tiny seeded LSTM cell with random weights.
 * Not trained, but it really is a recurrent network, so the hidden states have the right
 * character: they change smoothly over time and depend on the whole past.
 */
import type { Grid } from './types'
import { gauss, grid, rng } from './synth'

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x))

export interface LstmWeights {
  nIn: number
  nHid: number
  /** Gate order: input, forget, cell candidate, output. Each (nHid × (nIn + nHid)) row-major. */
  w: Float32Array[]
  b: Float32Array[]
}

export function lstmWeights(nIn: number, nHid: number, seed: number, forgetBias = 1): LstmWeights {
  const r = rng(seed)
  const scale = 1.6 / Math.sqrt(nIn + nHid)
  const w = [0, 1, 2, 3].map(() => new Float32Array(nHid * (nIn + nHid)).map(() => gauss(r) * scale))
  const b = [0, 1, 2, 3].map((g) => new Float32Array(nHid).fill(g === 1 ? forgetBias : 0))
  return { nIn, nHid, w, b }
}

/** Run the cell over a sequence; returns the hidden state h_t for every step. */
export function runLstm(wt: LstmWeights, xs: Float32Array[], reverse = false): Float32Array[] {
  const { nIn, nHid, w, b } = wt
  const h = new Float32Array(nHid)
  const c = new Float32Array(nHid)
  const out: Float32Array[] = new Array(xs.length)
  const order = xs.map((_, i) => (reverse ? xs.length - 1 - i : i))
  const pre = [0, 1, 2, 3].map(() => new Float32Array(nHid))
  for (const t of order) {
    const x = xs[t]
    for (let g = 0; g < 4; g++) {
      for (let j = 0; j < nHid; j++) {
        let s = b[g][j]
        const row = j * (nIn + nHid)
        for (let i = 0; i < nIn; i++) s += w[g][row + i] * x[i]
        for (let i = 0; i < nHid; i++) s += w[g][row + nIn + i] * h[i]
        pre[g][j] = s
      }
    }
    for (let j = 0; j < nHid; j++) {
      c[j] = sigmoid(pre[1][j]) * c[j] + sigmoid(pre[0][j]) * Math.tanh(pre[2][j])
      h[j] = sigmoid(pre[3][j]) * Math.tanh(c[j])
    }
    out[t] = Float32Array.from(h)
  }
  return out
}

/**
 * Hidden states as a picture: one column per time step, one row per hidden unit.
 * `markLast` appends a gap and a few copies of the last column ("the part that is kept").
 */
export function statesImage(hs: Float32Array[], markLast = 0): Grid {
  const n = hs.length
  const hid = hs[0].length
  const gap = markLast > 0 ? 2 : 0
  return grid(n + gap + markLast, hid, (x, y) => {
    if (x < n) return hs[x][y]
    if (x < n + gap) return 0
    return hs[n - 1][y]
  })
}

/** Columns of a sequence → Float32Array per step. */
export function toSteps(g: Grid): Float32Array[] {
  return Array.from({ length: g.w }, (_, x) => Float32Array.from({ length: g.h }, (_, y) => g.data[y * g.w + x]))
}

/** Seeded word vector with a "sentiment" direction in its first dims, so similar words look alike. */
export function wordVector(word: string, dim: number, sentiment: number): Float32Array {
  let seed = 2166136261
  for (const ch of word.toLowerCase()) seed = Math.imul(seed ^ ch.charCodeAt(0), 16777619)
  const r = rng(seed)
  const v = new Float32Array(dim)
  for (let i = 0; i < dim; i++) v[i] = 0.6 * gauss(r)
  for (let i = 0; i < 12; i++) v[i] += sentiment * (1.4 - 0.05 * i)
  return v
}
