/**
 * Helpers for the auto-encoder demos (AE, VAE, VQ-VAE). Pure TS, seeded, cheap.
 * Everything here *approximates* what a trained model would produce: right sizes, plausible look.
 */
import type { Grid } from './types'
import { conv, gauss, grid, kernels, mix, relu, resize, rng } from './synth'

export function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

export const blur = (g: Grid, times = 1): Grid => {
  let o = g
  for (let i = 0; i < times; i++) o = conv(o, kernels.blur)
  return o
}

export const clamp01 = (g: Grid): Grid => ({ ...g, data: g.data.map((v) => Math.min(1, Math.max(0, v))) })

const neg = (k: number[][]) => k.map((r) => r.map((v) => -v))
const FILTERS = [kernels.edgeX, neg(kernels.edgeX), kernels.edgeY, neg(kernels.edgeY), kernels.diag, kernels.antiDiag, kernels.laplace, kernels.blur]

/** First conv layer with stride 2 / padding 1: hand-made filters (edges, strokes) stand in for learned ones. */
export function firstMaps(src: Grid, count = 8): Grid[] {
  return Array.from({ length: count }, (_, i) => {
    const k = FILTERS[i % FILTERS.length]
    const pre = i >= FILTERS.length ? blur(src) : src
    return relu(conv(pre, k.map((r) => r.map((v) => v * (i >= FILTERS.length ? 1.5 : 1))), 2, 1))
  })
}

/** A deeper stride-2 conv: each output map mixes some input maps, then filters them with a random 3×3 kernel. */
export function stridedMaps(prev: Grid[], count: number, seed: number): Grid[] {
  const r = rng(seed)
  return Array.from({ length: count }, () => {
    const w = prev.map(() => (r() < 0.4 ? gauss(r) : 0))
    const k = Array.from({ length: 3 }, () => Array.from({ length: 3 }, () => gauss(r) / 2))
    return relu(conv(mix(prev, w), k, 2, 1))
  })
}

/** Maps of a decoder stage: the picture seen at size `s`, re-weighted per channel (+ a little noise). Sharper as `s` grows. */
export function decoderMaps(target: Grid, size: number, count: number, seed: number, noise = 0.08): Grid[] {
  const r = rng(seed)
  const base = resize(blur(target, size <= 7 ? 2 : 1), size, size)
  return Array.from({ length: count }, () => {
    const a = r() < 0.5 ? 1 : -0.4
    const b = gauss(r) * 0.3
    return relu(grid(size, size, (x, y) => a * base.data[y * size + x] + b + noise * gauss(r)))
  })
}

/** What the decoder paints: the digit, slightly blurred (the code lost the fine details) and re-contrasted. */
export function reconstruct(img: Grid, blurs: number, bend = 0, seed = 1): Grid {
  const r = rng(seed)
  const b = blur(img, blurs)
  return clamp01(grid(b.w, b.h, (x, y) => (b.data[y * b.w + x] - 0.1) * 1.3 + bend * 0.06 * gauss(r)))
}

/** Pre-sigmoid scores: the inverse of the sigmoid, so that Sigmoid(logits) = the reconstruction. */
export function toLogits(g: Grid): Grid {
  return { ...g, data: g.data.map((p) => { const q = Math.min(0.98, Math.max(0.02, p)); return Math.log(q / (1 - q)) }) }
}

/** A seeded latent code that depends on the input a bit (so two digits get two codes). */
export function latentCode(n: number, seed: number, relu = false): Float32Array {
  const r = rng(seed)
  return new Float32Array(n).map(() => { const x = gauss(r); return relu ? Math.max(0, x) : x })
}

/** Snap every cell of a tiny RGB image to 8 levels per channel: 8×8×8 = 512 codes, like a 512-entry codebook. */
export function quantize(rgb: Grid[], levels = 8): { snapped: Grid[]; codes: Grid } {
  const q = (v: number) => Math.min(levels - 1, Math.max(0, Math.floor(v * levels)))
  const [r, g, b] = rgb
  const snapped = rgb.map((c) => grid(c.w, c.h, (x, y) => (q(c.data[y * c.w + x]) + 0.5) / levels))
  const codes = grid(r.w, r.h, (x, y) => {
    const i = y * r.w + x
    return q(r.data[i]) * levels * levels + q(g.data[i]) * levels + q(b.data[i])
  })
  return { snapped, codes }
}
