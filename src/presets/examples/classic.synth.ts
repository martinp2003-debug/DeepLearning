/**
 * Helpers for the classic-classification demos (CNN classifier, LeNet-5, MLP).
 * Pure TS, deterministic. Builds a toy car, a "handwritten" digit and cheap stand-ins for trained layers.
 */
import type { Grid } from './types'
import { at, conv, digitImage, gauss, grid, kernels, mix, rng } from './synth'

/** Memoize a builder: the whole pipeline of a demo is computed once, on first use. */
export function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

export function mapGrid(g: Grid, f: (v: number) => number): Grid {
  return { ...g, data: g.data.map(f) }
}

/** Zero mean, unit variance (what batch norm does to a map). */
export function standardize(g: Grid): Grid {
  let m = 0
  for (const v of g.data) m += v
  m /= g.data.length
  let s = 0
  for (const v of g.data) s += (v - m) ** 2
  const sd = Math.sqrt(s / g.data.length) + 1e-6
  return mapGrid(g, (v) => (v - m) / sd)
}

/** Average pooling (k×k, stride k). */
export function avgPool(g: Grid, k = 2): Grid {
  const ow = Math.floor(g.w / k)
  const oh = Math.floor(g.h / k)
  return grid(ow, oh, (x, y) => {
    let s = 0
    for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) s += at(g, x * k + i, y * k + j)
    return s / (k * k)
  })
}

/** Keep the central part after a "same" convolution, to fake a no-padding convolution. */
export function crop(g: Grid, m: number): Grid {
  return grid(g.w - 2 * m, g.h - 2 * m, (x, y) => at(g, x + m, y + m))
}

export const mean = (g: Grid): number => g.data.reduce((a, b) => a + b, 0) / g.data.length

/**
 * A stand-in for a trained conv layer: each output map is a sparse random mix of the input maps,
 * filtered by a random k×k kernel. All `count` maps are computed, so counts and sizes are the real ones.
 */
export function randomConv(prev: Grid[], count: number, k: number, pad: number, seed: number): Grid[] {
  const r = rng(seed)
  return Array.from({ length: count }, () => {
    const w: number[] = prev.map(() => (r() < 0.3 ? gauss(r) : 0))
    if (!w.some((v) => v !== 0)) w[Math.floor(r() * w.length)] = 1
    const kernel = Array.from({ length: k }, () => Array.from({ length: k }, () => gauss(r) / k))
    return conv(mix(prev, w), kernel, 1, pad)
  })
}

/** Fully connected layer with seeded random weights (no activation). */
export function dense(x: ArrayLike<number>, outputs: number, seed: number, gain = 1): Float32Array {
  const r = rng(seed)
  const scale = gain / Math.sqrt(x.length)
  const out = new Float32Array(outputs)
  for (let o = 0; o < outputs; o++) {
    let s = 0
    for (let i = 0; i < x.length; i++) s += gauss(r) * scale * x[i]
    out[o] = s
  }
  return out
}

export const reluVec = (v: Float32Array): Float32Array => v.map((x) => Math.max(0, x))
export const tanhVec = (v: Float32Array): Float32Array => v.map((x) => Math.tanh(x))

/** A toy red car on a road, RGB in [0, 1] (CIFAR-sized), 3×3 supersampled so edges are smooth. */
export function carImage(size = 32): Grid[] {
  const circle = (u: number, v: number, cx: number, cy: number, r: number) => (u - cx) ** 2 + (v - cy) ** 2 <= r * r
  const px = (u: number, v: number): [number, number, number] => {
    const wheel = circle(u, v, 0.3, 0.78, 0.1) || circle(u, v, 0.7, 0.78, 0.1)
    const hub = circle(u, v, 0.3, 0.78, 0.045) || circle(u, v, 0.7, 0.78, 0.045)
    if (hub) return [0.75, 0.75, 0.78]
    if (wheel) return [0.08, 0.08, 0.1]
    const body = u > 0.1 && u < 0.9 && v > 0.5 && v < 0.77
    const cabin = v > 0.3 && v <= 0.5 && Math.abs(u - 0.5) < 0.2 + (v - 0.3) * 0.5
    const windows = cabin && v > 0.34 && Math.abs(u - 0.5) < 0.16 + (v - 0.3) * 0.5 && Math.abs(u - 0.5) > 0.015
    if (windows) return [0.65, 0.82, 0.95]
    if (circle(u, v, 0.86, 0.58, 0.035)) return [1, 0.9, 0.35]
    if (body || cabin) return [0.82, 0.12, 0.14]
    if (v > 0.62) return Math.abs(v - 0.9) < 0.02 && Math.floor(u * 6) % 2 === 0 ? [0.9, 0.9, 0.85] : [0.38, 0.38, 0.4]
    return [0.55 + 0.25 * v, 0.75 + 0.1 * v, 0.95]
  }
  const ss = 3
  return [0, 1, 2].map((c) =>
    grid(size, size, (x, y) => {
      let s = 0
      for (let j = 0; j < ss; j++) for (let i = 0; i < ss; i++) s += px((x + (i + 0.5) / ss) / size, (y + (j + 0.5) / ss) / size)[c]
      return s / (ss * ss)
    }),
  )
}

/** A digit that looks hand-written: wobbly strokes (smooth warp), slant, a little blur. */
export function handwritten(digit: number, size: number, seed: number): Grid {
  const base = digitImage(digit, size)
  const r = rng(seed)
  const ph = Array.from({ length: 4 }, () => r() * 6.28)
  const amp = size * 0.035
  const slant = 0.12 + r() * 0.1
  const bilinear = (g: Grid, x: number, y: number) => {
    const x0 = Math.floor(x), y0 = Math.floor(y)
    const fx = x - x0, fy = y - y0
    return at(g, x0, y0) * (1 - fx) * (1 - fy) + at(g, x0 + 1, y0) * fx * (1 - fy) + at(g, x0, y0 + 1) * (1 - fx) * fy + at(g, x0 + 1, y0 + 1) * fx * fy
  }
  const warped = grid(size, size, (x, y) => {
    const dx = amp * Math.sin(y * 0.35 + ph[0]) + amp * 0.6 * Math.sin(x * 0.2 + ph[1]) + slant * (y - size / 2)
    const dy = amp * Math.sin(x * 0.3 + ph[2]) + amp * 0.6 * Math.sin(y * 0.25 + ph[3])
    return bilinear(base, x + dx, y + dy)
  })
  const soft = conv(warped, kernels.blur)
  const hi = Math.max(...soft.data) || 1
  return mapGrid(soft, (v) => Math.min(1, (v / hi) * 1.25))
}

/** A signed "template": a few positive and negative blobs, like the weights of one MLP neuron drawn as an image. */
export function blobTemplate(size: number, seed: number): Grid {
  const r = rng(seed)
  const blobs = Array.from({ length: 3 + Math.floor(r() * 2) }, () => ({
    cx: size * (0.2 + 0.6 * r()),
    cy: size * (0.15 + 0.7 * r()),
    s: size * (0.08 + 0.1 * r()),
    a: r() < 0.5 ? -1 : 1,
  }))
  return grid(size, size, (x, y) => blobs.reduce((t, b) => t + b.a * Math.exp(-((x - b.cx) ** 2 + (y - b.cy) ** 2) / (2 * b.s * b.s)), 0))
}

export const dot = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i] * b[i]
  return s
}
