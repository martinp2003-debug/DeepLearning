/**
 * Helpers for the classification demos (reference CNN, LeNet-5, MLP, ResNet…).
 * Pure TS, deterministic. Builds a "handwritten" digit and cheap stand-ins for trained layers.
 */
import type { Grid, Visual } from './types'
import { at, conv, digitImage, gauss, grid, kernels, mix, rng } from './synth'

/** Memoize a builder: the whole pipeline of a demo is computed once, on first use. */
export function lazy<T>(f: () => T): () => T {
  let v: T | undefined
  return () => (v ??= f())
}

export function mapGrid(g: Grid, f: (v: number) => number): Grid {
  return { ...g, data: g.data.map(f) }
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

// ---------- shared by the classification demos (reference CNN, LeNet, MLP, ResNet…) ----------

const unitSum = (k: number[][]): number[][] => {
  const s = k.flat().reduce((a, v) => a + Math.abs(v), 0) || 1
  return k.map((row) => row.map((v) => v / s))
}

/** Oriented edge detector (zero mean): θ = 0 reacts to vertical edges, π/2 to horizontal ones, π flips the sign. */
export function gabor(size: number, theta: number): number[][] {
  const c = (size - 1) / 2
  const sigma = size / 3.5
  return unitSum(Array.from({ length: size }, (_, y) => Array.from({ length: size }, (_, x) => {
    const u = (x - c) * Math.cos(theta) + (y - c) * Math.sin(theta)
    return Math.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * sigma * sigma)) * Math.sin((2 * Math.PI * u) / (size * 0.9))
  })))
}

/** Bright spot on a darker ring (zero mean). Negate it for dark spots. */
export function blobKernel(size: number): number[][] {
  const c = (size - 1) / 2
  const raw = Array.from({ length: size }, (_, y) => Array.from({ length: size }, (_, x) => {
    const r2 = (x - c) ** 2 + (y - c) ** 2
    return Math.exp(-r2 / (2 * (size / 6) ** 2)) - 0.45 * Math.exp(-r2 / (2 * (size / 3.2) ** 2))
  }))
  const mean = raw.flat().reduce((a, v) => a + v, 0) / (size * size)
  return unitSum(raw.map((row) => row.map((v) => v - mean)))
}

export const negate = (k: number[][]): number[][] => k.map((row) => row.map((v) => -v))
export const boxKernel = (size: number): number[][] => Array.from({ length: size }, () => Array<number>(size).fill(1 / (size * size)))

/** Divide by the largest value, so a map lies in 0..1 (an all-zero map stays zero). */
export function unit(g: Grid): Grid {
  let hi = 0
  for (const v of g.data) hi = Math.max(hi, Math.abs(v))
  return hi < 1e-9 ? g : { ...g, data: g.data.map((v) => v / hi) }
}

/** Both patterns present: the sum of two normalised maps, minus a threshold. */
export function both(a: Grid, b: Grid, threshold = 0.6): Grid {
  return mapGrid(mix([unit(a), unit(b)], [1, 1]), (v) => Math.max(0, v - threshold))
}

/** A w×h window of a grid. */
export function cutout(g: Grid, x0: number, y0: number, w: number, h = w): Grid {
  return grid(w, h, (x, y) => at(g, x0 + x, y0 + y))
}

/** Box average down to n×n (or nearest-neighbour up, when the grid is smaller). */
export function fit(g: Grid, n: number): Grid {
  if (g.w <= n) return grid(n, n, (x, y) => at(g, Math.floor((x * g.w) / n), Math.floor((y * g.h) / n)))
  return grid(n, n, (x, y) => {
    const x0 = Math.floor((x * g.w) / n), x1 = Math.max(x0 + 1, Math.floor(((x + 1) * g.w) / n))
    const y0 = Math.floor((y * g.h) / n), y1 = Math.max(y0 + 1, Math.floor(((y + 1) * g.h) / n))
    let s = 0
    for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) s += at(g, i, j)
    return s / ((x1 - x0) * (y1 - y0))
  })
}

/** Max pooling with padding (ResNet and GoogLeNet pool 3×3, stride 2). */
export function maxPoolPad(g: Grid, k: number, stride: number, pad: number): Grid {
  const n = Math.floor((g.w + 2 * pad - k) / stride) + 1
  return grid(n, n, (x, y) => {
    let m = -Infinity
    for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) {
      const sx = x * stride - pad + i, sy = y * stride - pad + j
      if (sx >= 0 && sy >= 0 && sx < g.w && sy < g.h) m = Math.max(m, g.data[sy * g.w + sx])
    }
    return m
  })
}

/** Equal tiles side by side, 1 value apart, on a background of 0. One picture: they share one scale. */
export function mosaic(tiles: Grid[], cols: number): Grid {
  const { w, h } = tiles[0]
  const rows = Math.ceil(tiles.length / cols)
  return grid(cols * (w + 1) - 1, rows * (h + 1) - 1, (x, y) => {
    const tx = Math.floor(x / (w + 1)), ty = Math.floor(y / (h + 1))
    const px = x - tx * (w + 1), py = y - ty * (h + 1)
    return px < w && py < h ? at(tiles[ty * cols + tx] ?? tiles[0], px, py) : 0
  })
}

/** Mean of a grid. */
export const mean = (g: Grid): number => g.data.reduce((a, v) => a + v, 0) / g.data.length

/**
 * A pooling shown on a zoomed window, big enough to see the coarser pixels: the k×k squares drawn on what comes in,
 * and what comes out. The window is `n`×`n` pixels of the map, from (x0, y0); coordinates should be multiples of k.
 */
export function poolZoom(map: Grid, x0: number, y0: number, n: number, k: number, pooled: (g: Grid) => Grid, op: string): Visual {
  const crop = cutout(map, x0, y0, n)
  return {
    kind: 'compare', relation: 'becomes', op,
    left: { label: `zoom: ${n} × ${n}`, visual: { kind: 'overlay', base: [crop], scale: 'heat', lattice: { cols: n / k, rows: n / k } } },
    right: { label: `${n / k} × ${n / k}`, visual: { kind: 'image', channels: [pooled(crop)], scale: 'heat' } },
    caption: `${k} × ${k} squares become one pixel`,
  }
}

/** A convolution layer that reads every input map: output j = Σ over input maps of (map ∗ its own random k×k kernel). */
export function convFull(prev: Grid[], count: number, k: number, seed: number): Grid[] {
  const r = rng(seed)
  return Array.from({ length: count }, () => {
    const parts = prev.map((g) => conv(g, Array.from({ length: k }, () => Array.from({ length: k }, () => gauss(r) / k)), 1, 0))
    return mix(parts, parts.map(() => 1))
  })
}
