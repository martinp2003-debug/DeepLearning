/**
 * Small deterministic toolkit to *approximate* activations for worked demos.
 * Pure TS. Everything is seeded, so a demo looks the same on every run.
 */
import type { Grid, Visual } from './types'

/** Mulberry32: tiny seeded PRNG in [0, 1). */
export function rng(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Standard normal sample from a uniform PRNG (Box–Muller). */
export function gauss(r: () => number): number {
  return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r())
}

export function grid(w: number, h: number, f: (x: number, y: number) => number = () => 0): Grid {
  const data = new Float32Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = f(x, y)
  return { w, h, data }
}

export function at(g: Grid, x: number, y: number): number {
  return x < 0 || y < 0 || x >= g.w || y >= g.h ? 0 : g.data[y * g.w + x]
}

/** Single-channel 2-D cross-correlation (what PyTorch calls convolution), zero padding. */
export function conv(g: Grid, k: number[][], stride = 1, pad = Math.floor(k.length / 2)): Grid {
  const kh = k.length
  const kw = k[0].length
  const ow = Math.floor((g.w + 2 * pad - kw) / stride) + 1
  const oh = Math.floor((g.h + 2 * pad - kh) / stride) + 1
  return grid(ow, oh, (x, y) => {
    let s = 0
    for (let j = 0; j < kh; j++) for (let i = 0; i < kw; i++) s += k[j][i] * at(g, x * stride - pad + i, y * stride - pad + j)
    return s
  })
}

export function relu(g: Grid): Grid {
  return { ...g, data: g.data.map((v) => Math.max(0, v)) }
}

export function maxPool(g: Grid, k = 2, stride = k): Grid {
  const ow = Math.floor((g.w - k) / stride) + 1
  const oh = Math.floor((g.h - k) / stride) + 1
  return grid(ow, oh, (x, y) => {
    let m = -Infinity
    for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) m = Math.max(m, at(g, x * stride + i, y * stride + j))
    return m
  })
}

/** Nearest-neighbour resize (to fake up/down-sampling at the right size). */
export function resize(g: Grid, w: number, h: number): Grid {
  return grid(w, h, (x, y) => at(g, Math.floor((x * g.w) / w), Math.floor((y * g.h) / h)))
}

/** Weighted sum of grids of the same size (a "1×1 conv" across channels). */
export function mix(gs: Grid[], weights: number[]): Grid {
  const { w, h } = gs[0]
  const out = new Float32Array(w * h)
  gs.forEach((g, c) => {
    for (let i = 0; i < out.length; i++) out[i] += weights[c] * g.data[i]
  })
  return { w, h, data: out }
}

export function softmax(xs: number[], temperature = 1): number[] {
  const m = Math.max(...xs)
  const e = xs.map((x) => Math.exp((x - m) / temperature))
  const s = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / s)
}

/** Seeded random vector, optionally sparse-ish (ReLU-like) to look like hidden activations. */
export function randomVector(n: number, seed: number, relu = false): Float32Array {
  const r = rng(seed)
  const v = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const x = gauss(r)
    v[i] = relu ? Math.max(0, x) : x
  }
  return v
}

export function flatten(gs: Grid[]): Float32Array {
  const out = new Float32Array(gs.reduce((a, g) => a + g.data.length, 0))
  let o = 0
  for (const g of gs) {
    out.set(g.data, o)
    o += g.data.length
  }
  return out
}

/** Classic 3×3 / 5×5 / 7×7 kernels to make believable early feature maps. */
export const kernels = {
  edgeX: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
  edgeY: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
  diag: [[0, 1, 2], [-1, 0, 1], [-2, -1, 0]],
  antiDiag: [[2, 1, 0], [1, 0, -1], [0, -1, -2]],
  laplace: [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
  blur: [[1, 2, 1], [2, 4, 2], [1, 2, 1]].map((r) => r.map((v) => v / 16)),
  sharpen: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
}

/** Grayscale from RGB channels. */
export function luminance(rgb: Grid[]): Grid {
  return mix(rgb, [0.299, 0.587, 0.114])
}

// ---------- procedural inputs ----------

/** A cartoon cat face on a soft background, RGB in [0, 1]. */
export function catImage(size = 128): Grid[] {
  const s = size
  const inCircle = (x: number, y: number, cx: number, cy: number, r: number) => (x - cx) ** 2 + (y - cy) ** 2 <= r * r
  const inTri = (x: number, y: number, ax: number, ay: number, bx: number, by: number, cx: number, cy: number) => {
    const d = (px: number, py: number, qx: number, qy: number, rx: number, ry: number) => (px - rx) * (qy - ry) - (qx - rx) * (py - ry)
    const d1 = d(x, y, ax, ay, bx, by), d2 = d(x, y, bx, by, cx, cy), d3 = d(x, y, cx, cy, ax, ay)
    return !((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0))
  }
  const px = (x: number, y: number): [number, number, number] => {
    const u = x / s, v = y / s
    const eye = inCircle(u, v, 0.38, 0.5, 0.055) || inCircle(u, v, 0.62, 0.5, 0.055)
    const pupil = inCircle(u, v, 0.38, 0.5, 0.025) || inCircle(u, v, 0.62, 0.5, 0.025)
    const nose = inTri(u, v, 0.46, 0.6, 0.54, 0.6, 0.5, 0.65)
    const head = inCircle(u, v, 0.5, 0.58, 0.3)
    const ear = inTri(u, v, 0.22, 0.45, 0.3, 0.12, 0.45, 0.32) || inTri(u, v, 0.78, 0.45, 0.7, 0.12, 0.55, 0.32)
    const stripe = head && v < 0.42 && Math.abs(((u * 10) % 1) - 0.5) < 0.12
    if (pupil) return [0.05, 0.05, 0.05]
    if (eye) return [0.55, 0.8, 0.3]
    if (nose) return [0.9, 0.5, 0.55]
    if (stripe) return [0.65, 0.35, 0.12]
    if (head || ear) return [0.93, 0.6, 0.25]
    return [0.75 + 0.1 * v, 0.85, 0.95 - 0.1 * v]
  }
  return [0, 1, 2].map((c) => grid(s, s, (x, y) => px(x, y)[c]))
}

/** A hand-drawn-looking digit on a 28×28 grid (0–9), grayscale in [0, 1]. */
export function digitImage(digit: number, size = 28): Grid {
  const segs: Record<number, [number, number, number, number][]> = {
    0: [[0.3, 0.2, 0.7, 0.2], [0.7, 0.2, 0.7, 0.8], [0.7, 0.8, 0.3, 0.8], [0.3, 0.8, 0.3, 0.2]],
    1: [[0.5, 0.15, 0.5, 0.85], [0.38, 0.28, 0.5, 0.15]],
    2: [[0.3, 0.25, 0.7, 0.2], [0.7, 0.2, 0.7, 0.5], [0.7, 0.5, 0.3, 0.8], [0.3, 0.8, 0.72, 0.8]],
    3: [[0.3, 0.2, 0.7, 0.2], [0.7, 0.2, 0.62, 0.5], [0.4, 0.5, 0.62, 0.5], [0.62, 0.5, 0.7, 0.8], [0.7, 0.8, 0.3, 0.8]],
    4: [[0.3, 0.15, 0.3, 0.55], [0.3, 0.55, 0.75, 0.55], [0.62, 0.15, 0.62, 0.85]],
    5: [[0.7, 0.2, 0.3, 0.2], [0.3, 0.2, 0.3, 0.5], [0.3, 0.5, 0.7, 0.55], [0.7, 0.55, 0.65, 0.8], [0.65, 0.8, 0.3, 0.8]],
    6: [[0.65, 0.18, 0.32, 0.5], [0.32, 0.5, 0.32, 0.8], [0.32, 0.8, 0.68, 0.8], [0.68, 0.8, 0.68, 0.55], [0.68, 0.55, 0.32, 0.55]],
    7: [[0.28, 0.2, 0.72, 0.2], [0.72, 0.2, 0.42, 0.85]],
    8: [[0.32, 0.2, 0.68, 0.2], [0.68, 0.2, 0.32, 0.8], [0.32, 0.8, 0.68, 0.8], [0.68, 0.8, 0.32, 0.2]],
    9: [[0.68, 0.45, 0.32, 0.45], [0.32, 0.45, 0.32, 0.2], [0.32, 0.2, 0.68, 0.2], [0.68, 0.2, 0.6, 0.85]],
  }
  const lines = segs[((digit % 10) + 10) % 10]
  const distSeg = (u: number, v: number, [ax, ay, bx, by]: [number, number, number, number]) => {
    const dx = bx - ax, dy = by - ay
    const t = Math.max(0, Math.min(1, ((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy)))
    return Math.hypot(u - ax - t * dx, v - ay - t * dy)
  }
  return grid(size, size, (x, y) => {
    const d = Math.min(...lines.map((l) => distSeg((x + 0.5) / size, (y + 0.5) / size, l)))
    return Math.max(0, 1 - d / 0.07)
  })
}

/** Gaussian noise image (for GANs / diffusion), deterministic. */
export function noiseImage(w: number, h: number, seed: number, channels = 3): Grid[] {
  const r = rng(seed)
  return Array.from({ length: channels }, () => grid(w, h, () => 0.5 + 0.25 * gauss(r)))
}

/** Linear blend between two images: t = 0 → a, t = 1 → b (fake denoising / decoding). */
export function blend(a: Grid[], b: Grid[], t: number): Grid[] {
  return a.map((g, c) => mix([g, b[c]], [1 - t, t]))
}

/**
 * Plausible attention for a sentence: each token looks at itself, its neighbours and a few
 * semantically linked tokens (`links` as [from, to] index pairs). Rows sum to 1.
 * `causal` masks the future (decoder self-attention).
 */
export function attentionPattern(n: number, opts: { links?: [number, number][]; causal?: boolean; seed?: number; cols?: number } = {}): Grid {
  const m = opts.cols ?? n
  const r = rng(opts.seed ?? 1)
  const g = grid(m, n, (x, y) => {
    if (opts.causal && x > y) return -Infinity
    let s = -Math.abs(x - y) * 0.9 + r() * 0.6
    if (x === y) s += 1.2
    if (opts.links?.some(([a, b]) => a === y && b === x)) s += 3
    return s
  })
  for (let y = 0; y < n; y++) {
    const row = Array.from(g.data.subarray(y * m, (y + 1) * m))
    g.data.set(softmax(row.map((v) => (v === -Infinity ? -1e9 : v))), y * m)
  }
  return g
}

/** Pick `count` evenly spaced items, to show a few maps out of many. */
export function pick<T>(xs: T[], count: number): T[] {
  if (xs.length <= count) return xs
  return Array.from({ length: count }, (_, i) => xs[Math.floor((i * xs.length) / count)])
}

/** Convenience: build a 'maps' visual from some grids and the real channel count. */
export function mapsVisual(maps: Grid[], total: number, caption?: string): Visual {
  return { kind: 'maps', maps: pick(maps, 8), total, caption }
}
