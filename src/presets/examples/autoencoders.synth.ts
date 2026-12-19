/**
 * Helpers for the auto-encoder demos (AE, VAE, VQ-VAE). Pure TS, seeded, cheap.
 * Everything here *approximates* what a trained model would produce: right sizes, plausible look.
 */
import type { Grid, Point2 } from './types'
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

/** A deeper stride-2 conv: each output map mixes some input maps, then filters them with a random 3×3 kernel. Draws again when ReLU would leave an empty map. */
export function stridedMaps(prev: Grid[], count: number, seed: number): Grid[] {
  const r = rng(seed)
  const draw = () => {
    const w = prev.map(() => (r() < 0.4 ? gauss(r) : 0))
    const k = Array.from({ length: 3 }, () => Array.from({ length: 3 }, () => gauss(r) / 2))
    return relu(conv(mix(prev, w), k, 2, 1))
  }
  return Array.from({ length: count }, () => {
    let m = draw()
    for (let i = 0; i < 12 && m.data.filter((v) => v > 0).length < 0.15 * m.data.length; i++) m = draw()
    return m
  })
}

/** Maps of a decoder stage before the ReLU: the picture seen at size `s`, re-weighted per channel (+ a little noise). Sharper as `s` grows. */
export function decoderMapsRaw(target: Grid, size: number, count: number, seed: number, noise = 0.08): Grid[] {
  const r = rng(seed)
  const base = resize(blurEdge(target, size <= 7 ? 2 : 1), size, size)
  return Array.from({ length: count }, () => {
    const a = r() < 0.5 ? 1 : -0.4
    // The bias keeps inverted maps mostly positive: ReLU would empty them.
    const b = a > 0 ? gauss(r) * 0.15 : 0.45 + gauss(r) * 0.05
    return grid(size, size, (x, y) => a * base.data[y * size + x] + b + noise * gauss(r))
  })
}

export const decoderMaps = (target: Grid, size: number, count: number, seed: number, noise = 0.08): Grid[] =>
  decoderMapsRaw(target, size, count, seed, noise).map(relu)

/** Squared difference of two pictures, as one grid. */
export const squaredError = (a: Grid, b: Grid): Grid => grid(a.w, a.h, (x, y) => (a.data[y * a.w + x] - b.data[y * a.w + x]) ** 2)

/** Nearest-neighbour enlargement of a small picture, so each cell stays a sharp square. */
export const cells = (rgb: Grid[], size: number): Grid[] => rgb.map((g) => resize(g, size, size))

/**
 * A 2-D slice of a VQ-VAE codebook: `count` entries on a jittered lattice, and a few encoder vectors
 * placed near some of them. The code of a vector is its nearest entry in this slice, by construction.
 */
export function codebookSlice(count: number, picks: number[], seed: number): { codes: Point2[]; vectors: { at: Point2; code: number }[] } {
  const r = rng(seed)
  const side = Math.ceil(Math.sqrt(count))
  const codes: Point2[] = Array.from({ length: count }, (_, i) => [
    ((i % side) - (side - 1) / 2) * 0.9 + (r() - 0.5) * 0.5,
    (Math.floor(i / side) - (side - 1) / 2) * 0.9 + (r() - 0.5) * 0.5,
  ])
  const vectors = picks.map((p) => {
    const at: Point2 = [codes[p][0] + (r() - 0.5) * 0.7, codes[p][1] + (r() - 0.5) * 0.7]
    let best = 0
    codes.forEach((c, i) => { if (Math.hypot(c[0] - at[0], c[1] - at[1]) < Math.hypot(codes[best][0] - at[0], codes[best][1] - at[1])) best = i })
    return { at, code: best }
  })
  return { codes, vectors }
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

/** Edge-safe blur (clamped borders): a plain zero-padded blur darkens the rim of a photo. */
export function blurEdge(g: Grid, times = 1): Grid {
  let o = g
  const w = [0.25, 0.5, 0.25]
  for (let t = 0; t < times; t++) {
    const src = o
    const px = (x: number, y: number) => src.data[Math.min(src.h - 1, Math.max(0, y)) * src.w + Math.min(src.w - 1, Math.max(0, x))]
    const h = grid(src.w, src.h, (x, y) => w[0] * px(x - 1, y) + w[1] * px(x, y) + w[2] * px(x + 1, y))
    o = grid(src.w, src.h, (x, y) => {
      const q = (yy: number) => h.data[Math.min(h.h - 1, Math.max(0, yy)) * h.w + x]
      return w[0] * q(y - 1) + w[1] * q(y) + w[2] * q(y + 1)
    })
  }
  return o
}

/** Average of each `f × f` block (an honest downsample). */
export function boxDown(g: Grid, f: number): Grid {
  return grid(Math.floor(g.w / f), Math.floor(g.h / f), (x, y) => {
    let s = 0
    for (let j = 0; j < f; j++) for (let i = 0; i < f; i++) s += g.data[(y * f + j) * g.w + x * f + i]
    return s / (f * f)
  })
}
