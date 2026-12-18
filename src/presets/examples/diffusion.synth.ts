/**
 * Helpers for the diffusion demos (DiT, Stable Diffusion U-Net, ControlNet).
 * Pure TS, seeded. The "trained network" is faked: the clean image is known, and each layer's output is
 * built so that it looks like what the real layer would produce for this input.
 */
import type { Grid } from './types'
import { at, catImage, conv, gauss, grid, kernels, luminance, rng, softmax } from './synth'

/** ᾱ_t of the linear β schedule (β from 1e-4 to 0.02 over 1000 steps): how much of the clean signal survives at step t. */
export function alphaBar(t: number): number {
  const b0 = 1e-4, b1 = 0.02, T = 1000
  return Math.exp(-(b0 * t + (0.5 * (b1 - b0) * t * t) / T))
}

/** `n` independent standard-normal grids. */
export function gaussGrids(w: number, h: number, seed: number, n: number): Grid[] {
  const r = rng(seed)
  return Array.from({ length: n }, () => grid(w, h, () => gauss(r)))
}

/** Area-average down-sampling by an integer factor. */
export function shrink(g: Grid, f: number): Grid {
  const w = Math.floor(g.w / f), h = Math.floor(g.h / f)
  return grid(w, h, (x, y) => {
    let s = 0
    for (let j = 0; j < f; j++) for (let i = 0; i < f; i++) s += at(g, x * f + i, y * f + j)
    return s / (f * f)
  })
}

export const blur = (g: Grid): Grid => conv(conv(g, kernels.blur), kernels.blur)

/** A 4-channel "latent" of the cartoon cat, in [-1, 1]: R, G, B and an edge-strength channel (what a VAE encoder roughly keeps). */
export function catLatent(size: number): Grid[] {
  const img = catImage(size)
  const lum = luminance(img)
  const gx = conv(lum, kernels.edgeX), gy = conv(lum, kernels.edgeY)
  const edge = grid(size, size, (x, y) => Math.min(1, Math.hypot(at(gx, x, y), at(gy, x, y)) / 2))
  return [...img, edge].map((g) => grid(g.w, g.h, (x, y) => 2 * at(g, x, y) - 1))
}

/** x_t = √ᾱ · x₀ + √(1−ᾱ) · ε */
export function noisy(x0: Grid[], eps: Grid[], ab: number): Grid[] {
  const a = Math.sqrt(ab), b = Math.sqrt(1 - ab)
  return x0.map((g, c) => grid(g.w, g.h, (x, y) => a * at(g, x, y) + b * at(eps[c], x, y)))
}

/** Shows the first three latent channels as an RGB picture; `grey` blends toward grey so colour noise does not hide the shapes. */
export function showRgb(latent: Grid[], gain = 0.3, grey = 0.85): Grid[] {
  const rgb = latent.slice(0, 3)
  return rgb.map((g) =>
    grid(g.w, g.h, (x, y) => {
      const mean = (at(rgb[0], x, y) + at(rgb[1], x, y) + at(rgb[2], x, y)) / 3
      return Math.max(0, Math.min(1, 0.5 + gain * ((1 - grey) * at(g, x, y) + grey * mean)))
    }),
  )
}

/**
 * What a decent ε-network outputs: the true noise plus a trace of the detail it could not rebuild.
 * With x̂₀ = blur(x₀) as the network's guess, ε̂ = (x_t − √ᾱ x̂₀) / √(1−ᾱ).
 */
export function predictedNoise(x0: Grid[], eps: Grid[], ab: number, blurPasses = 1): Grid[] {
  const k = Math.sqrt(ab / (1 - ab))
  return x0.map((g, c) => {
    let guess = g
    for (let i = 0; i < blurPasses; i++) guess = blur(guess)
    return grid(g.w, g.h, (x, y) => at(eps[c], x, y) + k * (at(g, x, y) - at(guess, x, y)))
  })
}

/** Smooth, positive "variance" maps: bigger near edges of the clean image. */
export function varianceMaps(x0: Grid[], n: number): Grid[] {
  const soft = blur(x0[x0.length - 1])
  return Array.from({ length: n }, (_, c) => grid(soft.w, soft.h, (x, y) => 0.4 + 0.5 * Math.abs(at(soft, x, y)) + 0.05 * c))
}

// ---------- patches (DiT) ----------

export interface Patch {
  label: string
  r: number
  c: number
}

/** The mean of a 2×2 latent patch, per channel: a 4-vector describing what is in this patch. */
export function patchContent(latent: Grid[], r: number, c: number, p = 2): number[] {
  return latent.map((g) => {
    let s = 0
    for (let j = 0; j < p; j++) for (let i = 0; i < p; i++) s += at(g, c * p + i, r * p + j)
    return s / (p * p)
  })
}

/** Token vectors: the 16 numbers of a patch (4 channels × 2 × 2) times a seeded projection, as a stand-in for the learned `proj`. */
export function tokenVectors(latent: Grid[], patches: Patch[], dims: number, seed: number): { label: string; values: Float32Array }[] {
  const r = rng(seed)
  const W = Array.from({ length: dims }, () => Array.from({ length: 16 }, () => gauss(r) / 3))
  return patches.map(({ label, r: pr, c: pc }) => {
    const px: number[] = []
    for (const g of latent) for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) px.push(at(g, pc * 2 + i, pr * 2 + j))
    return { label, values: Float32Array.from(W, (row) => row.reduce((s, w, k) => s + w * px[k], 0)) }
  })
}

/** Sine waves of growing frequency and changing direction on the 16×16 patch grid: what positional encodings look like. */
export function positionMaps(count: number, n = 16): Grid[] {
  return Array.from({ length: count }, (_, i) => {
    const f = 0.6 + 0.45 * i, th = i * 0.9
    return grid(n, n, (x, y) => Math.sin((2 * Math.PI * f * (x * Math.cos(th) + y * Math.sin(th))) / n + i))
  })
}

/** Sinusoidal timestep embedding (sin | cos at geometric frequencies). */
export function timestepEmbedding(t: number, n = 64): Float32Array {
  const half = n / 2
  return Float32Array.from({ length: n }, (_, i) => {
    const w = Math.exp((-Math.log(10000) * (i % half)) / half)
    return i < half ? Math.sin(t * w) : Math.cos(t * w)
  })
}

/** How alike two patches are, from their content vectors (1 = identical, → 0 = very different). */
function likeness(a: number[], b: number[]): number {
  return Math.exp(-a.reduce((s, v, k) => s + (v - b[k]) ** 2, 0))
}

/**
 * Attention among a few named patches, based on where they are and what they contain: eyes look at eyes,
 * ears at ears, background at background. Rows sum to 1.
 */
export function patchAttention(latent: Grid[], patches: Patch[], seed: number, sigma = 4, content = 3.5): Grid {
  const r = rng(seed)
  const feats = patches.map((p) => patchContent(latent, p.r, p.c))
  const n = patches.length
  const g = grid(n, n, () => 0)
  for (let i = 0; i < n; i++) {
    const row = patches.map((q, j) => {
      const d2 = (patches[i].r - q.r) ** 2 + (patches[i].c - q.c) ** 2
      return -d2 / (2 * sigma * sigma) + content * likeness(feats[i], feats[j]) + 0.4 * r() + (i === j ? 0.8 : 0)
    })
    g.data.set(softmax(row), i * n)
  }
  return g
}

/** One attention head per grid: where a query patch looks on the whole 16×16 patch grid (some heads local, some content-driven, some global). */
export function headMaps(latent: Grid[], query: [number, number], heads: number, seed: number, n = 16): Grid[] {
  const r = rng(seed)
  const q = patchContent(latent, query[0], query[1])
  const content = Array.from({ length: n * n }, (_, k) => patchContent(latent, Math.floor(k / n), k % n))
  return Array.from({ length: heads }, (_, h) => {
    const kind = h % 4 // 0 local · 1 content · 2 wide · 3 content + local
    const sigma = kind === 0 ? 1.5 + r() : kind === 2 ? 6 + 3 * r() : 3.5
    const cw = kind === 1 ? 6 : kind === 3 ? 3.5 : 0.6
    const logits = Array.from({ length: n * n }, (_, k) => {
      const y = Math.floor(k / n), x = k % n
      const d2 = (y - query[0]) ** 2 + (x - query[1]) ** 2
      return -d2 / (2 * sigma * sigma) + cw * likeness(q, content[k]) + 0.5 * r()
    })
    return { w: n, h: n, data: Float32Array.from(softmax(logits)) }
  })
}

/** A sketch of the cartoon cat (white lines on black, 3 equal channels): the kind of hint a ControlNet "canny" model takes. */
export function edgeHint(size: number): Grid[] {
  const lum = luminance(catImage(size))
  const gx = conv(lum, kernels.edgeX), gy = conv(lum, kernels.edgeY)
  const e = grid(size, size, (x, y) => (Math.hypot(at(gx, x, y), at(gy, x, y)) > 0.7 ? 1 : 0))
  return [e, e, e]
}

// ---------- U-Net / ControlNet features ----------

/**
 * Plausible feature maps at a given U-Net level: random mixes of the latent channels, down-sampled to `size`.
 * `clean` in [0, 1] says how much of the clean image (vs. the noisy one) the features have understood, and `soft`
 * how many blur passes they went through (deeper = coarser, more abstract).
 */
export function levelMaps(xt: Grid[], x0: Grid[], size: number, count: number, seed: number, clean: number, soft = 0): Grid[] {
  const f = xt[0].w / size
  const r = rng(seed)
  const base = xt.map((g, c) => {
    let s = shrink(grid(g.w, g.h, (x, y) => (1 - clean) * at(g, x, y) + clean * at(x0[c], x, y)), f)
    for (let i = 0; i < soft; i++) s = blur(s)
    return s
  })
  return Array.from({ length: count }, () => {
    const w = base.map(() => gauss(r))
    return grid(size, size, (x, y) => Math.abs(base.reduce((s, g, c) => s + w[c] * at(g, x, y), 0)))
  })
}

/** Cross-attention of a few latent regions over a few prompt tokens: "green eyes" are read by the eye regions. */
export function crossAttention(regions: string[], tokens: string[], links: Record<string, string[]>, seed: number): Grid {
  const r = rng(seed)
  const g = grid(tokens.length, regions.length, () => 0)
  regions.forEach((reg, i) => {
    const row = tokens.map((t) => (links[reg]?.includes(t) ? 3 : 0) + (t === '<s>' ? 1.2 : 0) + 0.5 * r())
    g.data.set(softmax(row), i * tokens.length)
  })
  return g
}

/** One grey picture of a latent (mean of its first three channels), for a strip of denoising iterations. */
export function greyOf(latent: Grid[]): Grid {
  return grid(latent[0].w, latent[0].h, (x, y) => (at(latent[0], x, y) + at(latent[1], x, y) + at(latent[2], x, y)) / 3)
}

/** x_t of the same noise at several steps: the sampler's trajectory from static to picture. */
export function trajectory(x0: Grid[], eps: Grid[], steps: number[]): Grid[] {
  return steps.map((t) => greyOf(noisy(x0, eps, t === 0 ? 0.9999 : alphaBar(t))))
}
