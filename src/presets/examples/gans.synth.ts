/**
 * Helpers for the GAN demos (faces, feature maps that sharpen with resolution, critic maps, style vectors).
 * Pure TS, seeded, cheap. Everything here is an *approximation* meant to look plausible, not a real network.
 */
import type { Grid } from './types'
import { conv, gauss, grid, kernels, luminance, mix, rng } from './synth'

type Rgb = [number, number, number]

const clamp01 = (x: number) => Math.max(0, Math.min(1, x))

// ---------- faces ----------

export interface FaceOpts {
  skin?: Rgb
  hair?: Rgb
  bg?: Rgb
  shirt?: Rgb
  eye?: Rgb
  /** −1 (frown) … 1 (big smile). */
  smile?: number
  /** Vertical shift of the right eye (a typical GAN glitch when ≠ 0). */
  eyeDy?: number
  /** How far the hair hangs below the chin line (0 … 0.3). */
  hairLen?: number
}

/** A cartoon portrait, RGB in [0, 1]. Smooth edges so it can be shown at 64 or 128 pixels. */
export function faceImage(size = 64, o: FaceOpts = {}): Grid[] {
  const skin = o.skin ?? [0.94, 0.76, 0.62]
  const hair = o.hair ?? [0.25, 0.15, 0.1]
  const bg = o.bg ?? [0.62, 0.78, 0.9]
  const shirt = o.shirt ?? [0.3, 0.45, 0.75]
  const eyeCol = o.eye ?? [0.25, 0.45, 0.6]
  const smile = o.smile ?? 0.5
  const eyeDy = o.eyeDy ?? 0
  const hairLen = o.hairLen ?? 0.1
  const cov = (d: number) => clamp01(0.5 - d * size)
  const ell = (u: number, v: number, cx: number, cy: number, rx: number, ry: number) =>
    (Math.hypot((u - cx) / rx, (v - cy) / ry) - 1) * Math.min(rx, ry)
  const seg = (u: number, v: number, ax: number, ay: number, bx: number, by: number) => {
    const dx = bx - ax, dy = by - ay
    const t = clamp01(((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy))
    return Math.hypot(u - ax - t * dx, v - ay - t * dy)
  }
  const over = (c: Rgb, col: Rgb, a: number): Rgb => [c[0] + (col[0] - c[0]) * a, c[1] + (col[1] - c[1]) * a, c[2] + (col[2] - c[2]) * a]
  const px = (x: number, y: number): Rgb => {
    const u = (x + 0.5) / size, v = (y + 0.5) / size
    let c: Rgb = bg.map((b) => b * (0.82 + 0.18 * (1 - v))) as Rgb
    c = over(c, shirt, cov(ell(u, v, 0.5, 1.02, 0.4, 0.22)))
    c = over(c, hair, cov(ell(u, v, 0.5, 0.5, 0.33, 0.4)) * (v < 0.62 + hairLen ? 1 : 0))
    c = over(c, skin.map((s) => s * 0.82) as Rgb, cov(Math.max(Math.abs(u - 0.5) - 0.06, Math.abs(v - 0.86) - 0.08)) * (v > 0.75 ? 1 : 0))
    const face = cov(ell(u, v, 0.5, 0.54, 0.22, 0.28))
    const shade = 0.88 + 0.12 * (1 - Math.min(1, Math.abs(u - 0.5) / 0.22) ** 2)
    c = over(c, skin.map((s) => s * shade) as Rgb, face)
    c = over(c, hair, face * clamp01((0.3 + 0.045 * Math.sin(u * 15) - v) * size * 0.6))
    for (const [ex, ey] of [[0.4, 0.5], [0.6, 0.5 + eyeDy]]) {
      c = over(c, [0.97, 0.97, 0.97], cov(ell(u, v, ex, ey, 0.058, 0.034)))
      c = over(c, eyeCol, cov(Math.hypot(u - ex, v - ey) - 0.027))
      c = over(c, [0.05, 0.05, 0.07], cov(Math.hypot(u - ex, v - ey) - 0.013))
      c = over(c, hair, cov(seg(u, v, ex - 0.06, ey - 0.062, ex + 0.06, ey - 0.07) - 0.008))
    }
    c = over(c, skin.map((s) => s * 0.78) as Rgb, cov(seg(u, v, 0.5, 0.52, 0.485, 0.62) - 0.006) * 0.8)
    const mu = (u - 0.5) / 0.09
    if (Math.abs(mu) < 1) {
      const ym = 0.7 + smile * 0.03 * (1 - mu * mu)
      c = over(c, [0.78, 0.3, 0.34], cov(Math.abs(v - ym) - (0.011 + 0.008 * Math.max(0, smile) * (1 - mu * mu))))
    }
    return c
  }
  const pix = Array.from({ length: size * size }, (_, i) => px(i % size, Math.floor(i / size)))
  return [0, 1, 2].map((ch) => grid(size, size, (x, y) => pix[y * size + x][ch]))
}

/** The faces used across the GAN demos. */
export const faces = {
  fake: (size: number) => faceImage(size, { skin: [0.9, 0.7, 0.55], hair: [0.3, 0.17, 0.08], smile: 0.7, bg: [0.7, 0.82, 0.78], shirt: [0.75, 0.3, 0.3], hairLen: 0.15 }),
  real: (size: number) => faceImage(size, { skin: [0.97, 0.8, 0.68], hair: [0.78, 0.55, 0.22], smile: 0.9, bg: [0.88, 0.8, 0.7], shirt: [0.2, 0.55, 0.5], eye: [0.3, 0.5, 0.25], hairLen: 0.2 }),
  glitchy: (size: number) => faceImage(size, { skin: [0.88, 0.68, 0.56], hair: [0.2, 0.12, 0.1], smile: -0.2, eyeDy: 0.07, bg: [0.55, 0.65, 0.8] }),
}

export function addCheckerboard(img: Grid[], amp: number): Grid[] {
  return img.map((g) => grid(g.w, g.h, (x, y) => clamp01(g.data[y * g.w + x] + (((x + y) & 1) === 0 ? amp : -amp))))
}

// ---------- resampling and normalisation ----------

/** Area average when shrinking, bilinear when enlarging. */
export function resample(g: Grid, w: number, h: number): Grid {
  if (w <= g.w && h <= g.h) {
    return grid(w, h, (x, y) => {
      const x0 = Math.floor((x * g.w) / w), x1 = Math.max(x0 + 1, Math.floor(((x + 1) * g.w) / w))
      const y0 = Math.floor((y * g.h) / h), y1 = Math.max(y0 + 1, Math.floor(((y + 1) * g.h) / h))
      let s = 0
      for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) s += g.data[j * g.w + i]
      return s / ((x1 - x0) * (y1 - y0))
    })
  }
  return grid(w, h, (x, y) => {
    const fx = Math.max(0, Math.min(g.w - 1, ((x + 0.5) * g.w) / w - 0.5))
    const fy = Math.max(0, Math.min(g.h - 1, ((y + 0.5) * g.h) / h - 0.5))
    const x0 = Math.floor(fx), y0 = Math.floor(fy)
    const x1 = Math.min(g.w - 1, x0 + 1), y1 = Math.min(g.h - 1, y0 + 1)
    const tx = fx - x0, ty = fy - y0
    const d = g.data
    return (d[y0 * g.w + x0] * (1 - tx) + d[y0 * g.w + x1] * tx) * (1 - ty) + (d[y1 * g.w + x0] * (1 - tx) + d[y1 * g.w + x1] * tx) * ty
  })
}

export function zscore(g: Grid): Grid {
  let m = 0
  for (const v of g.data) m += v
  m /= g.data.length
  let s = 0
  for (const v of g.data) s += (v - m) ** 2
  const sd = Math.sqrt(s / g.data.length) || 1
  return { ...g, data: g.data.map((v) => (v - m) / sd) }
}

export function leaky(g: Grid, slope = 0.2): Grid {
  return { ...g, data: g.data.map((v) => (v < 0 ? slope * v : v)) }
}

export function blurImage(img: Grid[], passes: number): Grid[] {
  let out = img
  for (let i = 0; i < passes; i++) out = out.map((g) => conv(g, kernels.blur))
  return out
}

// ---------- generator / synthesis feature maps ----------

/**
 * `count` plausible feature maps of a picture at resolution r×r: random colour mixes of the target
 * (early layers = coarse, noisy layouts; `noise` fades as the picture is refined), some of them edge-like.
 */
export function featureMaps(img: Grid[], r: number, count: number, seed: number, noise: number): Grid[] {
  const rnd = rng(seed)
  const base = img.map((g) => resample(g, r, r))
  const nr = r >= 8 ? r / 2 : r
  return Array.from({ length: count }, (_, i) => {
    let m = zscore(mix(base, [gauss(rnd), gauss(rnd), gauss(rnd)]))
    if (i % 3 === 2 && r >= 8) m = zscore(conv(m, kernels.laplace))
    const n = resample(grid(nr, nr, () => gauss(rnd)), r, r)
    return zscore(mix([m, n], [1 - noise, noise * 1.2]))
  })
}

/** Per-channel gain from a style vector: some maps get amplified, others muted. */
export function modulate(maps: Grid[], seed: number): Grid[] {
  const rnd = rng(seed)
  return maps.map((g) => {
    const s = 0.35 + 1.4 * rnd()
    return { ...g, data: g.data.map((v) => v * s) }
  })
}

// ---------- critic / discriminator ----------

export interface CriticTrace {
  c1: Grid[]
  c2: Grid[]
  c3: Grid[]
  c4: Grid[]
  /** InstanceNorm view of c2 / c4: each map normalised on its own. */
  n2: Grid[]
  n4: Grid[]
}

/** Where a critic would "look" for flaws: a bump on the odd eye plus the checkerboard energy, in 64×64 coordinates. */
export function suspectField(eyeDy: number, artifact: number): Grid {
  return grid(64, 64, (x, y) => {
    const u = (x + 0.5) / 64, v = (y + 0.5) / 64
    return artifact * 0.5 + Math.exp(-((u - 0.6) ** 2 + (v - 0.5 - eyeDy) ** 2) / 0.004) * 2 * (eyeDy ? 1 : 0)
  })
}

function nextMaps(prev: Grid[], count: number, seed: number): Grid[] {
  const r = rng(seed)
  return Array.from({ length: count }, () => {
    const w = prev.map(() => gauss(r) * 0.6)
    const k = Array.from({ length: 4 }, () => Array.from({ length: 4 }, () => gauss(r) / 4))
    return leaky(zscore(conv(mix(prev, w), k, 2, 1)))
  })
}

/** Feature maps of the 4 strided convolutions of a critic (64 → 32 → 16 → 8 → 4), 8 shown per layer. */
export function criticTrace(img: Grid[], seed: number, suspect?: Grid): CriticTrace {
  const lum = luminance(img)
  const checker = [[1, -1, 1], [-1, 1, -1], [1, -1, 1]]
  const s2 = (k: number[][]) => conv(lum, k, 2, 1)
  const c1 = [
    s2(kernels.edgeX), s2(kernels.edgeY), s2(kernels.diag), s2(checker), s2(kernels.laplace),
    resample(mix([img[0], img[2]], [1, -1]), 32, 32), resample(mix([img[1], img[0]], [1, -0.6]), 32, 32), resample(lum, 32, 32),
  ].map((g) => leaky(g))
  const c2 = nextMaps(c1, 8, seed)
  const c3 = nextMaps(c2, 8, seed + 1)
  const c4 = nextMaps(c3, 8, seed + 2)
  if (suspect) {
    c2[0] = resample(suspect, 16, 16)
    c3[0] = resample(suspect, 8, 8)
    c4[0] = resample(suspect, 4, 4)
  }
  return { c1, c2, c3, c4, n2: c2.map(zscore), n4: c4.map(zscore) }
}

// ---------- StyleGAN mapping network ----------

export function noiseVector(n: number, seed: number): Float32Array {
  const r = rng(seed)
  return Float32Array.from({ length: n }, () => gauss(r))
}

/**
 * Walks from the raw noise z (t = 0) to an organised style vector w (t = 1): values group into bands,
 * the way separate attributes get their own directions. Illustration only.
 */
export function styleVector(z: Float32Array, t: number, seed: number): Float32Array {
  const r = rng(seed)
  const band = 32
  const levels = Array.from({ length: Math.ceil(z.length / band) }, () => gauss(r) * 1.4)
  const wobble = Float32Array.from({ length: z.length }, () => gauss(r) * 0.35)
  const a = Math.sqrt(Math.max(0, 1 - t * t))
  return Float32Array.from(z, (v, i) => a * v + t * (levels[Math.floor(i / band)] + wobble[i]))
}
