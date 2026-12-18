/** Deterministic hand-drawn jitter helpers (seeded, so nothing flickers between renders). */

/** FNV-1a hash of a string -> 32-bit seed. */
export function hashSeed(s: string): number {
  let h = 0x811c9dc5
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 0x01000193)
  }
  return h >>> 0
}

/** mulberry32 PRNG: returns a function producing floats in [0, 1). */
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

type V3 = [number, number, number]

/**
 * The 12 edges of an axis-aligned box centered at `c`, each drawn `passes` times as a slightly
 * wobbly stroke (jittered endpoints, small overshoot). Returns flat segment positions.
 */
export function sketchBoxEdges(c: V3, size: V3, seed: string, passes: number, amp: number): number[] {
  const hx = size[0] / 2
  const hy = size[1] / 2
  const hz = size[2] / 2
  const corner = (i: number): V3 => [c[0] + (i & 1 ? hx : -hx), c[1] + (i & 2 ? hy : -hy), c[2] + (i & 4 ? hz : -hz)]
  const edges: [number, number][] = []
  for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) if (!(i & bit)) edges.push([i, i | bit])

  const out: number[] = []
  for (let p = 0; p < passes; p++) {
    const rand = rng(hashSeed(`${seed}#${p}`))
    const j = () => (rand() - 0.5) * 2 * amp
    for (const [ia, ib] of edges) {
      const a = corner(ia)
      const b = corner(ib)
      const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) || 1
      const over = (0.02 + rand() * 0.05) * Math.min(1, len)
      const dir: V3 = [(b[0] - a[0]) / len, (b[1] - a[1]) / len, (b[2] - a[2]) / len]
      out.push(
        a[0] - dir[0] * over + j(), a[1] - dir[1] * over + j(), a[2] - dir[2] * over + j(),
        b[0] + dir[0] * over + j(), b[1] + dir[1] * over + j(), b[2] + dir[2] * over + j(),
      )
    }
  }
  return out
}

/** A wobbly arrow from a to b (shaft + 2 head strokes). Flat segment positions. */
export function sketchArrow(a: V3, b: V3, seed: string, amp: number): number[] {
  const rand = rng(hashSeed(seed))
  const j = () => (rand() - 0.5) * 2 * amp
  const dx = b[0] - a[0]
  const len = Math.abs(dx) || 1
  const head = Math.min(0.22, len * 0.4)
  const s = Math.sign(dx) || 1
  const mid: V3 = [(a[0] + b[0]) / 2 + j(), (a[1] + b[1]) / 2 + j(), (a[2] + b[2]) / 2]
  return [
    a[0], a[1], a[2], mid[0], mid[1], mid[2],
    mid[0], mid[1], mid[2], b[0], b[1] + j() * 0.5, b[2],
    b[0], b[1], b[2], b[0] - s * head, b[1] + head * 0.6 + j(), b[2],
    b[0], b[1], b[2], b[0] - s * head, b[1] - head * 0.6 + j(), b[2],
  ]
}

const CURVE_STEPS = 24

/** Points of a smooth curve through `pts`, leaving and arriving along `axis`. */
function curvePoints(pts: V3[], axis: 'x' | 'y'): V3[] {
  const k = axis === 'x' ? 0 : 1
  const out: V3[] = [pts[0]]
  const per = Math.max(6, Math.round(CURVE_STEPS / (pts.length - 1)))
  for (let s = 0; s + 1 < pts.length; s++) {
    const a = pts[s]
    const b = pts[s + 1]
    // Cubic Bézier with both tangents along the axis.
    const c1: V3 = [...a]
    const c2: V3 = [...b]
    const reach = (b[k] - a[k]) / 2
    c1[k] += reach
    c2[k] -= reach
    for (let i = 1; i <= per; i++) {
      const t = i / per
      const m = 1 - t
      const f = (d: number) => m * m * m * a[d] + 3 * m * m * t * c1[d] + 3 * m * t * t * c2[d] + t * t * t * b[d]
      out.push([f(0), f(1), f(2)])
    }
  }
  return out
}

/** A wobbly curved arrow through `pts` (`free`: exactly these points). Dashed = every other stretch is left out. Flat segment positions. */
export function sketchCurve(pts: V3[], axis: 'x' | 'y' | 'free', seed: string, amp: number, dashed = false): number[] {
  const line = axis === 'free' ? pts : curvePoints(pts, axis)
  const rand = rng(hashSeed(seed))
  const j = () => (rand() - 0.5) * 2 * amp
  // Low-frequency wobble: a new offset every few points, the ends stay put.
  const wob = line.map((p, i): V3 => (i === 0 || i === line.length - 1 || i % 4 ? p : [p[0] + j(), p[1] + j(), p[2] + j()]))
  const out: number[] = []
  let drawn = 0
  for (let i = 1; i < wob.length; i++) {
    const a = wob[i - 1]
    const b = wob[i]
    const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])
    if (!dashed) {
      out.push(...a, ...b)
      continue
    }
    // Dashes of 0.16 every 0.28 units along the whole curve.
    const at = (s: number): V3 => [a[0] + ((b[0] - a[0]) * s) / len, a[1] + ((b[1] - a[1]) * s) / len, a[2] + ((b[2] - a[2]) * s) / len]
    for (let k = Math.floor(drawn / 0.28); len > 0 && k * 0.28 < drawn + len; k++) {
      const s0 = Math.max(0, k * 0.28 - drawn)
      const s1 = Math.min(len, k * 0.28 + 0.16 - drawn)
      if (s1 > s0) out.push(...at(s0), ...at(s1))
    }
    drawn += len
  }
  // Head: two strokes opening sideways to the last direction.
  const end = wob[wob.length - 1]
  const prev = wob[Math.max(0, wob.length - 3)]
  const d: V3 = [end[0] - prev[0], end[1] - prev[1], end[2] - prev[2]]
  const n = Math.hypot(...d) || 1
  const flat = axis === 'free' ? Math.abs(d[0]) > Math.abs(d[1]) : axis === 'x'
  const side: V3 = flat ? [0, 1, 0] : [1, 0, 0]
  const head = 0.26
  for (const s of [1, -1]) out.push(...end, ...([0, 1, 2].map((i) => end[i] - (d[i] / n) * head + s * side[i] * head * 0.5) as V3))
  return out
}
