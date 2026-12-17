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
