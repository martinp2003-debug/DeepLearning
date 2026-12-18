import type { Node3D, V3 } from './types'

/** Which gate slice an edge leaves from (or enters), if any. The edge label may name it ("γ₁, β₁"). */
export function gateIndex(gates: string[] | undefined, other: string, label?: string): number {
  if (!gates) return -1
  const named = label ? gates.findIndex((x) => label.startsWith(x)) : -1
  if (named >= 0) return named
  const letter = other === 'rn' || other === 'n' ? gates.find((x) => x === 'n' || x === 'h') : other
  return gates.findIndex((x) => x === letter)
}

const ARC_STEPS = 28

/** A bridge from the top of `a` to the top of `b` (or bottom to bottom), clear of what lies between. */
export function arc(a: Node3D, b: Node3D, between: Node3D[], over: boolean): V3[] {
  const s = over ? 1 : -1
  // Below a block comes its label: stay under it.
  const edge = (n: Node3D) => n.y + (s * n.h) / 2 + (over ? 0.08 : -1.1)
  const [y0, y1] = [edge(a), edge(b)]
  const peak = s * Math.max(...between.map((n) => s * edge(n)), s * y0, s * y1) + s * 0.9
  return Array.from({ length: ARC_STEPS + 1 }, (_, i): V3 => {
    const t = i / ARC_STEPS
    const base = y0 + (y1 - y0) * t
    return [a.x + (b.x - a.x) * t, base + (peak - base) * (1 - Math.abs(2 * t - 1) ** 3), 0]
  })
}

/** From the right side of `a` to the left side of `b`, slightly raised. */
export function bridge(a: Node3D, b: Node3D): V3[] {
  const [x0, x1] = [a.x + a.w / 2 + 0.08, b.x - b.w / 2 - 0.1]
  const rise = Math.min(1, (x1 - x0) * 0.12)
  return Array.from({ length: ARC_STEPS + 1 }, (_, i): V3 => {
    const t = i / ARC_STEPS
    return [x0 + (x1 - x0) * t, a.y + (b.y - a.y) * t + 4 * rise * t * (1 - t), (b.d / 2) * t]
  })
}
