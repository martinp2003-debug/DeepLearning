/**
 * Hand-drawn SVG paths (Excalidraw look), deterministic: the same seed always gives the same
 * wobble, so nothing flickers between renders. Reuses the PRNG of the 3D view.
 */
import { hashSeed, rng } from '../viz3d/sketch'
import type { Pt } from './layout'

const f = (v: number) => v.toFixed(1)

/** A rectangle outline drawn twice with slightly bowed, overshooting strokes. */
export function roughRect(x: number, y: number, w: number, h: number, seed: string, amp = 1.4): string {
  const parts: string[] = []
  for (let pass = 0; pass < 2; pass++) {
    const r = rng(hashSeed(`${seed}#${pass}`))
    const j = (a = amp) => (r() - 0.5) * 2 * a
    const corners: Pt[] = [
      { x, y },
      { x: x + w, y },
      { x: x + w, y: y + h },
      { x, y: y + h },
    ]
    for (let i = 0; i < 4; i++) {
      const a = corners[i]
      const b = corners[(i + 1) % 4]
      const len = Math.hypot(b.x - a.x, b.y - a.y)
      const ux = (b.x - a.x) / len
      const uy = (b.y - a.y) / len
      const over = 1 + r() * 3
      const sx = a.x - ux * over * (pass ? 0.4 : 1) + j()
      const sy = a.y - uy * over * (pass ? 0.4 : 1) + j()
      const ex = b.x + ux * over + j()
      const ey = b.y + uy * over + j()
      // Bow: control point off the middle, perpendicular to the side.
      const bow = j(Math.min(2.2, len / 60))
      const cx = (sx + ex) / 2 - uy * bow
      const cy = (sy + ey) / 2 + ux * bow
      parts.push(`M${f(sx)} ${f(sy)}Q${f(cx)} ${f(cy)} ${f(ex)} ${f(ey)}`)
    }
  }
  return parts.join('')
}

/**
 * A path through `points`; each segment is a cubic with horizontal tangents (or vertical when
 * `vertical`), lightly jittered. Returns the path and the arrow head at the end.
 */
export function roughEdge(points: Pt[], seed: string, vertical = false, amp = 1.2): { d: string; head: string } {
  const r = rng(hashSeed(seed))
  const j = () => (r() - 0.5) * 2 * amp
  let d = `M${f(points[0].x)} ${f(points[0].y)}`
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1]
    const b = points[i]
    if (vertical) {
      const dy = (b.y - a.y) / 2
      d += `C${f(a.x + j())} ${f(a.y + dy)} ${f(b.x + j())} ${f(b.y - dy)} ${f(b.x)} ${f(b.y)}`
    } else {
      const dx = (b.x - a.x) / 2
      d += `C${f(a.x + dx)} ${f(a.y + j())} ${f(b.x - dx)} ${f(b.y + j())} ${f(b.x)} ${f(b.y)}`
    }
  }
  const end = points[points.length - 1]
  const prev = points[points.length - 2]
  // Tangent at the end of the last cubic: horizontal (or vertical), pointing along the segment.
  const dir = vertical ? { x: 0, y: Math.sign(end.y - prev.y) || 1 } : { x: Math.sign(end.x - prev.x) || 1, y: 0 }
  return { d, head: arrowHead(end, dir, r) }
}

/** A straight wobbly line a→b with an arrow head (used by the unrolled grid). */
export function roughLine(a: Pt, b: Pt, seed: string, amp = 1): { d: string; head: string } {
  const r = rng(hashSeed(seed))
  const j = () => (r() - 0.5) * 2 * amp
  const mx = (a.x + b.x) / 2 + j()
  const my = (a.y + b.y) / 2 + j()
  const len = Math.hypot(b.x - a.x, b.y - a.y) || 1
  return { d: `M${f(a.x)} ${f(a.y)}Q${f(mx)} ${f(my)} ${f(b.x)} ${f(b.y)}`, head: arrowHead(b, { x: (b.x - a.x) / len, y: (b.y - a.y) / len }, r) }
}

function arrowHead(end: Pt, dir: Pt, r: () => number): string {
  const size = 8
  const spread = 0.45
  const back = { x: -dir.x, y: -dir.y }
  const rot = (v: Pt, ang: number) => ({ x: v.x * Math.cos(ang) - v.y * Math.sin(ang), y: v.x * Math.sin(ang) + v.y * Math.cos(ang) })
  const l = rot(back, spread + (r() - 0.5) * 0.1)
  const rr = rot(back, -spread + (r() - 0.5) * 0.1)
  return `M${f(end.x + l.x * size)} ${f(end.y + l.y * size)}L${f(end.x)} ${f(end.y)}L${f(end.x + rr.x * size)} ${f(end.y + rr.y * size)}`
}
