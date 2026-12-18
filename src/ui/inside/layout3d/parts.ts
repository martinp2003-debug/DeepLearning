import { scaleDim } from '../../viz3d/layout'
import type { Box3D, Part3D, V3 } from './types'
import type { InternalKind, InternalNode, InternalGraph } from '@/engine'
import { spatialBoxes } from '../layout-vision'
import { generativeParts } from '../layout3d-generative/parts'
import { roleOfKind, roleOfNode, type Role } from '../../palette'

/** Above this many heads, only this many slices are drawn (the label keeps the real count). */
export const MAX_SLICES = 32

const matrixDim = (n: number) => 0.8 * scaleDim(n)

const vectorDim = (n: number) => 0.42 * scaleDim(n)

const slabDim = (n: number) => 0.72 * scaleDim(n)

/** Attention-head slices: `n` boxes w × h stacked along Z, centred on 0, front one last. */
export function headSlices(heads: number, w: number, h: number): Box3D[] {
  const n = Math.min(heads, MAX_SLICES)
  const pitch = n > 1 ? Math.min(0.42, 3 / (n - 1)) : 0
  const d = n > 1 ? pitch * 0.3 : 0.14
  return Array.from({ length: n }, (_, i) => ({ x: 0, y: 0, z: (i - (n - 1) / 2) * pitch, w, h, d }))
}

/** G equal bars of height `h` from top to bottom, centred on 0, `gap` apart. */
export function gateSlices(gates: number, h: number, gap = 0): Box3D[] {
  const step = h + gap
  return Array.from({ length: gates }, (_, i) => ({ x: 0, y: ((gates - 1) / 2 - i) * step, z: 0, w: 0.62, h, d: 0.62 }))
}

/** RNN slices look like the gate they feed; other slices (adaLN) keep the colour of a split. */
const gateKind = (g: string): InternalKind => (/^[gnh]$/.test(g) ? 'activation' : /^[iforz]$/.test(g) ? 'gate' : 'split')

/** Letter or operator written on a block. */
function faceOf(n: InternalNode, attention: boolean): string | undefined {
  if (attention) return { q: 'Q', k: 'K', v: 'V', x: n.label === 'X' ? 'X' : 'x', mem: 'm', y: 'Y' }[n.id]
  if (n.kind === 'gate') return n.id
  if (n.kind === 'activation' && n.id.length === 1) return n.id
  if (n.kind === 'elementwise' && !n.gates) return /[+⊙]/.exec(n.label)?.[0].replace('⊙', '×')
  return undefined
}

/** Blocks of a node, centred on the origin. Parts of the node's own kind take its colour role. */
export function nodeParts(n: InternalNode, g: InternalGraph): Part3D[] {
  const role = roleOfNode(n)
  return shapeParts(n, g).map((p) => (p.role || p.kind !== n.kind ? p : { ...p, role }))
}

/** Colour roles visible in the drawing of a node: what the legend has to explain. */
export const drawnRoles = (n: InternalNode, g: InternalGraph): Role[] =>
  nodeParts(n, g).filter((p) => !p.color).map((p) => p.role ?? roleOfKind(p.kind))

function shapeParts(n: InternalNode, g: InternalGraph): Part3D[] {
  if (n.channelGroups) {
    const [, , h, w] = n.shapes[0]
    return headSlices(Math.min(n.channelGroups, 6), slabDim(w), slabDim(h)).map((slice) => ({ ...slice, kind: 'linear' }))
  }
  if (n.spatial) {
    const gridSize = n.spatial.kind === 'grid' ? Math.min(n.spatial.size, 16) : 5
    return [{
      x: 0, y: 0, z: 0, w: 2.5, h: 2.5, d: 0.18, kind: n.kind,
      grid: { rows: gridSize, cols: gridSize, masked: false }, outlines: spatialBoxes(n.spatial),
    }]
  }
  const special = generativeParts(n, g)
  if (special) return special
  if (n.detail) return miniature(n.detail)
  const shape = (n.shapes[0] ?? []).slice(1)
  const last = shape[shape.length - 1] ?? 1
  const a = g.attention

  if (a) {
    const heads = n.heads ?? 1
    const E = matrixDim(a.embed)
    if (n.kind === 'matmul' || n.kind === 'softmax') {
      // (h, L, S) scores, or the (h, L, d_k) product A·V.
      if (last === a.keyLength && n.id !== 'av') {
        const grid = { rows: Math.min(a.queryLength, 8), cols: Math.min(a.keyLength, 8), masked: a.masked }
        return headSlices(heads, matrixDim(a.keyLength), matrixDim(a.queryLength)).map((b) => ({ ...b, kind: n.kind, grid }))
      }
    }
    const rows = matrixDim(shape[shape.length - 2] ?? 1)
    if (n.heads) return headSlices(heads, Math.max(E / heads, 0.3), rows).map((b) => ({ ...b, kind: n.kind }))
    const bands = n.kind === 'linear' || n.kind === 'concat' ? (n.id === 'out' ? undefined : Math.min(a.heads, MAX_SLICES)) : undefined
    return [{ x: 0, y: 0, z: 0, w: E, h: rows, d: 0.24, kind: n.kind, face: faceOf(n, true), bands }]
  }

  if (shape.length <= 1) {
    if (n.gates) {
      const open = n.kind === 'split'
      const tinted = open || n.kind === 'elementwise'
      const part = last / (open ? 1 : n.gates.length)
      return gateSlices(n.gates.length, vectorDim(part), open ? 0.22 : 0).map((b, i) => ({
        ...b,
        kind: tinted ? gateKind(n.gates![i]) : n.kind,
        face: tinted ? n.gates![i] : undefined,
      }))
    }
    // A sequence of ids has no feature axis: a row of positions. Otherwise a feature vector.
    if (n.id === 'ids') return [{ x: 0, y: 0, z: 0, w: 0.3, h: 0.3, d: slabDim(last), kind: n.kind }]
    return [{ x: 0, y: 0, z: 0, w: 0.62, h: vectorDim(last), d: 0.62, kind: n.kind, face: faceOf(n, false) }]
  }

  // (L, F) sequence, like the network view. Adds and norms keep the shape: thinner.
  const thin = n.kind === 'residual' || n.kind === 'norm' || n.kind === 'activation'
  return [{ x: 0, y: 0, z: 0, w: thin ? 0.16 : 0.3, h: slabDim(last), d: slabDim(shape[0]), kind: n.kind }]
}

/** A glass box with a small version of what is inside. */
function miniature(detail: InternalGraph): Part3D[] {
  const box: Part3D = { x: 0, y: 0, z: 0, w: 3.2, h: 2.7, d: 1.9, kind: 'block', glass: true }
  const a = detail.attention
  if (a) {
    const qkv = ['Q', 'K', 'V'].map((face, i): Part3D => ({ x: -1.08, y: 0.8 - i * 0.8, z: 0, w: 0.66, h: 0.62, d: 0.12, kind: 'linear', face }))
    const n = Math.min(a.heads, 8)
    const pitch = n > 1 ? 1.4 / (n - 1) : 0
    const scores = Array.from({ length: n }, (_, i): Part3D => ({
      x: 0.12, y: 0.3, z: n > 1 ? -0.7 + i * pitch : 0, w: 0.9, h: 0.9, d: 0.05, kind: 'matmul', grid: { rows: 4, cols: 4, masked: a.masked },
    }))
    return [box, ...qkv, ...scores, { x: 1.18, y: 0, z: 0, w: 0.56, h: 0.8, d: 0.12, kind: 'linear' }]
  }
  // E → F → F → E: one slab per computing step.
  const steps = detail.nodes.filter((n) => n.kind !== 'input' && n.kind !== 'output')
  const dims = steps.map((n) => n.shapes[0][n.shapes[0].length - 1])
  const top = Math.max(...dims.map(scaleDim))
  return [
    box,
    ...steps.map((n, i): Part3D => ({
      x: steps.length > 1 ? -0.95 + (1.9 * i) / (steps.length - 1) : 0, y: 0, z: 0, w: 0.2, h: (2 * scaleDim(dims[i])) / top, d: 1.2, kind: n.kind, role: roleOfNode(n),
    })),
  ]
}

export function extent(parts: Box3D[]): { min: V3; max: V3 } {
  const min: V3 = [Infinity, Infinity, Infinity]
  const max: V3 = [-Infinity, -Infinity, -Infinity]
  for (const p of parts) {
    const c: V3 = [p.x, p.y, p.z]
    const s: V3 = [p.w, p.h, p.d]
    for (let i = 0; i < 3; i++) {
      min[i] = Math.min(min[i], c[i] - s[i] / 2)
      max[i] = Math.max(max[i], c[i] + s[i] / 2)
    }
  }
  return { min, max }
}

export const boxOf = ({ min, max }: { min: V3; max: V3 }): Box3D => ({
  x: (min[0] + max[0]) / 2, y: (min[1] + max[1]) / 2, z: (min[2] + max[2]) / 2,
  w: max[0] - min[0], h: max[1] - min[1], d: max[2] - min[2],
})

export const moveTo = <T extends Box3D>(b: T, dx: number, dy: number, dz: number): T => ({ ...b, x: b.x + dx, y: b.y + dy, z: b.z + dz })

export const scaled = (p: Part3D, k: number): Part3D => ({ ...p, x: p.x * k, y: p.y * k, z: p.z * k, w: p.w * k, h: p.h * k, d: p.d * k })
