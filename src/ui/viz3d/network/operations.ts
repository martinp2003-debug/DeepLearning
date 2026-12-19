import * as THREE from 'three'
import type { Block } from '../layout'
import { hashSeed, rng } from '../sketch'
import { lineGeometry, type ThemeName, type V3 } from '../stage/scene'
import { ROLES } from '../../palette'

type WindowOperation = Extract<NonNullable<Block['operation']>, { kind: 'window' }>
type Quad = [V3, V3, V3, V3]

function patch(block: Block, side: 1 | -1, span: number[], cell: boolean): Quad {
  const rank = span.length
  const spatial = block.shape.slice(1)
  // Volume slices are packed along Y. The outline shows their projected footprint.
  const rows = span.slice(0, -1).reduce((a, b) => a * b, 1)
  const totalRows = spatial.slice(0, -1).reduce((a, b) => a * b, 1)
  const visual = (extent: number, ratio: number) => Math.min(extent, Math.max(cell ? 0.095 : 0.32, extent * ratio))
  const height = visual(block.h, rank === 1 ? span[0] / spatial[0] : rows / totalRows)
  const width = rank === 1 ? block.d * 0.75 : visual(block.d, span[rank - 1] / spatial[rank - 1])
  const top = Math.min(block.h, block.h * 0.79 + height / 2)
  const front = block.z + block.d / 2
  const x = block.x + side * (block.w / 2 + 0.008)
  return [[x, top, front - width], [x, top, front], [x, top - height, front], [x, top - height, front - width]]
}

export function windowGeometry(a: Block, b: Block, operation: WindowOperation) {
  const cell = operation.size.map(() => 1)
  return {
    input: patch(a, 1, operation.reverse ? cell : operation.span, operation.reverse),
    output: patch(b, -1, operation.reverse ? operation.span : cell, !operation.reverse),
  }
}

function sketchLine(a: V3, b: V3, random: () => number): number[] {
  const mid = a.map((v, i) => (v + b[i]) / 2)
  mid[1] += (random() - 0.5) * 0.022
  return [...a, ...mid, ...mid, ...b]
}

function outline(q: Quad, random: () => number): number[] {
  return q.flatMap((p, i) => sketchLine(p, q[(i + 1) % 4], random))
}

function grid(q: Quad, rows: number, columns: number, random: () => number): number[] {
  const at = (a: V3, b: V3, f: number): V3 => [a[0], a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])]
  const lines: number[] = []
  for (let i = 1; i < rows; i++) lines.push(...sketchLine(at(q[0], q[3], i / rows), at(q[1], q[2], i / rows), random))
  for (let i = 1; i < columns; i++) lines.push(...sketchLine(at(q[0], q[1], i / columns), at(q[3], q[2], i / columns), random))
  return lines
}

function fill(q: Quad, color: THREE.Color): THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial> {
  return new THREE.Mesh(lineGeometry([...q[0], ...q[1], ...q[2], ...q[0], ...q[2], ...q[3]]),
    new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, depthWrite: false }))
}

/** Returns the operation's highlight handler. These objects never participate in picking. */
export function addOperation(group: THREE.Group, a: Block, b: Block, theme: ThemeName, dense: boolean): ((active: boolean) => void) | undefined {
  const operation = b.operation
  if (!operation) return
  const random = rng(hashSeed(b.id + ':operation'))
  const role = operation.kind === 'window' ? operation.role : operation.kind === 'linear' ? 'linear' : 'fixed'
  const color = new THREE.Color(ROLES[role].color)
  color.multiplyScalar(theme === 'light' ? 0.25 : 0.62)
  const positions: number[] = []
  const detail: number[] = []
  const focus: number[] = []
  const fills: ReturnType<typeof fill>[] = []

  if (operation.kind === 'window') {
    const { input, output } = windowGeometry(a, b, operation)
    positions.push(...outline(input, random), ...outline(output, random))
    for (const [i, p] of input.entries()) {
      (i === 0 || i === 2 ? positions : detail).push(...sketchLine(p, output[i], random))
    }
    fills.push(fill(input, color), fill(output, color))
    const [rows, columns = 1] = operation.size
    if (operation.size.length < 3 && rows <= 7 && columns <= 7 && operation.size.every((n, i) => n === operation.span[i])) {
      focus.push(...grid(operation.reverse ? output : input, rows, columns, random))
    }
    if (operation.role === 'conv') {
      // The front edge of the selected output cell repeats along the output channel axis.
      const z = output[1][2] + 0.009
      const end = b.x + b.w / 2
      for (const y of [output[1][1], output[2][1]]) {
        focus.push(...sketchLine([output[1][0], y, z], [end, y, z], random))
      }
    }
  } else {
    const from = a.x + a.w / 2 + 0.008
    const to = b.x - b.w / 2 - 0.008
    for (const fraction of [0.2, 0.5, 0.8]) {
      const startZ = a.z + a.d * (operation.kind === 'flatten' ? fraction - 0.2 : 0.4)
      const start: V3 = [from, a.h * fraction, startZ]
      const end: V3 = [to, b.h * fraction, b.z + b.d * 0.4]
      positions.push(...sketchLine(start, end, random))
      if (operation.kind === 'linear' && !dense) detail.push(...sketchLine(start, [to, b.h * (1 - fraction), end[2]], random))
    }
  }

  const material = new THREE.LineBasicMaterial({ color, transparent: true, depthWrite: false })
  const strokes = new THREE.LineSegments(lineGeometry(positions), material)
  const extra = new THREE.LineSegments(lineGeometry(detail), material)
  const focused = new THREE.LineSegments(lineGeometry(focus), material)
  group.add(...fills, strokes, extra, focused)
  const highlight = (active: boolean) => {
    material.opacity = active ? 1 : dense ? 0.42 : 0.78
    extra.visible = active || (!dense && operation.kind === 'window')
    focused.visible = active
    for (const surface of fills) surface.material.opacity = active ? 0.42 : dense ? 0.09 : 0.22
  }
  highlight(false)
  return highlight
}
