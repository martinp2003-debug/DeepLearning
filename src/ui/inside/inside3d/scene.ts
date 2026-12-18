import * as THREE from 'three'
import { type StageItem, type V3, type ThemeName, THEMES, addSolid, lineGeometry } from '../../viz3d/stage'
import type { Edge3D, Layout3D } from '../layout3d/types'
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js'
import { ROLES, roleOfKind } from '../../palette'
import { faceDecal, speckles } from './decals'
import { nodeLabel, textLabel } from './labels'
import { sketchBoxEdges, sketchCurve } from '../../viz3d/sketch'
import { LineSegmentsGeometry } from 'three/examples/jsm/lines/LineSegmentsGeometry.js'
import { LineSegments2 } from 'three/examples/jsm/lines/LineSegments2.js'

/** Opacity of the wires that go almost everywhere, until a block they touch is selected. */
export const QUIET = 0.16

export const EDGE = {
  light: { data: '#6b6a63', state: '#6b6a63', residual: '#e8590c', time: '#e8590c' },
  dark: { data: '#a3a3a8', state: '#a3a3a8', residual: '#ffa94d', time: '#ffa94d' },
}

interface Built {
  group: THREE.Group
  items: StageItem[]
  edges: { edge: Edge3D; mat: LineMaterial }[]
  labelObstacles: [V3, V3][]
}

export function build(layout: Layout3D, theme: ThemeName, unrolled: boolean, keepLabelsClear: boolean, accentId: string | undefined, act: { select: (key: string) => void; open: (key: string) => void; hover: (key: string) => void }): Built {
  const t = THEMES[theme]
  const group = new THREE.Group()
  const items: StageItem[] = []

  for (const n of layout.nodes) {
    const accent = !unrolled && !!accentId && n.id === accentId
    const solids = n.parts.map((p, i) => {
      const thin = Math.min(p.w, p.h, p.d)
      const solid = addSolid(group, [p.x, p.y, p.z], [p.w, p.h, p.d], p.color ?? ROLES[p.role ?? roleOfKind(p.kind)].color, t.stroke, `${n.id}:${i}`, {
        amp: Math.min(0.025, thin * 0.14),
        opacity: p.glass ? 0.16 : 1,
      })
      const decal = faceDecal(p)
      if (decal) group.add(decal)
      if (p.speckle) group.add(...speckles(p, `${n.id}:${i}`))
      return solid
    })
    const testid = unrolled ? `unrolled-${n.key ? 'cell-' : ''}${n.id}` : `inside-node-${n.id}`
    const label = n.label === null ? null : nodeLabel(n, theme, testid, n.key ? { select: () => act.select(n.key), open: () => act.open(n.key), hover: () => act.hover(n.key) } : null, accent)
    items.push({
      key: n.key, solids, label, accent,
      min: [n.x - n.w / 2, n.y - n.h / 2, n.z - n.d / 2],
      max: [n.x + n.w / 2, n.y + n.h / 2, n.z + n.d / 2],
    })
  }

  // Copies with their own weights: outlines only, fading backwards.
  layout.ghosts.forEach((copy, k) => {
    const pos = copy.flatMap((b, i) => sketchBoxEdges([b.x, b.y, b.z], [b.w, b.h, b.d], `ghost${k}:${i}`, 1, 0.025))
    group.add(new THREE.LineSegments(lineGeometry(pos), new THREE.LineBasicMaterial({ color: t.stroke, transparent: true, opacity: 0.32 / (k + 1) })))
  })

  const labelObstacles: [V3, V3][] = []
  const edges = layout.edges.map((edge, i) => {
    const dashed = edge.kind === 'state' || edge.kind === 'time'
    const geo = new LineSegmentsGeometry()
    const segments = sketchCurve(edge.points, edge.axis, `${edge.from}>${edge.to}:${i}`, 0.025, dashed)
    geo.setPositions(segments)
    if (keepLabelsClear && !edge.quiet) {
      for (let j = 0; j < segments.length; j += 6) {
        const [x, y, z, endX, endY, endZ] = segments.slice(j, j + 6)
        labelObstacles.push([[x, y, z], [endX, endY, endZ]])
      }
    }
    const mat = new LineMaterial({ color: EDGE[theme][edge.kind], linewidth: 1.6, transparent: !!edge.quiet, opacity: edge.quiet ? QUIET : 1 })
    group.add(new LineSegments2(geo, mat))
    return { edge, mat }
  })

  for (const x of layout.texts) items.push({ key: '', solids: [], label: textLabel(x.text, theme), min: x.at, max: x.at })
  return { group, items, edges, labelObstacles }
}
