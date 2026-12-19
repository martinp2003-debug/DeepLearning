import * as THREE from 'three'
import type { InternalGraph, InternalNode, Internals } from '@/engine'
import { ROLES, roleOfNode } from '../../palette'
import { layoutGraph, type Pt } from '../../inside/layout'
import { lineGeometry, type Solid, type StageItem, type V3 } from '../stage/scene'
import { scaleDim } from '../layout'

function previewMeasure(node: InternalNode): { w: number; h: number } {
  const shape = node.shapes[0]
  const features = shape?.at(-1) ?? 1
  const lanes = shape?.at(-2) ?? 1
  return { w: 42 + 8 * scaleDim(features), h: 26 + 6 * scaleDim(lanes) }
}

function makePreview(graph: InternalGraph, center: V3, size: V3): THREE.Group {
  const preview = new THREE.Group()
  const plan = layoutGraph(graph, 'LR', 1, previewMeasure)
  // Use two readable axes so a thin shell never collapses the internal graph into one slab.
  const longest = Math.max(...size)
  const horizontal = size[0] >= longest * 0.6 ? 0 : size[2] >= size[1] * 0.6 ? 2 : 1
  const vertical = horizontal !== 1 && size[1] >= longest * 0.3 ? 1 : horizontal === 2 ? 0 : 2
  const normal = 3 - horizontal - vertical
  const sx = size[horizontal] * 0.92 / plan.width
  const sy = size[vertical] * 0.86 / plan.height
  const project = ({ x, y }: Pt): V3 => {
    const position: V3 = [...center]
    position[horizontal] += (x - plan.width / 2) * sx * (horizontal === 2 ? -1 : 1)
    position[vertical] -= (y - plan.height / 2) * sy
    return position
  }
  const nodes = new Map(graph.nodes.map((node) => [node.id, node]))
  for (const box of plan.nodes) {
    const node = nodes.get(box.id)!
    const dims: V3 = [...size]
    dims[horizontal] = box.w * sx
    dims[vertical] = box.h * sy
    dims[normal] *= 0.25
    const mesh = new THREE.Mesh(
      new THREE.BoxGeometry(...dims),
      new THREE.MeshBasicMaterial({ color: ROLES[roleOfNode(node)].color }),
    )
    mesh.position.set(...project({ x: box.x + box.w / 2, y: box.y + box.h / 2 }))
    preview.add(mesh)
  }

  for (const kind of ['data', 'residual', 'state'] as const) {
    const positions: number[] = []
    for (const edge of plan.edges) {
      if (edge.kind !== kind) continue
      for (let i = 1; i < edge.points.length; i++) positions.push(...project(edge.points[i - 1]), ...project(edge.points[i]))
    }
    if (!positions.length) continue
    const material = new THREE.LineBasicMaterial({ color: ROLES[kind === 'data' ? 'fixed' : kind === 'state' ? 'state' : 'key'].color })
    preview.add(new THREE.LineSegments(lineGeometry(positions), material))
  }
  return preview
}

/** Reveal the first actual Inside graph on demand, leaving all preview objects out of picking. */
export function addInsidePreview(group: THREE.Group, solid: Solid, center: V3, size: V3, internals: Internals): Pick<StageItem, 'onHighlight' | 'onPulseScale'> | undefined {
  const graph = internals.graphs.find((candidate) => candidate.nodes.length)
  if (!graph) return
  const original = solid.mats.map(({ transparent, opacity, depthWrite }) => ({ transparent, opacity, depthWrite }))
  let preview: THREE.Group | undefined
  let visible = false
  const onHighlight = (active: boolean) => {
    if (active === visible) return
    visible = active
    if (!preview) {
      preview = makePreview(graph, center, size)
      group.add(preview)
    }
    preview.visible = visible
    for (const [i, mat] of solid.mats.entries()) {
      if (visible) Object.assign(mat, { transparent: true, opacity: Math.min(0.59, original[i].opacity), depthWrite: false })
      else Object.assign(mat, original[i])
      mat.needsUpdate = true
    }
  }
  return {
    onHighlight,
    onPulseScale: (scale) => {
      if (!preview) return
      preview.scale.setScalar(scale)
      preview.position.copy(solid.mesh.position).multiplyScalar(1 - scale)
    },
  }
}
