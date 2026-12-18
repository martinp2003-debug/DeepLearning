import type { V3, StageItem } from './scene'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'

export const cornersOf = (min: V3, max: V3): THREE.Vector3[] =>
  [0, 1, 2, 3, 4, 5, 6, 7].map((i) => new THREE.Vector3(i & 1 ? max[0] : min[0], i & 2 ? max[1] : min[1], i & 4 ? max[2] : min[2]))

export function fitScene(camera: THREE.PerspectiveCamera, controls: OrbitControls, box: THREE.Box3, viewDir: V3, width: number, height: number, diagram?: { items: StageItem[]; framePoints: V3[] }): void {
  const center = box.getCenter(new THREE.Vector3())
  const dir = new THREE.Vector3(...viewDir).normalize()
  if (diagram) return fitDiagram(camera, controls, box, center, dir, width, height, diagram.items, diagram.framePoints)
  const corners: THREE.Vector3[] = []
  for (const x of [box.min.x, box.max.x])
    for (const y of [box.min.y, box.max.y])
      for (const z of [box.min.z, box.max.z]) corners.push(new THREE.Vector3(x, y, z))
  camera.aspect = width / height
  camera.updateProjectionMatrix()
  let dist = 1
  const tmp = new THREE.Vector3()
  for (let i = 0; i < 400; i++, dist *= 1.03) {
    camera.position.copy(center).addScaledVector(dir, dist)
    camera.lookAt(center)
    camera.updateMatrixWorld()
    const ok = corners.every((c) => {
      tmp.copy(c).project(camera)
      return Math.abs(tmp.x) <= 0.9 && Math.abs(tmp.y) <= 0.85 && tmp.z < 1
    })
    if (ok) break
  }
  controls.target.copy(center)
  camera.near = Math.max(0.05, dist / 100)
  camera.far = dist * 20
  camera.updateProjectionMatrix()
  controls.update()
}

/** Largest view in which every block fits, with room around them for the labels. */
function fitDiagram(camera: THREE.PerspectiveCamera, controls: OrbitControls, bounds: THREE.Box3, center: THREE.Vector3, dir: THREE.Vector3, width: number, height: number, items: StageItem[], framePoints: V3[]): void {
  // Bottom: the label of the lowest block (name, shape, count, "open") hangs under it.
  const room = { l: 56, r: 56, t: 44, b: 88 }
  const w = Math.max(80, width - room.l - room.r)
  const h = Math.max(80, height - room.t - room.b)
  const pts = items.flatMap((it) => cornersOf(it.min, it.max)).concat(framePoints.map((q) => new THREE.Vector3(...q)))
  const target = center.clone()
  let dist = Math.max(1, bounds.getSize(new THREE.Vector3()).length() * 2)
  const p = new THREE.Vector3()
  const right = new THREE.Vector3()
  const up = new THREE.Vector3()
  camera.aspect = width / height
  camera.near = 0.01
  camera.far = dist * 50
  camera.updateProjectionMatrix()
  // Pixels per unit at the target, then centre and zoom until it settles (perspective is mild).
  for (let i = 0; i < 12; i++) {
    camera.position.copy(target).addScaledVector(dir, dist)
    camera.lookAt(target)
    camera.updateMatrixWorld()
    let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity
    for (const q of pts) {
      p.copy(q).project(camera)
      const x = (p.x * 0.5 + 0.5) * width
      const y = (-p.y * 0.5 + 0.5) * height
      l = Math.min(l, x); r = Math.max(r, x); t = Math.min(t, y); b = Math.max(b, y)
    }
    const px = height / (2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)))
    camera.matrixWorld.extractBasis(right, up, p)
    target.addScaledVector(right, ((l + r) / 2 - (room.l + w / 2)) / px).addScaledVector(up, -((t + b) / 2 - (room.t + h / 2)) / px)
    // Small diagrams are not blown up: 90 px per unit at most.
    dist = Math.max(dist * Math.max((r - l) / w, (b - t) / h), (dist * px) / 90)
  }
  camera.position.copy(target).addScaledVector(dir, dist)
  controls.target.copy(target)
  camera.near = Math.max(0.05, dist / 100)
  camera.far = dist * 20
  camera.updateProjectionMatrix()
  controls.update()
}
