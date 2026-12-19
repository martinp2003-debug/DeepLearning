import type { StageItem } from './scene'
import * as THREE from 'three'

export interface PointerPress {
  x: number
  y: number
  key: string | null
}

export function isClick(d: PointerPress, e: PointerEvent): boolean {
  return e.button === 0 && !(Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4)
}

export function pick(e: MouseEvent, labelItems: StageItem[], canvas: HTMLCanvasElement, camera: THREE.PerspectiveCamera, raycaster: THREE.Raycaster, meshes: THREE.Mesh[], keyOfMesh: Map<THREE.Object3D, string>, fallbackMeshes: THREE.Mesh[]): string | null {
  if (labelItems.length && e.target instanceof Node) {
    const onLabel = labelItems.find((it) => it.label?.contains(e.target as Node))
    if (onLabel) return onLabel.key || null
  }
  const r = canvas.getBoundingClientRect()
  const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1)
  raycaster.setFromCamera(ndc, camera)
  const hit = raycaster.intersectObjects(meshes, false)[0] ?? raycaster.intersectObjects(fallbackMeshes, false)[0]
  return (hit && keyOfMesh.get(hit.object)) || null
}
