import * as THREE from 'three'
import { sketchBoxEdges } from '../sketch'

export type ThemeName = 'light' | 'dark'

export const THEMES = {
  light: { bg: '#fdfcf8', stroke: '#1e1e1e', accent: '#1971c2' },
  dark: { bg: '#121212', stroke: '#e0e0e0', accent: '#74c0fc' },
}

/** Per-face brightness (BoxGeometry order: +x, -x, +y, -y, +z, -z): flat "toon" shading. */
const FACE_SHADE = [0.9, 0.82, 1.0, 0.72, 0.95, 0.85]

export type V3 = [number, number, number]

/** A pastel box with its sketchy outline. */
export interface Solid {
  mesh: THREE.Mesh
  mats: THREE.MeshBasicMaterial[]
  baseColors: THREE.Color[]
  strokeMat: THREE.LineBasicMaterial
  /** Wider-wobbling strokes, shown for hover / selection ("thicker" outline). */
  extra: THREE.LineSegments
}

export interface StageItem {
  /** What picking returns. Items sharing a key are hovered and selected together. */
  key: string
  solids: Solid[]
  label: HTMLElement | null
  /** Box the label hangs from. */
  min: V3
  max: V3
  /** Extra distance (px) between the box and its label. */
  labelOffset?: number
  /** The label sits over the box rather than under it, and is placed first. */
  labelAbove?: boolean
  /** Boilerplate label (activation, norm, dropout): hidden on dense networks unless hovered or selected. */
  quiet?: boolean
  /** Persistent accent outline and bold label (e.g. a block that changed between stacked layers). */
  accent?: boolean
}

export function lineGeometry(pos: number[]): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  return g
}

/** Add a box + outline to `group`. `opacity` < 1 draws a see-through container, `dash` a dashed outline. */
export function addSolid(group: THREE.Group, center: V3, size: V3, color: string, stroke: string, seed: string, opts: { opacity?: number; amp?: number; dash?: number } = {}): Solid {
  const { opacity = 1, amp = 0.03, dash } = opts
  const base = new THREE.Color(color)
  const baseColors = FACE_SHADE.map((s) => base.clone().multiplyScalar(s))
  const glass = opacity < 1 ? { transparent: true, opacity, depthWrite: false } : {}
  const mats = baseColors.map(
    (c) => new THREE.MeshBasicMaterial({ color: c, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, ...glass }),
  )
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), mats)
  mesh.position.set(...center)
  group.add(mesh)
  const strokeMat = dash ? new THREE.LineDashedMaterial({ color: stroke, dashSize: dash, gapSize: dash * 0.8 }) : new THREE.LineBasicMaterial({ color: stroke })
  // One pass when dashed: a second wobbly one would fill the gaps.
  const outline = new THREE.LineSegments(lineGeometry(sketchBoxEdges(center, size, seed, dash ? 1 : 2, amp)), strokeMat)
  if (dash) outline.computeLineDistances()
  group.add(outline)
  const extra = new THREE.LineSegments(lineGeometry(sketchBoxEdges(center, size, seed + '!', 2, amp * 1.85)), strokeMat)
  extra.visible = false
  group.add(extra)
  return { mesh, mats, baseColors, strokeMat, extra }
}

/** Free the GPU memory of an object tree (geometries, materials, textures). */
export function disposeTree(root: THREE.Object3D): void {
  root.traverse((o) => {
    const m = o as THREE.Mesh
    m.geometry?.dispose()
    for (const mat of m.material ? [m.material].flat() : []) {
      ;(mat as THREE.MeshBasicMaterial).map?.dispose()
      mat.dispose()
    }
  })
}

export function highlightItems(items: StageItem[], theme: ThemeName, selectedKey: string | null, hoverKey: string | null, stickyKey: string | null): void {
  const t = THEMES[theme]
  const white = new THREE.Color('#ffffff')
  const accent = new THREE.Color(t.accent)
  for (const it of items) {
    const selected = !!it.key && it.key === selectedKey
    const hovered = !!it.key && (it.key === hoverKey || it.key === stickyKey)
    const emphasized = selected || !!it.accent || (!!it.key && it.key === stickyKey)
    for (const s of it.solids) {
      s.mats.forEach((m, i) => {
        m.color.copy(s.baseColors[i])
        if (hovered) m.color.lerp(white, 0.35)
        if (selected) m.color.lerp(accent, 0.28)
      })
      s.extra.visible = emphasized || hovered
      s.strokeMat.color.set(emphasized ? t.accent : t.stroke)
    }
    if (it.label) {
      it.label.style.fontWeight = emphasized ? '700' : '400'
      it.label.style.color = emphasized ? t.accent : t.stroke
      it.label.dataset.priority = selected || it.labelAbove ? '1' : '0' // hover never reshuffles labels
      if (it.label.hasAttribute('aria-pressed')) it.label.setAttribute('aria-pressed', String(selected))
    }
  }
}
