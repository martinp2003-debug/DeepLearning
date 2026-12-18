/**
 * Shared Three.js stage of the 3D views (network and inside view): renderer, camera, orbit controls,
 * HTML label overlay, hover / selection highlights and picking. Renders on demand only: there is no
 * animation loop, a frame is drawn after a change (content, camera, size, highlight).
 */
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { placeLabels, type Rect } from './labels'
import { sketchBoxEdges } from './sketch'

export type ThemeName = 'light' | 'dark'

export const THEMES = {
  light: { bg: '#fdfcf8', stroke: '#1e1e1e', accent: '#1971c2' },
  dark: { bg: '#121212', stroke: '#e0e0e0', accent: '#74c0fc' },
}
export const HAND_FONT = '"Excalifont", "Virgil", "Comic Shanns", cursive'
export const MONO_FONT = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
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
  /** Boilerplate label (activation, norm, dropout): hidden on dense networks unless hovered or selected. */
  quiet?: boolean
  /** Persistent accent outline and bold label (e.g. a block that changed between stacked layers). */
  accent?: boolean
}

export interface StageOptions {
  /** Labels take pointer events (click = click on the block). */
  interactiveLabels?: boolean
  /**
   * Blocks sit on several levels, not in one row: labels avoid covering them, and fit() frames the
   * projected blocks plus a margin for the labels instead of the bounding box of the scene.
   */
  diagram?: boolean
  /** Vertical field of view in degrees. Small = almost no perspective. */
  fov?: number
}

/** Base style of an overlay label: paper-coloured backing, readable over a block or an arrow. */
export const labelStyle = (theme: ThemeName): Partial<CSSStyleDeclaration> => ({
  position: 'absolute',
  left: '0',
  top: '0',
  whiteSpace: 'nowrap',
  textAlign: 'center',
  lineHeight: '1.15',
  color: THEMES[theme].stroke,
  willChange: 'transform',
  visibility: 'hidden',
  background: `color-mix(in srgb, ${THEMES[theme].bg} 82%, transparent)`,
  padding: '1px 4px',
  borderRadius: '4px',
})

export function lineGeometry(pos: number[]): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  return g
}

/** Add a box + outline to `group`. `opacity` < 1 draws a see-through container. */
export function addSolid(group: THREE.Group, center: V3, size: V3, color: string, stroke: string, seed: string, opts: { opacity?: number; amp?: number } = {}): Solid {
  const { opacity = 1, amp = 0.03 } = opts
  const base = new THREE.Color(color)
  const baseColors = FACE_SHADE.map((s) => base.clone().multiplyScalar(s))
  const glass = opacity < 1 ? { transparent: true, opacity, depthWrite: false } : {}
  const mats = baseColors.map(
    (c) => new THREE.MeshBasicMaterial({ color: c, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, ...glass }),
  )
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), mats)
  mesh.position.set(...center)
  group.add(mesh)
  const strokeMat = new THREE.LineBasicMaterial({ color: stroke })
  group.add(new THREE.LineSegments(lineGeometry(sketchBoxEdges(center, size, seed, 2, amp)), strokeMat))
  const extra = new THREE.LineSegments(lineGeometry(sketchBoxEdges(center, size, seed + '!', 2, amp * 1.85)), strokeMat)
  extra.visible = false
  group.add(extra)
  return { mesh, mats, baseColors, strokeMat, extra }
}

const cornersOf = (min: V3, max: V3): THREE.Vector3[] =>
  [0, 1, 2, 3, 4, 5, 6, 7].map((i) => new THREE.Vector3(i & 1 ? max[0] : min[0], i & 2 ? max[1] : min[1], i & 4 ? max[2] : min[2]))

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

/** Imperative Three.js scene; React only owns its lifecycle. */
export class Stage {
  readonly renderer: THREE.WebGLRenderer
  readonly scene = new THREE.Scene()
  readonly camera = new THREE.PerspectiveCamera(38, 1, 0.1, 500)
  readonly controls: OrbitControls
  readonly overlay: HTMLDivElement
  private readonly leaderSvg: SVGSVGElement
  private readonly leaders: SVGPathElement
  private content: THREE.Group | null = null
  private items: StageItem[] = []
  private meshes: THREE.Mesh[] = []
  private keyOfMesh = new Map<THREE.Object3D, string>()
  private readonly bounds = new THREE.Box3()
  /** Points fit() keeps in view besides the items (curves between the blocks). */
  private framePoints: V3[] = []
  private labelObstacles: [V3, V3][] = []
  /** Screen rectangles (px, relative to the host) that labels must not cover: floating demo card, buttons. */
  screenObstacles: () => Rect[] = () => []
  private viewDir: V3 = [0.35, 0.5, 1]
  private raf = 0
  private fitPending = false
  /** The user has not moved the camera since the last fit: a new size re-fits the diagram. */
  private untouched = true
  private disposed = false
  private width = 0
  private height = 0
  private hoverKey: string | null = null
  private stickyKey: string | null = null
  private selectedKey: string | null = null
  private theme: ThemeName = 'light'
  private readonly ro: ResizeObserver
  private readonly raycaster = new THREE.Raycaster()
  private readonly target: HTMLElement
  private down: { x: number; y: number; key: string | null } | null = null
  onSelect: (key: string) => void = () => {}
  onOpen: (key: string) => void = () => {}
  onHover: (key: string | null) => void = () => {}
  /** A genuine click (not a drag or orbit) on empty space. */
  onBackground: () => void = () => {}
  /** Called after the highlights changed, to restyle things that are not items (edges). */
  onHighlight: (selected: string | null, theme: ThemeName) => void = () => {}

  constructor(private readonly host: HTMLDivElement, private readonly options: StageOptions = {}) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true })
    if (options.fov) this.camera.fov = options.fov
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    const canvas = this.renderer.domElement
    canvas.style.display = 'block'
    canvas.style.width = '100%'
    canvas.style.height = '100%'
    host.appendChild(canvas)

    this.overlay = document.createElement('div')
    Object.assign(this.overlay.style, { position: 'absolute', inset: '0', overflow: 'hidden', pointerEvents: 'none' })
    host.appendChild(this.overlay)
    // Leader lines for labels moved away from their block (outside `overlay`, which is cleared on rebuild).
    this.leaderSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
    Object.assign(this.leaderSvg.style, { position: 'absolute', inset: '0', width: '100%', height: '100%', pointerEvents: 'none', overflow: 'visible' })
    this.leaders = document.createElementNS('http://www.w3.org/2000/svg', 'path')
    this.leaders.setAttribute('fill', 'none')
    this.leaders.setAttribute('stroke-width', '1')
    this.leaders.setAttribute('stroke-dasharray', '3 3')
    this.leaders.setAttribute('opacity', '0.55')
    this.leaderSvg.appendChild(this.leaders)
    host.insertBefore(this.leaderSvg, this.overlay)

    // With interactive labels, listen on the host: dragging or zooming over a label still moves the camera.
    this.target = options.interactiveLabels ? host : canvas
    this.controls = new OrbitControls(this.camera, this.target)
    this.controls.enableDamping = false // damping needs a continuous loop
    this.controls.addEventListener('change', this.requestRender)
    this.controls.addEventListener('start', this.onGesture)

    this.target.addEventListener('pointermove', this.onMove)
    this.target.addEventListener('pointerleave', this.onLeave)
    this.target.addEventListener('pointerdown', this.onDown)
    this.target.addEventListener('pointerup', this.onUp)
    this.target.addEventListener('dblclick', this.onDbl)

    this.ro = new ResizeObserver(() => this.resize())
    this.ro.observe(host)
    void document.fonts?.ready.then(this.requestRender)
    this.resize()
  }

  /* ---------- scene content ---------- */

  /** Replace the content. `bounds` is what fit() frames, seen from `viewDir`. The stage owns and disposes `group`. */
  setContent(group: THREE.Group, items: StageItem[], bounds: { min: V3; max: V3; points?: V3[]; labelObstacles?: [V3, V3][] }, theme: ThemeName, fit: boolean, viewDir?: V3): void {
    this.clearContent()
    this.theme = theme
    this.scene.background = new THREE.Color(THEMES[theme].bg)
    this.scene.add(group)
    this.content = group
    this.items = items
    // A hovered block that no longer exists (the pointer is over a button now) is not hovered.
    if (this.hoverKey && !items.some((it) => it.key === this.hoverKey)) this.hoverKey = null
    for (const it of items) {
      if (it.label) this.overlay.appendChild(it.label)
      for (const s of it.solids) {
        this.meshes.push(s.mesh)
        this.keyOfMesh.set(s.mesh, it.key)
      }
    }
    this.framePoints = bounds.points ?? []
    this.labelObstacles = bounds.labelObstacles ?? []
    this.bounds.set(new THREE.Vector3(...bounds.min), new THREE.Vector3(...bounds.max))
    if (viewDir) this.viewDir = viewDir
    if (fit) this.fitPending = true
    this.applyHighlights()
    this.requestRender()
  }

  private clearContent(): void {
    if (this.content) {
      this.scene.remove(this.content)
      disposeTree(this.content)
      this.content = null
    }
    this.items = []
    this.meshes = []
    this.keyOfMesh.clear()
    this.overlay.replaceChildren()
  }

  /* ---------- highlights ---------- */

  private applyHighlights(): void {
    const t = THEMES[this.theme]
    const white = new THREE.Color('#ffffff')
    const accent = new THREE.Color(t.accent)
    for (const it of this.items) {
      const selected = !!it.key && it.key === this.selectedKey
      const hovered = !!it.key && (it.key === this.hoverKey || it.key === this.stickyKey)
      const emphasized = selected || !!it.accent || (!!it.key && it.key === this.stickyKey)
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
        it.label.dataset.priority = selected ? '1' : '0' // hover never reshuffles labels
        if (it.label.hasAttribute('aria-pressed')) it.label.setAttribute('aria-pressed', String(selected))
      }
    }
    this.onHighlight(this.selectedKey, this.theme)
  }

  /** Keep a block highlighted like a hovered one after the pointer left it (the app remembers the last hovered block). */
  setSticky(key: string | null): void {
    if (key === this.stickyKey) return
    this.stickyKey = key
    this.applyHighlights()
    this.requestRender()
  }

  setSelected(key: string | null): void {
    this.selectedKey = key
    this.applyHighlights()
    this.requestRender()
  }

  /* ---------- camera ---------- */

  /** Frame the whole content: grow the distance until every bbox corner is on screen. */
  fit(): void {
    if (this.width === 0 || this.height === 0 || this.items.length === 0) return
    this.untouched = true
    const box = this.bounds
    const center = box.getCenter(new THREE.Vector3())
    const dir = new THREE.Vector3(...this.viewDir).normalize()
    if (this.options.diagram) return this.fitDiagram(center, dir)
    const corners: THREE.Vector3[] = []
    for (const x of [box.min.x, box.max.x])
      for (const y of [box.min.y, box.max.y])
        for (const z of [box.min.z, box.max.z]) corners.push(new THREE.Vector3(x, y, z))
    this.camera.aspect = this.width / this.height
    this.camera.updateProjectionMatrix()
    let dist = 1
    const tmp = new THREE.Vector3()
    for (let i = 0; i < 400; i++, dist *= 1.03) {
      this.camera.position.copy(center).addScaledVector(dir, dist)
      this.camera.lookAt(center)
      this.camera.updateMatrixWorld()
      const ok = corners.every((c) => {
        tmp.copy(c).project(this.camera)
        return Math.abs(tmp.x) <= 0.9 && Math.abs(tmp.y) <= 0.85 && tmp.z < 1
      })
      if (ok) break
    }
    this.controls.target.copy(center)
    this.camera.near = Math.max(0.05, dist / 100)
    this.camera.far = dist * 20
    this.camera.updateProjectionMatrix()
    this.controls.update()
    this.requestRender()
  }

  /** Largest view in which every block fits, with room around them for the labels. */
  private fitDiagram(center: THREE.Vector3, dir: THREE.Vector3): void {
    // Bottom: the label of the lowest block (name, shape, count, "open") hangs under it.
    const room = { l: 56, r: 56, t: 44, b: 88 }
    const w = Math.max(80, this.width - room.l - room.r)
    const h = Math.max(80, this.height - room.t - room.b)
    const pts = this.items.flatMap((it) => cornersOf(it.min, it.max)).concat(this.framePoints.map((q) => new THREE.Vector3(...q)))
    const target = center.clone()
    let dist = Math.max(1, this.bounds.getSize(new THREE.Vector3()).length() * 2)
    const p = new THREE.Vector3()
    const right = new THREE.Vector3()
    const up = new THREE.Vector3()
    this.camera.aspect = this.width / this.height
    this.camera.near = 0.01
    this.camera.far = dist * 50
    this.camera.updateProjectionMatrix()
    // Pixels per unit at the target, then centre and zoom until it settles (perspective is mild).
    for (let i = 0; i < 12; i++) {
      this.camera.position.copy(target).addScaledVector(dir, dist)
      this.camera.lookAt(target)
      this.camera.updateMatrixWorld()
      let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity
      for (const q of pts) {
        p.copy(q).project(this.camera)
        const x = (p.x * 0.5 + 0.5) * this.width
        const y = (-p.y * 0.5 + 0.5) * this.height
        l = Math.min(l, x); r = Math.max(r, x); t = Math.min(t, y); b = Math.max(b, y)
      }
      const px = this.height / (2 * dist * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)))
      this.camera.matrixWorld.extractBasis(right, up, p)
      target.addScaledVector(right, ((l + r) / 2 - (room.l + w / 2)) / px).addScaledVector(up, -((t + b) / 2 - (room.t + h / 2)) / px)
      // Small diagrams are not blown up: 90 px per unit at most.
      dist = Math.max(dist * Math.max((r - l) / w, (b - t) / h), (dist * px) / 90)
    }
    this.camera.position.copy(target).addScaledVector(dir, dist)
    this.controls.target.copy(target)
    this.camera.near = Math.max(0.05, dist / 100)
    this.camera.far = dist * 20
    this.camera.updateProjectionMatrix()
    this.controls.update()
    this.requestRender()
  }

  private resize(): void {
    const w = this.host.clientWidth
    const h = this.host.clientHeight
    if (w === this.width && h === this.height) return
    this.width = w
    this.height = h
    if (w > 0 && h > 0) {
      this.renderer.setSize(w, h, false)
      this.camera.aspect = w / h
      this.camera.updateProjectionMatrix()
      if (this.untouched) this.fitPending = true
    }
    // Resizing clears the canvas. Draw now, before the browser paints, so no blank frame shows.
    this.render()
  }

  /* ---------- render on demand ---------- */

  readonly requestRender = (): void => {
    if (this.raf || this.disposed) return
    this.raf = requestAnimationFrame(() => {
      this.raf = 0
      this.render()
    })
  }

  private render(): void {
    if (this.disposed || this.width === 0 || this.height === 0) return
    if (this.fitPending) {
      this.fitPending = false
      this.fit()
    }
    this.renderer.render(this.scene, this.camera)
    this.updateLabels()
  }

  /** Project labels to screen and place them without overlap; none is ever hidden (the selected one wins the best slot). */
  private updateLabels(): void {
    const p = new THREE.Vector3()
    const project = (x: number, y: number, z: number) => {
      p.set(x, y, z).project(this.camera)
      return { x: (p.x * 0.5 + 0.5) * this.width, y: (-p.y * 0.5 + 0.5) * this.height, inFront: p.z < 1 && p.z > -1 }
    }
    const screenBox = ({ min, max }: StageItem): Rect => {
      const pts = cornersOf(min, max).map((c) => project(c.x, c.y, c.z))
      const xs = pts.map((q) => q.x)
      const ys = pts.map((q) => q.y)
      return { l: Math.min(...xs), r: Math.max(...xs), t: Math.min(...ys), b: Math.max(...ys) }
    }
    const { diagram } = this.options
    const labelled = this.items.filter((it): it is StageItem & { label: HTMLElement } => !!it.label)
    const placedItems = labelled.map((it) => {
      const { min, max, label, labelOffset = 0 } = it
      const cx = (min[0] + max[0]) / 2
      const below = project(cx, min[1], max[2])
      // Topmost on-screen point of the box (its back top edge, seen from above).
      const top = Math.min(project(cx, max[1], max[2]).y, project(cx, max[1], min[2]).y)
      const size = { w: label.offsetWidth, h: label.offsetHeight, prio: Number(label.dataset.priority ?? 0) }
      // Quiet labels show only for the hovered or selected block.
      const hidden = !label.textContent || (!!it.quiet && it.key !== this.hoverKey && it.key !== this.selectedKey)
      if (diagram) {
        // Hang from the outline on screen, so that a label never counts as covering its own block.
        const r = screenBox(it)
        const x = (r.l + r.r) / 2
        // Free-standing texts (no block) are centred on their point.
        const y = it.solids.length ? 0 : size.h / 2 + 6
        return { visible: below.inFront && !hidden, below: { x, y: r.b - y }, above: { x, y: r.t + y }, ...size }
      }
      return { visible: below.inFront && !hidden, below: { x: below.x, y: below.y + labelOffset }, above: { x: below.x, y: top }, ...size }
    })
    const room = diagram && {
      avoid: [
        ...this.items.filter((it) => it.solids.length).map(screenBox),
        ...this.labelObstacles.map(([start, end]) => {
          const a = project(...start)
          const b = project(...end)
          return { l: Math.min(a.x, b.x) - 2, t: Math.min(a.y, b.y) - 2, r: Math.max(a.x, b.x) + 2, b: Math.max(a.y, b.y) + 2 }
        }),
      ],
      area: { l: 0, t: 0, r: this.width, b: this.height },
    }
    const limits = { area: { l: 0, t: 0, r: this.width, b: this.height }, obstacles: this.screenObstacles() }
    const placements = placeLabels(placedItems.filter((it) => it.visible), room || undefined, limits)
    const leaders: string[] = []
    let k = 0
    placedItems.forEach((it, i) => {
      const label = labelled[i].label
      if (!it.visible) {
        label.style.visibility = 'hidden'
        return
      }
      const pl = placements[k++]
      label.style.visibility = 'visible'
      label.style.transform = `translate(${Math.round(pl.x)}px, ${Math.round(pl.y)}px)`
      if (pl.leader) leaders.push(`M${pl.leader.from.x.toFixed(1)} ${pl.leader.from.y.toFixed(1)}L${pl.leader.to.x.toFixed(1)} ${pl.leader.to.y.toFixed(1)}`)
    })
    this.leaders.setAttribute('d', leaders.join(''))
    this.leaders.setAttribute('stroke', THEMES[this.theme].stroke)
  }

  /* ---------- pointer interaction ---------- */

  private pick(e: MouseEvent): string | null {
    if (this.options.interactiveLabels && e.target instanceof Node) {
      const onLabel = this.items.find((it) => it.label?.contains(e.target as Node))
      if (onLabel) return onLabel.key || null
    }
    const r = this.renderer.domElement.getBoundingClientRect()
    const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1)
    this.raycaster.setFromCamera(ndc, this.camera)
    const hit = this.raycaster.intersectObjects(this.meshes, false)[0]
    return (hit && this.keyOfMesh.get(hit.object)) || null
  }

  private onGesture = (): void => {
    this.untouched = false
  }

  private setHover(key: string | null): void {
    if (key === this.hoverKey) return
    this.hoverKey = key
    this.target.style.cursor = key ? 'pointer' : 'grab'
    this.applyHighlights()
    this.onHover(key)
    this.requestRender()
  }

  private onMove = (e: PointerEvent): void => {
    if (e.buttons === 0) this.setHover(this.pick(e))
  }
  private onLeave = (): void => this.setHover(null)
  private onDown = (e: PointerEvent): void => {
    // Resolved now: once the controls capture the pointer, later events no longer target the label.
    this.down = { x: e.clientX, y: e.clientY, key: this.pick(e) }
  }
  private onUp = (e: PointerEvent): void => {
    const d = this.down
    this.down = null
    if (!d || e.button !== 0 || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) return
    if (d.key) this.onSelect(d.key)
    else this.onBackground()
  }

  private onDbl = (e: MouseEvent): void => {
    const key = this.pick(e) ?? this.hoverKey
    if (key) this.onOpen(key)
  }

  /* ---------- teardown ---------- */

  dispose(): void {
    this.disposed = true
    cancelAnimationFrame(this.raf)
    this.ro.disconnect()
    this.target.removeEventListener('pointermove', this.onMove)
    this.target.removeEventListener('pointerleave', this.onLeave)
    this.target.removeEventListener('pointerdown', this.onDown)
    this.target.removeEventListener('pointerup', this.onUp)
    this.target.removeEventListener('dblclick', this.onDbl)
    this.controls.removeEventListener('change', this.requestRender)
    this.controls.removeEventListener('start', this.onGesture)
    this.controls.dispose()
    this.clearContent()
    this.renderer.dispose()
    this.renderer.forceContextLoss()
    this.renderer.domElement.remove()
    this.overlay.remove()
    this.leaderSvg.remove()
  }
}
