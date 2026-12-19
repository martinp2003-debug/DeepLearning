/**
 * Shared Three.js stage of the 3D views (network and inside view): renderer, camera, orbit controls,
 * HTML label overlay, hover / selection highlights and picking. Renders on demand only: there is no
 * animation loop, a frame is drawn after a change (content, camera, size, highlight).
 */

import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { type StageItem, type V3, type ThemeName, THEMES, disposeTree } from './stage/scene'
import { highlightItems, pulseItems, type Pulse } from './stage/highlights'
import type { Rect } from './labels'
import { type PointerPress, pick, isClick } from './stage/picking'
import { createOverlay, updateLabels } from './stage/overlay'
import { fitScene } from './stage/camera'

export { type ThemeName, THEMES, type V3, type Solid, type StageItem, lineGeometry, addSolid, disposeTree } from './stage/scene'
export { HAND_FONT, MONO_FONT, labelStyle } from './stage/overlay'

const DEFAULT_VIEW_DIR: V3 = [0.35, 0.5, 1]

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
  private fallbackMeshes: THREE.Mesh[] = []
  private keyOfMesh = new Map<THREE.Object3D, string>()
  private readonly bounds = new THREE.Box3()
  /** Points fit() keeps in view besides the items (curves between the blocks). */
  private framePoints: V3[] = []
  private labelObstacles: [V3, V3][] = []
  private spreadLabels = false
  /** Screen rectangles (px, relative to the host) that labels must not cover: floating demo card, buttons. */
  screenObstacles: () => Rect[] = () => []
  compactLayerLabels = false
  private viewDir: V3 = DEFAULT_VIEW_DIR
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
  private pulses: ReadonlyMap<string, Pulse> = new Map()
  private readonly ro: ResizeObserver
  private readonly raycaster = new THREE.Raycaster()
  private readonly target: HTMLElement
  private down: PointerPress | null = null
  onSelect: (key: string) => void = () => {}
  onOpen: (key: string) => void = () => {}
  onHover: (key: string | null) => void = () => {}
  /** A genuine click (not a drag or orbit) on empty space. */
  onBackground: () => void = () => {}
  /** Called after the highlights changed, to restyle things that are not items (edges). */
  onHighlight: (selected: string | null, theme: ThemeName, hovered: string | null) => void = () => {}

  /** After fit() framed the scene, before the frame is drawn: the place to move the view away from an overlay. */
  onFit: () => void = () => {}
  /** After each frame, with the camera up to date: the place to move HTML that follows a block. */
  onFrame: () => void = () => {}

  constructor(private readonly host: HTMLDivElement, private readonly options: StageOptions = {}) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true })
    if (options.fov) this.camera.fov = options.fov
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    const canvas = this.renderer.domElement
    canvas.style.display = 'block'
    canvas.style.width = '100%'
    canvas.style.height = '100%'
    host.appendChild(canvas)

    const { overlay, leaderSvg, leaders } = createOverlay(host)
    this.overlay = overlay
    this.leaderSvg = leaderSvg
    this.leaders = leaders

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
  setContent(group: THREE.Group, items: StageItem[], bounds: { min: V3; max: V3; points?: V3[]; labelObstacles?: [V3, V3][]; spreadLabels?: boolean }, theme: ThemeName, fit: boolean, viewDir?: V3): void {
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
        const picks = it.fallbackPick ? this.fallbackMeshes : this.meshes
        picks.push(s.mesh)
        this.keyOfMesh.set(s.mesh, it.key)
      }
    }
    this.framePoints = bounds.points ?? []
    this.labelObstacles = bounds.labelObstacles ?? []
    this.spreadLabels = !!bounds.spreadLabels
    this.bounds.set(new THREE.Vector3(...bounds.min), new THREE.Vector3(...bounds.max))
    this.viewDir = viewDir ?? DEFAULT_VIEW_DIR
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
    this.fallbackMeshes = []
    this.keyOfMesh.clear()
    this.overlay.replaceChildren()
  }

  /* ---------- highlights ---------- */

  private applyHighlights(): void {
    highlightItems(this.items, this.theme, this.selectedKey, this.hoverKey, this.stickyKey)
    pulseItems(this.items, this.pulses)
    this.onHighlight(this.selectedKey, this.theme, this.hoverKey)
  }

  /** Keep a block highlighted like a hovered one after the pointer left it (the app remembers the last hovered block). */
  setSticky(key: string | null): void {
    if (key === this.stickyKey) return
    this.stickyKey = key
    this.applyHighlights()
    this.requestRender()
  }

  /** Swell and tint blocks, by key, until the next call. An empty map puts everything back to rest. */
  setPulses(pulses: ReadonlyMap<string, Pulse>): void {
    this.pulses = pulses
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
    this.camera.clearViewOffset()
    fitScene(this.camera, this.controls, this.bounds, this.viewDir, this.width, this.height, this.options.diagram ? {
      items: this.items,
      framePoints: this.framePoints,
    } : undefined)
    this.onFit()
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
    updateLabels({
      camera: this.camera, width: this.width, height: this.height, diagram: this.options.diagram, spread: this.spreadLabels, compact: this.compactLayerLabels,
      items: this.items, labelObstacles: this.labelObstacles, screenObstacles: () => this.screenObstacles(),
      hoverKey: this.hoverKey, selectedKey: this.selectedKey, leadersPath: this.leaders, theme: this.theme,
    })
    this.onFrame()
  }


  /* ---------- pointer interaction ---------- */

  private pick(e: MouseEvent): string | null {
    return pick(e, this.options.interactiveLabels ? this.items : [], this.renderer.domElement, this.camera, this.raycaster, this.meshes, this.keyOfMesh, this.fallbackMeshes)
  }

  private onGesture = (): void => {
    this.untouched = false
  }

  setHover(key: string | null): void {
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
    if (!d || !isClick(d, e)) return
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
