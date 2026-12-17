import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { fmt, type RunResult } from '@/engine'
import { computeLayout, shapeLabel, type Block, type BlockKind, type Layout } from './layout'
import { placeLabels } from './labels'
import { sketchArrow, sketchBoxEdges } from './sketch'

export interface Network3DProps {
  result: RunResult
  theme: 'light' | 'dark'
  selectedId: string | null
  onSelect: (layerId: string) => void
  /** Double-click on a block, or the "Open inside view" button, for layers with internals. */
  onOpenInside?: (layerId: string) => void
}

const FILL: Record<BlockKind, string> = {
  conv: '#a5d8ff',
  pool: '#b2f2bb',
  classic: '#ffec99',
  recurrent: '#ffc9c9',
  transformer: '#d0bfff',
  input: '#e9ecef',
}
const THEMES = {
  light: { bg: '#fdfcf8', stroke: '#1e1e1e', accent: '#1971c2' },
  dark: { bg: '#121212', stroke: '#e0e0e0', accent: '#74c0fc' },
}
const HAND_FONT = '"Excalifont", "Virgil", "Comic Shanns", cursive'
const MONO_FONT = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
/** Per-face brightness (BoxGeometry order: +x, -x, +y, -y, +z, -z): flat "toon" shading. */
const FACE_SHADE = [0.9, 0.82, 1.0, 0.72, 0.95, 0.85]

interface BlockView {
  block: Block
  mesh: THREE.Mesh
  mats: THREE.MeshBasicMaterial[]
  baseColors: THREE.Color[]
  strokeMat: THREE.LineBasicMaterial
  extra: THREE.LineSegments
  label: HTMLDivElement
}

/** Imperative Three.js scene; React only owns its lifecycle. */
class Scene3D {
  readonly renderer: THREE.WebGLRenderer
  readonly scene = new THREE.Scene()
  readonly camera = new THREE.PerspectiveCamera(38, 1, 0.1, 500)
  readonly controls: OrbitControls
  readonly overlay: HTMLDivElement
  private readonly leaderSvg: SVGSVGElement
  private readonly leaders: SVGPathElement
  private content: THREE.Group | null = null
  private views: BlockView[] = []
  private bounds = new THREE.Box3()
  private raf = 0
  private fitPending = false
  private disposed = false
  private width = 0
  private height = 0
  private hoverId: string | null = null
  selectedId: string | null = null
  theme: 'light' | 'dark' = 'light'
  onSelect: (id: string) => void = () => {}
  onOpen: (id: string) => void = () => {}
  private readonly ro: ResizeObserver
  private readonly raycaster = new THREE.Raycaster()
  private down: { x: number; y: number } | null = null

  constructor(private readonly host: HTMLDivElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true })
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

    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = false // damping needs a continuous loop
    this.controls.addEventListener('change', this.requestRender)

    canvas.addEventListener('pointermove', this.onMove)
    canvas.addEventListener('pointerleave', this.onLeave)
    canvas.addEventListener('pointerdown', this.onDown)
    canvas.addEventListener('pointerup', this.onUp)
    canvas.addEventListener('dblclick', this.onDbl)

    this.ro = new ResizeObserver(() => this.resize())
    this.ro.observe(host)
    void document.fonts?.ready.then(this.requestRender)
    this.resize()
  }

  /* ---------- scene content ---------- */

  setContent(layout: Layout, theme: 'light' | 'dark', fit: boolean): void {
    this.theme = theme
    this.clearContent()
    const t = THEMES[theme]
    this.scene.background = new THREE.Color(t.bg)
    const group = new THREE.Group()
    const lineMat = (color: string) => new THREE.LineBasicMaterial({ color })

    const lineGeo = (pos: number[]) => {
      const g = new THREE.BufferGeometry()
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
      return g
    }

    for (const block of layout.blocks) {
      const size: [number, number, number] = [block.w, block.h, block.d]
      const center: [number, number, number] = [block.x, block.y, block.z]
      const base = new THREE.Color(FILL[block.kind])
      const baseColors = FACE_SHADE.map((s) => base.clone().multiplyScalar(s))
      const mats = baseColors.map(
        (c) => new THREE.MeshBasicMaterial({ color: c, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }),
      )
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), mats)
      mesh.position.set(...center)
      mesh.userData.id = block.id
      group.add(mesh)

      const strokeMat = lineMat(t.stroke)
      const stroke = new THREE.LineSegments(lineGeo(sketchBoxEdges(center, size, block.id, 2, 0.03)), strokeMat)
      group.add(stroke)
      // Two extra, wider-wobbling strokes: shown for hover / selection ("thicker" outline).
      const extra = new THREE.LineSegments(lineGeo(sketchBoxEdges(center, size, block.id + '!', 2, 0.055)), strokeMat)
      extra.visible = false
      group.add(extra)

      const label = this.makeLabel(block, t.stroke)
      this.overlay.appendChild(label)
      this.views.push({ block, mesh, mats, baseColors, strokeMat, extra, label })
    }

    // Hand-drawn arrows between consecutive blocks, at ground level.
    const arrows: number[] = []
    for (let i = 1; i < layout.blocks.length; i++) {
      const a = layout.blocks[i - 1]
      const b = layout.blocks[i]
      arrows.push(...sketchArrow([a.x + a.w / 2 + 0.06, 0.06, a.z], [b.x - b.w / 2 - 0.06, 0.06, b.z], b.id + '>', 0.015))
    }
    if (arrows.length) group.add(new THREE.LineSegments(lineGeo(arrows), lineMat(t.stroke)))

    this.scene.add(group)
    this.content = group

    // Extend below the ground: room for the (possibly staggered) labels.
    this.bounds.set(
      new THREE.Vector3(layout.min[0], -2.2, layout.min[2]),
      new THREE.Vector3(layout.max[0], layout.max[1], layout.max[2]),
    )
    if (fit) this.fitPending = true
    this.applyHighlights()
    this.requestRender()
  }

  private makeLabel(block: Block, color: string): HTMLDivElement {
    const el = document.createElement('div')
    el.dataset.testid = `label3d-${block.id}`
    Object.assign(el.style, {
      position: 'absolute',
      left: '0',
      top: '0',
      whiteSpace: 'nowrap',
      textAlign: 'center',
      lineHeight: '1.15',
      color,
      willChange: 'transform',
      visibility: 'hidden',
      // Paper-coloured backing keeps the text readable when it lies over a block or an arrow.
      background: `color-mix(in srgb, ${THEMES[this.theme].bg} 82%, transparent)`,
      padding: '1px 4px',
      borderRadius: '4px',
    })
    const type = document.createElement('div')
    type.textContent = block.type
    Object.assign(type.style, { fontFamily: HAND_FONT, fontSize: block.marker ? '11px' : '14px' })
    el.appendChild(type)
    if (!block.marker) {
      const shape = document.createElement('div')
      shape.textContent = shapeLabel(block.shape)
      Object.assign(shape.style, { fontFamily: MONO_FONT, fontSize: '11px' })
      el.appendChild(shape)
      if (block.params > 0) {
        const params = document.createElement('div')
        params.textContent = `${fmt(block.params)} params`
        Object.assign(params.style, { fontFamily: MONO_FONT, fontSize: '10px', opacity: '0.7' })
        el.appendChild(params)
      }
    }
    return el
  }

  private clearContent(): void {
    if (this.content) {
      this.scene.remove(this.content)
      this.content.traverse((o) => {
        const m = o as THREE.Mesh
        m.geometry?.dispose()
        const mat = m.material
        if (Array.isArray(mat)) mat.forEach((x) => x.dispose())
        else mat?.dispose()
      })
      this.content = null
    }
    this.views = []
    this.overlay.replaceChildren()
  }

  /* ---------- highlights ---------- */

  private applyHighlights(): void {
    const t = THEMES[this.theme]
    const white = new THREE.Color('#ffffff')
    const accent = new THREE.Color(t.accent)
    for (const v of this.views) {
      const selected = v.block.id === this.selectedId
      const hovered = v.block.id === this.hoverId
      v.mats.forEach((m, i) => {
        m.color.copy(v.baseColors[i])
        if (hovered) m.color.lerp(white, 0.35)
        if (selected) m.color.lerp(accent, 0.28)
      })
      v.extra.visible = selected || hovered
      v.strokeMat.color.set(selected ? t.accent : t.stroke)
      v.label.style.fontWeight = selected ? '700' : '400'
      v.label.style.color = selected ? t.accent : t.stroke
      v.label.dataset.priority = selected ? '1' : '0' // hover never reshuffles labels
    }
  }

  setSelected(id: string | null): void {
    this.selectedId = id
    this.applyHighlights()
    this.requestRender()
  }

  /* ---------- camera ---------- */

  /** Frame the whole network: grow the distance until every bbox corner is on screen. */
  fit(): void {
    if (this.width === 0 || this.height === 0 || this.views.length === 0) return
    const box = this.bounds
    const center = box.getCenter(new THREE.Vector3())
    const dir = new THREE.Vector3(0.35, 0.5, 1).normalize()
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
    }
    this.requestRender()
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

  /** Project labels to screen and place them without overlap; none is ever hidden (selected/hovered win the best slot). */
  private updateLabels(): void {
    const p = new THREE.Vector3()
    const project = (x: number, y: number, z: number) => {
      p.set(x, y, z).project(this.camera)
      return { x: (p.x * 0.5 + 0.5) * this.width, y: (-p.y * 0.5 + 0.5) * this.height, inFront: p.z < 1 && p.z > -1 }
    }
    const items = this.views.map((v) => {
      const b = v.block
      const below = project(b.x, 0, b.z + b.d / 2)
      // Topmost on-screen point of the box (its back top edge, seen from above).
      const top = Math.min(project(b.x, b.y + b.h / 2, b.z + b.d / 2).y, project(b.x, b.y + b.h / 2, b.z - b.d / 2).y)
      const above = { x: below.x, y: top }
      return {
        visible: below.inFront,
        below: { x: below.x, y: below.y + (b.marker ? 24 : 0) },
        above: { x: above.x, y: above.y },
        w: v.label.offsetWidth,
        h: v.label.offsetHeight,
        prio: Number(v.label.dataset.priority ?? 0),
      }
    })
    const shown = items.filter((it) => it.visible)
    const placements = placeLabels(shown)
    const leaders: string[] = []
    let k = 0
    items.forEach((it, i) => {
      const label = this.views[i].label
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

  private pick(e: PointerEvent): string | null {
    const r = this.renderer.domElement.getBoundingClientRect()
    const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1)
    this.raycaster.setFromCamera(ndc, this.camera)
    const hit = this.raycaster.intersectObjects(this.views.map((v) => v.mesh), false)[0]
    return (hit?.object.userData.id as string | undefined) ?? null
  }

  private setHover(id: string | null): void {
    if (id === this.hoverId) return
    this.hoverId = id
    this.renderer.domElement.style.cursor = id ? 'pointer' : 'grab'
    this.applyHighlights()
    this.requestRender()
  }

  private onMove = (e: PointerEvent): void => {
    if (e.buttons === 0) this.setHover(this.pick(e))
  }
  private onLeave = (): void => this.setHover(null)
  private onDown = (e: PointerEvent): void => {
    this.down = { x: e.clientX, y: e.clientY }
  }
  private onUp = (e: PointerEvent): void => {
    const d = this.down
    this.down = null
    if (!d || e.button !== 0 || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4) return
    const id = this.pick(e)
    if (id && !id.startsWith('__')) this.onSelect(id)
  }

  private onDbl = (e: MouseEvent): void => {
    const id = this.pick(e as PointerEvent)
    if (id && !id.startsWith('__')) this.onOpen(id)
  }

  /* ---------- teardown ---------- */

  dispose(): void {
    this.disposed = true
    cancelAnimationFrame(this.raf)
    this.ro.disconnect()
    const canvas = this.renderer.domElement
    canvas.removeEventListener('pointermove', this.onMove)
    canvas.removeEventListener('pointerleave', this.onLeave)
    canvas.removeEventListener('pointerdown', this.onDown)
    canvas.removeEventListener('pointerup', this.onUp)
    canvas.removeEventListener('dblclick', this.onDbl)
    this.controls.removeEventListener('change', this.requestRender)
    this.controls.dispose()
    this.clearContent()
    this.renderer.dispose()
    this.renderer.forceContextLoss()
    canvas.remove()
    this.overlay.remove()
    this.leaderSvg.remove()
  }
}

export default function Network3D({ result, theme, selectedId, onSelect, onOpenInside }: Network3DProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const sceneRef = useRef<Scene3D | null>(null)
  const lastLayout = useRef<Layout | null>(null)
  const layout = useMemo(() => computeLayout(result), [result])

  // Mount: create the renderer once.
  useEffect(() => {
    const s = new Scene3D(hostRef.current!)
    sceneRef.current = s
    lastLayout.current = null
    return () => {
      s.dispose()
      sceneRef.current = null
    }
  }, [])

  useEffect(() => {
    if (sceneRef.current) sceneRef.current.onSelect = onSelect
  }, [onSelect])

  const hasInside = useMemo(() => new Set(result.layers.filter((l) => l.internals && !l.error).map((l) => l.id)), [result])
  useEffect(() => {
    if (sceneRef.current) sceneRef.current.onOpen = (id) => hasInside.has(id) && onOpenInside?.(id)
  }, [onOpenInside, hasInside])
  const insideTarget = selectedId && hasInside.has(selectedId) && onOpenInside ? result.layers.find((l) => l.id === selectedId) : undefined

  // Rebuild blocks when the result or theme changes; re-fit the camera only for a new result.
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    s.selectedId = selectedId
    s.setContent(layout, theme, lastLayout.current !== layout)
    lastLayout.current = layout
    // eslint-disable-next-line react-hooks/exhaustive-deps -- selectedId handled by the effect below
  }, [layout, theme])

  useEffect(() => {
    sceneRef.current?.setSelected(selectedId)
  }, [selectedId])

  const t = THEMES[theme]
  const failed = layout.truncated ? result.layers[layout.truncated.index] : null
  const note = layout.truncated
    ? `Layer ${layout.truncated.index + 1}${failed ? ` (${failed.type})` : ''} has an error: showing the network up to ${
        layout.truncated.index === 0 ? 'the input' : `layer ${layout.truncated.index}`
      }.`
    : null

  return (
    <div
      style={{ position: 'relative', width: '100%', height: '100%', minHeight: 240, background: t.bg, overflow: 'hidden' }}
      data-testid="network3d"
    >
      <div ref={hostRef} style={{ position: 'absolute', inset: 0 }} />
      <button
        type="button"
        onClick={() => sceneRef.current?.fit()}
        style={{
          position: 'absolute',
          top: 8,
          right: 8,
          font: `13px ${HAND_FONT}`,
          color: t.stroke,
          background: t.bg,
          border: `1.5px solid ${t.stroke}`,
          borderRadius: '6px 8px 7px 9px',
          boxShadow: '2px 2px 0 rgb(0 0 0 / .08)',
          padding: '2px 10px',
          cursor: 'pointer',
        }}
      >
        Reset view
      </button>
      {insideTarget && (
        <button
          type="button"
          data-testid="open-inside-3d"
          onClick={() => onOpenInside!(insideTarget.id)}
          title="Or double-click the block"
          style={{
            position: 'absolute',
            bottom: 10,
            left: 10,
            font: `14px ${HAND_FONT}`,
            color: t.accent,
            background: t.bg,
            border: `1.5px dashed ${t.accent}`,
            borderRadius: '6px 8px 7px 9px',
            boxShadow: '2px 2px 0 rgb(0 0 0 / .08)',
            padding: '3px 12px',
            cursor: 'pointer',
          }}
        >
          Open inside view: {insideTarget.type} ↗
        </button>
      )}
      {note && (
        <div
          role="status"
          style={{
            position: 'absolute',
            left: 8,
            top: 8,
            maxWidth: '70%',
            font: `12px ${HAND_FONT}`,
            color: '#c92a2a',
            background: t.bg,
            border: '1.5px solid #c92a2a',
            borderRadius: '6px 8px 7px 9px',
            padding: '2px 8px',
          }}
        >
          {note}
        </div>
      )}
    </div>
  )
}
