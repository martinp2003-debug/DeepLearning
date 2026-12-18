import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js'
import { LineSegments2 } from 'three/examples/jsm/lines/LineSegments2.js'
import { LineSegmentsGeometry } from 'three/examples/jsm/lines/LineSegmentsGeometry.js'
import type { InternalGraph, InternalNode, UnrolledRecurrent } from '@/engine'
import { hashSeed, rng, sketchBoxEdges, sketchCurve } from '../viz3d/sketch'
import { HAND_FONT, MONO_FONT, Stage, THEMES, addSolid, labelStyle, lineGeometry, type StageItem, type ThemeName, type V3 } from '../viz3d/stage'
import { KIND_STYLE } from './kinds'
import { layoutGraph3D, layoutUnrolled3D, type Edge3D, type Layout3D, type Node3D, type Part3D } from './layout3d'
import { subscriptRuns } from './text'

interface Props {
  graph: InternalGraph
  /** Set: draw the unrolled RNN instead of `graph`. */
  unrolled?: UnrolledRecurrent
  theme: ThemeName
  selectedId: string | null
  /** Last hovered block: highlighted like the selection, but not selected. */
  stickyId?: string | null
  accentId?: string
  selectedLayer: number | null
  onSelect: (id: string) => void
  onHover: (id: string | null) => void
  /** Click on empty canvas (not a drag). */
  onBackground: () => void
  onOpen: (node: InternalNode) => void
  onSelectLayer: (l: number) => void
  /** WebGL is not available: the caller falls back to the 2D diagram. */
  onUnsupported: () => void
}

const INK = '#1e1e1e' // text on pastel blocks, in both themes
/** Opacity of the wires that go almost everywhere, until a block they touch is selected. */
const QUIET = 0.16
const EDGE = {
  light: { data: '#6b6a63', state: '#6b6a63', residual: '#e8590c', time: '#e8590c' },
  dark: { data: '#a3a3a8', state: '#a3a3a8', residual: '#ffa94d', time: '#ffa94d' },
}

/** Letter, head bands and matrix cells, drawn on a transparent plane just in front of a block. */
function faceDecal(p: Part3D): THREE.Mesh | null {
  if (!p.face && !p.bands && !p.grid && !p.outlines) return null
  const res = 128 / Math.max(0.5, Math.min(p.w, p.h))
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(Math.min(1024, p.w * res))
  canvas.height = Math.round(Math.min(1024, p.h * res))
  const { width: W, height: H } = canvas
  const c = canvas.getContext('2d')
  if (!c) return null
  c.strokeStyle = INK
  if (p.grid) {
    const { rows, cols, masked, fills } = p.grid
    fills?.forEach((color, i) => {
      c.fillStyle = color
      c.fillRect(((i % cols) * W) / cols, (Math.floor(i / cols) * H) / rows, W / cols + 1, H / rows + 1)
    })
    if (masked) {
      c.fillStyle = 'rgb(30 30 30 / .5)'
      for (let i = 0; i < rows; i++) for (let j = i + 1; j < cols; j++) c.fillRect((j * W) / cols, (i * H) / rows, W / cols, H / rows)
    }
    c.globalAlpha = 0.45
    c.lineWidth = 1.5
    c.beginPath()
    for (let i = 1; i < rows; i++) c.rect(0, (i * H) / rows, W, 0)
    for (let j = 1; j < cols; j++) c.rect((j * W) / cols, 0, 0, H)
    c.stroke()
  }
  if (p.bands && p.bands > 1) {
    c.globalAlpha = 0.4
    c.lineWidth = 2
    c.setLineDash([8, 6])
    c.beginPath()
    for (let j = 1; j < p.bands; j++) {
      c.moveTo((j * W) / p.bands, 0)
      c.lineTo((j * W) / p.bands, H)
    }
    c.stroke()
  }
  if (p.outlines) {
    c.globalAlpha = 0.9
    c.lineWidth = Math.max(2, W * 0.011)
    for (const { x, y, w, h } of p.outlines) c.strokeRect(x * W, y * H, w * W, h * H)
  }
  if (p.face) {
    c.globalAlpha = 1
    c.fillStyle = INK
    c.textAlign = 'center'
    c.textBaseline = 'middle'
    const base = H * 0.72
    c.font = `${base}px ${HAND_FONT}`
    const fit = Math.min(1, (W * 0.84) / c.measureText(p.face).width)
    c.font = `${base * fit}px ${HAND_FONT}`
    c.fillText(p.face, W / 2, H * 0.54)
  }
  const map = new THREE.CanvasTexture(canvas)
  map.colorSpace = THREE.SRGBColorSpace
  map.anisotropy = 4
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(p.w, p.h), new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false }))
  mesh.position.set(p.x, p.y, p.z + p.d / 2 + 0.006)
  return mesh
}

/** Random dots on the three visible faces of a noise block. */
function speckles(p: Part3D, seed: string): THREE.Mesh[] {
  const faces: { w: number; h: number; at: [number, number, number]; turn: [number, number, number] }[] = [
    { w: p.w, h: p.h, at: [0, 0, p.d / 2 + 0.006], turn: [0, 0, 0] },
    { w: p.d, h: p.h, at: [p.w / 2 + 0.006, 0, 0], turn: [0, Math.PI / 2, 0] },
    { w: p.w, h: p.d, at: [0, p.h / 2 + 0.006, 0], turn: [-Math.PI / 2, 0, 0] },
  ]
  const rand = rng(hashSeed(seed))
  return faces.map((f) => {
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(8, Math.round(f.w * 110))
    canvas.height = Math.max(8, Math.round(f.h * 110))
    const c = canvas.getContext('2d')
    for (let i = 0; c && i < f.w * f.h * 130; i++) {
      c.fillStyle = rand() < 0.5 ? 'rgb(30 30 30 / .75)' : 'rgb(255 255 255 / .9)'
      c.fillRect(rand() * canvas.width, rand() * canvas.height, 5, 5)
    }
    const map = new THREE.CanvasTexture(canvas)
    map.colorSpace = THREE.SRGBColorSpace
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(f.w, f.h), new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false }))
    mesh.position.set(p.x + f.at[0], p.y + f.at[1], p.z + f.at[2])
    mesh.rotation.set(...f.turn)
    return mesh
  })
}

function fillLabel(el: HTMLElement, text: string): void {
  for (const r of subscriptRuns(text)) {
    const s = document.createElement(r.sub ? 'sub' : r.sup ? 'sup' : 'span')
    s.textContent = r.text
    el.appendChild(s)
  }
}

function textLabel(text: string, theme: ThemeName): HTMLDivElement {
  const el = document.createElement('div')
  Object.assign(el.style, labelStyle(theme), { fontFamily: HAND_FONT, fontSize: '15px' })
  el.textContent = text
  return el
}

/** Focusable overlay label: the keyboard and screen-reader handle of a block. */
function nodeLabel(n: Node3D, theme: ThemeName, testid: string, act: { select: () => void; open: () => void; hover: () => void } | null, accent = false): HTMLDivElement {
  const el = document.createElement('div')
  el.dataset.testid = testid
  Object.assign(el.style, labelStyle(theme))
  const name = document.createElement('div')
  fillLabel(name, n.label!)
  Object.assign(name.style, { fontFamily: HAND_FONT, fontSize: '14px' })
  el.appendChild(name)
  n.lines.forEach((l, i) => {
    const line = document.createElement('div')
    fillLabel(line, l)
    Object.assign(line.style, { fontFamily: MONO_FONT, fontSize: i === 0 ? '11px' : '10px', opacity: i === 0 || accent ? '1' : '0.75' })
    el.appendChild(line)
  })
  if (n.composite) {
    const open = document.createElement('div')
    open.textContent = 'open ↗'
    Object.assign(open.style, { fontFamily: HAND_FONT, fontSize: '12px', color: THEMES[theme].accent })
    el.appendChild(open)
  }
  if (act) {
    el.tabIndex = 0
    el.setAttribute('role', 'button')
    el.setAttribute('aria-pressed', 'false')
    el.setAttribute('aria-label', `${n.label}, ${n.lines.join(', ')}${n.composite ? ', press Enter to open' : ''}`)
    el.style.pointerEvents = 'auto'
    el.style.cursor = 'pointer'
    el.addEventListener('focus', act.select)
    el.addEventListener('mouseenter', act.hover)
    el.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return
      e.preventDefault()
      if (n.composite && e.key === 'Enter') act.open()
      else act.select()
    })
  }
  return el
}

interface Built {
  group: THREE.Group
  items: StageItem[]
  edges: { edge: Edge3D; mat: LineMaterial }[]
  labelObstacles: [V3, V3][]
}

function build(layout: Layout3D, theme: ThemeName, unrolled: boolean, keepLabelsClear: boolean, accentId: string | undefined, act: { select: (key: string) => void; open: (key: string) => void; hover: (key: string) => void }): Built {
  const t = THEMES[theme]
  const group = new THREE.Group()
  const items: StageItem[] = []

  for (const n of layout.nodes) {
    const accent = !unrolled && !!accentId && n.id === accentId
    const solids = n.parts.map((p, i) => {
      const thin = Math.min(p.w, p.h, p.d)
      const solid = addSolid(group, [p.x, p.y, p.z], [p.w, p.h, p.d], p.color ?? KIND_STYLE[p.kind].color, t.stroke, `${n.id}:${i}`, {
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

export default function Inside3D({ graph, unrolled, theme, selectedId, stickyId = null, accentId, selectedLayer, onSelect, onHover, onBackground, onOpen, onSelectLayer, onUnsupported }: Props) {
  const hostRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<Stage | null>(null)
  const shown = useRef<Layout3D | null>(null)
  const layout = useMemo(() => (unrolled ? layoutUnrolled3D(unrolled) : layoutGraph3D(graph)), [graph, unrolled])
  const selectedKey = unrolled ? (selectedLayer === null ? null : `layer:${selectedLayer}`) : selectedId

  // The stage lives longer than one render: always call the latest handlers.
  const act = {
    select: (key: string) => (unrolled ? onSelectLayer(Number(key.slice('layer:'.length))) : onSelect(key)),
    open: (key: string) => {
      const n = unrolled ? undefined : graph.nodes.find((x) => x.id === key)
      if (n?.detail) onOpen(n)
    },
    hover: (key: string | null) => !unrolled && onHover(key),
    background: () => !unrolled && onBackground(),
  }
  const actRef = useRef(act)
  useEffect(() => {
    actRef.current = act
  })

  // Canvas text needs the handwritten font to be loaded first.
  const [fontReady, setFontReady] = useState(false)
  useEffect(() => {
    let live = true
    const done = () => live && setFontReady(true)
    document.fonts.load('40px Excalifont').then(done, done)
    return () => {
      live = false
    }
  }, [])

  useEffect(() => {
    let stage: Stage
    try {
      stage = new Stage(hostRef.current!, { interactiveLabels: true, diagram: true, fov: 16 })
    } catch (e) {
      console.warn('3D inside view unavailable, falling back to 2D:', e)
      hostRef.current?.replaceChildren()
      onUnsupported()
      return
    }
    stage.onSelect = (k) => actRef.current.select(k)
    stage.onOpen = (k) => actRef.current.open(k)
    stage.onHover = (k) => actRef.current.hover(k)
    stage.onBackground = () => actRef.current.background()
    stageRef.current = stage
    shown.current = null
    return () => {
      stage.dispose()
      stageRef.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- one stage per mount
  }, [])

  useEffect(() => {
    const stage = stageRef.current
    if (!stage || !fontReady) return
    const overview = graph.id === 'unet' || graph.id === 'controlnet'
    const { group, items, edges, labelObstacles } = build(layout, theme, !!unrolled, overview, accentId, {
      select: (k) => actRef.current.select(k),
      open: (k) => actRef.current.open(k),
      hover: (k) => actRef.current.hover(k),
    })
    stage.onHighlight = (sel) => {
      for (const { edge, mat } of edges) {
        const active = !unrolled && sel !== null && (edge.from === sel || edge.to === sel)
        mat.color.set(active ? THEMES[theme].accent : EDGE[theme][edge.kind])
        mat.linewidth = active ? 2.6 : 1.6
        mat.opacity = edge.quiet && !active ? QUIET : 1
      }
    }
    // Re-sync the selection with React's before the new content is drawn: a key that exists in both
    // diagrams (stacked LSTM "ih") must not stay highlighted after the inspector was cleared.
    stage.setSelected(selectedKey)
    stage.setContent(group, items, { min: layout.min, max: layout.max, points: layout.edges.flatMap((e) => e.points), labelObstacles }, theme, shown.current !== layout, unrolled ? [0.36, 0.42, 1] : [0.32, 0.3, 1])
    shown.current = layout
    // eslint-disable-next-line react-hooks/exhaustive-deps -- selectedKey is pushed by the effect below as well
  }, [graph.id, layout, theme, unrolled, accentId, fontReady])

  useEffect(() => {
    stageRef.current?.setSelected(selectedKey)
  }, [selectedKey, layout])
  const stickyKey = unrolled ? null : stickyId
  useEffect(() => {
    stageRef.current?.setSticky(stickyKey)
  }, [stickyKey, layout, fontReady])

  const t = THEMES[theme]
  return (
    <div
      className="relative size-full overflow-hidden"
      style={{ background: t.bg }}
      role="group"
      aria-label={unrolled ? 'Unrolled recurrent network, 3D' : `${graph.title}: 3D flow diagram`}
      data-testid={unrolled ? 'inside-unrolled' : `inside-graph-${graph.id}`}
    >
      <div ref={hostRef} className="absolute inset-0" data-testid="inside-3d" />
      <button type="button" className="btn absolute top-2 right-2 h-6" onClick={() => stageRef.current?.fit()} data-testid="inside-reset-view">
        Reset view
      </button>
    </div>
  )
}
