import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { fmt, type RunResult } from '@/engine'
import type { Visual } from '@/presets/examples'
import { drawVisualCard } from '@/ui/demo/draw'
import { INPUT_ID, computeLayout, shapeLabel, type Block, type BlockKind, type Layout } from './layout'
import { sketchArrow } from './sketch'
import type { Rect } from './labels'
import { HAND_FONT, MONO_FONT, Stage, THEMES, addSolid, labelStyle, lineGeometry, type StageItem, type V3 } from './stage'

export interface Network3DProps {
  result: RunResult
  theme: 'light' | 'dark'
  selectedId: string | null
  onSelect: (layerId: string) => void
  /** Double-click on a block, or the "Open inside view" button, for layers with internals. */
  onOpenInside?: (layerId: string) => void
  /** Worked demo: the input travels as a glowing packet, the current output floats above its block. */
  demo?: DemoStop | null
}

export interface DemoStop {
  /** Layer being traversed; null = the input. */
  layerId: string | null
  /** Sub-step inside the block (e.g. LSTM layer 0 then layer 1): the packet moves along the block. */
  partIndex: number
  partCount: number
  title: string
  visual?: () => Visual
}

/** Width of the floating demo card, relative to the length of the network. */
function demoCardWidth(layout: Layout): number {
  // Long networks: a share of their length; short ones (1–2 big blocks): as wide as the blocks are tall.
  return Math.max(3, Math.min(30, Math.max((layout.max[0] - layout.min[0]) * 0.34, layout.max[1] * 1.4)))
}
const PACKET_MS = 650
/** Above this many blocks, activation / norm / dropout labels appear only on hover or selection. */
const DENSE_BLOCKS = 14

const FILL: Record<BlockKind, string> = {
  conv: '#a5d8ff',
  pool: '#b2f2bb',
  classic: '#ffec99',
  recurrent: '#ffc9c9',
  transformer: '#d0bfff',
  input: '#e9ecef',
}

/** Name, shape and parameter count of a block, as an overlay label. */
function makeLabel(block: Block, index: number, theme: 'light' | 'dark', dense: boolean): HTMLDivElement {
  const el = document.createElement('div')
  el.dataset.testid = `label3d-${block.id}`
  Object.assign(el.style, labelStyle(theme))
  const type = document.createElement('div')
  // "#5 Bottleneck": the number is the row of the layer in the table.
  type.textContent = block.id === INPUT_ID ? block.type : `#${index} ${block.type}`
  Object.assign(type.style, { fontFamily: HAND_FONT, fontSize: block.marker ? '11px' : '14px' })
  el.appendChild(type)
  if (!block.marker) {
    const shape = document.createElement('div')
    shape.textContent = shapeLabel(block.shape)
    Object.assign(shape.style, { fontFamily: MONO_FONT, fontSize: '11px' })
    el.appendChild(shape)
    // Dense networks: two lines per label, the parameter count lives in the table.
    if (block.params > 0 && !dense) {
      const params = document.createElement('div')
      params.textContent = `${fmt(block.params)} params`
      Object.assign(params.style, { fontFamily: MONO_FONT, fontSize: '10px', opacity: '0.7' })
      el.appendChild(params)
    }
  }
  return el
}

/** Boxes, labels and ground arrows of the network. */
function buildNetwork(layout: Layout, theme: 'light' | 'dark'): { group: THREE.Group; items: StageItem[] } {
  const t = THEMES[theme]
  const group = new THREE.Group()
  const dense = layout.blocks.length > DENSE_BLOCKS
  const items = layout.blocks.map((block, index): StageItem => {
    const { x, y, z, w, h, d } = block
    return {
      key: block.id,
      solids: [addSolid(group, [x, y, z], [w, h, d], FILL[block.kind], t.stroke, block.id)],
      label: makeLabel(block, index, theme, dense),
      quiet: dense && block.marker,
      min: [x - w / 2, 0, z - d / 2],
      max: [x + w / 2, y + h / 2, z + d / 2],
      labelOffset: block.marker ? 24 : 0,
    }
  })
  // Hand-drawn arrows between consecutive blocks, at ground level.
  const arrows: number[] = []
  for (let i = 1; i < layout.blocks.length; i++) {
    const a = layout.blocks[i - 1]
    const b = layout.blocks[i]
    arrows.push(...sketchArrow([a.x + a.w / 2 + 0.06, 0.06, a.z], [b.x - b.w / 2 - 0.06, 0.06, b.z], b.id + '>', 0.015))
  }
  if (arrows.length) group.add(new THREE.LineSegments(lineGeometry(arrows), new THREE.LineBasicMaterial({ color: t.stroke })))
  return { group, items }
}

export default function Network3D({ result, theme, selectedId, onSelect, onOpenInside, demo }: Network3DProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const insideBtnRef = useRef<HTMLButtonElement>(null)
  const resetBtnRef = useRef<HTMLButtonElement>(null)
  const sceneRef = useRef<Stage | null>(null)
  const lastLayout = useRef<Layout | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  const layout = useMemo(() => computeLayout(result), [result])
  const demoOn = !!demo
  const lastDemoOn = useRef(false)

  // Mount: create the renderer once.
  useEffect(() => {
    let s: Stage
    try {
      s = new Stage(hostRef.current!)
    } catch {
      hostRef.current?.replaceChildren()
      setUnavailable(true)
      return
    }
    sceneRef.current = s
    lastLayout.current = null
    return () => {
      s.dispose()
      sceneRef.current = null
    }
  }, [])

  // Labels never cover the floating demo card or the buttons: hand their screen rectangles to the stage.
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    s.screenObstacles = () => {
      const host = hostRef.current
      if (!host) return []
      const hr = host.getBoundingClientRect()
      const out: Rect[] = []
      for (const b of [insideBtnRef.current, resetBtnRef.current]) {
        if (!b) continue
        const r = b.getBoundingClientRect()
        out.push({ l: r.left - hr.left - 4, r: r.right - hr.left + 4, t: r.top - hr.top - 4, b: r.bottom - hr.top + 4 })
      }
      const card = demoObjects.current?.card
      if (card) {
        const cam = s.camera
        cam.updateMatrixWorld()
        const right = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 0)
        const up = new THREE.Vector3().setFromMatrixColumn(cam.matrixWorld, 1)
        const pts = [-1, 1].flatMap((sx) =>
          [-1, 1].map((sy) => {
            const p = card.position.clone().addScaledVector(right, (sx * card.scale.x) / 2).addScaledVector(up, (sy * card.scale.y) / 2).project(cam)
            return { x: (p.x * 0.5 + 0.5) * host.clientWidth, y: (-p.y * 0.5 + 0.5) * host.clientHeight }
          }),
        )
        out.push({
          l: Math.min(...pts.map((p) => p.x)) - 4,
          r: Math.max(...pts.map((p) => p.x)) + 4,
          t: Math.min(...pts.map((p) => p.y)) - 4,
          b: Math.max(...pts.map((p) => p.y)) + 4,
        })
      }
      return out
    }
    s.requestRender()
  }, [])

  const hasInside = useMemo(() => new Set(result.layers.filter((l) => l.internals && !l.error).map((l) => l.id)), [result])

  // Sticky hover: the last block with internals the pointer passed over drives the "Open inside view"
  // button, so the pointer can travel to it without a click. It never touches `selectedId` (the table).
  const [lastHoveredId, setLastHoveredId] = useState<string | null>(null)
  const stickyId = lastHoveredId && hasInside.has(lastHoveredId) ? lastHoveredId : null // gone after a Calculate
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    s.onSelect = (id) => {
      if (id.startsWith('__')) return
      setLastHoveredId(null) // an explicit click wins
      onSelect(id)
    }
    s.onHover = (id) => {
      if (id && hasInside.has(id)) setLastHoveredId(id)
    }
    s.onBackground = () => setLastHoveredId(null)
  }, [onSelect, hasInside])
  useEffect(() => {
    if (sceneRef.current) sceneRef.current.onOpen = (id) => hasInside.has(id) && onOpenInside?.(id)
  }, [onOpenInside, hasInside])
  const targetId = stickyId ?? selectedId
  const insideTarget = targetId && hasInside.has(targetId) && onOpenInside ? result.layers.find((l) => l.id === targetId) : undefined
  const insideTargetId = insideTarget?.id
  useEffect(() => sceneRef.current?.requestRender(), [insideTargetId])

  // Rebuild blocks when the result or theme changes; re-fit the camera only for a new result.
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    const { group, items } = buildNetwork(layout, theme)
    s.setSelected(selectedId)
    // Extend below the ground: room for the (possibly staggered) labels.
    // During a demo, keep room above the blocks for the floating output card.
    const top = layout.max[1] + (demoOn ? demoCardWidth(layout) * 0.8 : 0)
    const bounds = { min: [layout.min[0], layout.blocks.length > DENSE_BLOCKS ? -4 : -2.2, layout.min[2]] as V3, max: [layout.max[0], top, layout.max[2]] as V3 }
    s.setContent(group, items, bounds, theme, lastLayout.current !== layout || lastDemoOn.current !== demoOn)
    lastLayout.current = layout
    lastDemoOn.current = demoOn
    // eslint-disable-next-line react-hooks/exhaustive-deps -- selectedId handled by the effect below
  }, [layout, theme, demoOn])

  // Demo: a packet travels to the current block (part by part inside it) and the output card floats above.
  const demoObjects = useRef<{ packet: THREE.Mesh; halo: THREE.Mesh; card: THREE.Sprite | null; pos: THREE.Vector3; raf: number } | null>(null)
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    if (!demo) {
      const o = demoObjects.current
      if (o) {
        cancelAnimationFrame(o.raf)
        for (const m of [o.packet, o.halo, o.card]) if (m) disposeDemoObject(s.scene, m)
        demoObjects.current = null
        s.requestRender()
      }
      return
    }
    const block = layout.blocks.find((b) => b.id === (demo.layerId ?? INPUT_ID))
    if (!block) return
    const t = THEMES[theme]
    let o = demoObjects.current
    if (!o) {
      const r = Math.max(0.18, Math.min(0.45, (layout.max[0] - layout.min[0]) * 0.012))
      const packet = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), new THREE.MeshBasicMaterial({ color: t.accent }))
      const halo = new THREE.Mesh(new THREE.SphereGeometry(r * 2, 20, 14), new THREE.MeshBasicMaterial({ color: t.accent, transparent: true, opacity: 0.22, depthWrite: false }))
      packet.renderOrder = halo.renderOrder = 10
      s.scene.add(packet, halo)
      o = demoObjects.current = { packet, halo, card: null, pos: new THREE.Vector3(layout.blocks[0].x - 1, 0.3, 0), raf: 0 }
    }
    // Target: on top of the block, along X for sub-steps.
    // Sub-steps (stacked layers) climb up the front face of the block, bottom = first; else on top.
    const fy = (demo.partIndex + 1) / (demo.partCount + 1)
    const target =
      demo.partCount > 1
        ? new THREE.Vector3(block.x, block.y - block.h / 2 + block.h * fy, block.z + block.d / 2 + 0.25)
        : new THREE.Vector3(block.x, block.y + block.h / 2 + 0.22, block.z)
    const from = o.pos.clone()
    const t0 = performance.now()
    cancelAnimationFrame(o.raf)
    const objs = o
    const step = () => {
      const k = Math.min(1, (performance.now() - t0) / PACKET_MS)
      const e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2
      const p = from.clone().lerp(target, e)
      p.y += Math.sin(Math.PI * e) * Math.min(1.2, from.distanceTo(target) * 0.25) // a little hop
      objs.packet.position.copy(p)
      objs.halo.position.copy(p)
      objs.halo.scale.setScalar(1 + 0.25 * Math.sin(Math.PI * e))
      objs.pos.copy(p)
      s.requestRender()
      if (k < 1) objs.raf = requestAnimationFrame(step)
    }
    step()

    // The output card, as a sprite that always faces the camera, above the block.
    if (o.card) disposeDemoObject(s.scene, o.card)
    const canvas = drawVisualCard(demo.visual?.(), demo.title, theme)
    const tex = new THREE.CanvasTexture(canvas)
    tex.colorSpace = THREE.SRGBColorSpace
    tex.anisotropy = 4
    const card = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false }))
    const cw = demoCardWidth(layout)
    const ch = Math.min(cw * 0.8 - 0.2, (cw * canvas.height) / canvas.width)
    card.scale.set((ch * canvas.width) / canvas.height, ch, 1)
    const half = card.scale.x / 2
    const cx = Math.max(layout.min[0] + half, Math.min(layout.max[0] - half, block.x))
    card.position.set(cx, layout.max[1] + 0.25 + ch / 2, block.z)
    card.renderOrder = 20
    s.scene.add(card)
    o.card = card
    s.requestRender()
  }, [demo, layout, theme])

  useEffect(
    () => () => {
      const o = demoObjects.current
      if (o) cancelAnimationFrame(o.raf)
    },
    [],
  )

  useEffect(() => {
    sceneRef.current?.setSelected(selectedId)
  }, [selectedId])
  useEffect(() => {
    sceneRef.current?.setSticky(stickyId)
  }, [stickyId, layout])

  const t = THEMES[theme]
  const failed = layout.truncated ? result.layers[layout.truncated.index] : null
  const note = layout.truncated
    ? `Layer ${layout.truncated.index + 1}${failed ? ` (${failed.type})` : ''} has an error: showing the network up to ${
        layout.truncated.index === 0 ? 'the input' : `layer ${layout.truncated.index}`
      }.`
    : null

  if (unavailable) {
    return <p role="status" className="p-3 text-muted-foreground">3D view requires WebGL. Use the Table to inspect the network.</p>
  }

  return (
    <div
      style={{ position: 'relative', width: '100%', height: '100%', minHeight: 240, background: t.bg, overflow: 'hidden' }}
      data-testid="network3d"
    >
      <div ref={hostRef} style={{ position: 'absolute', inset: 0 }} />
      <button
        ref={resetBtnRef}
        type="button"
        title="Drag to orbit · scroll to zoom · right-drag to pan"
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
          ref={insideBtnRef}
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

function disposeDemoObject(scene: THREE.Scene, o: THREE.Mesh | THREE.Sprite): void {
  scene.remove(o)
  if (o instanceof THREE.Mesh) o.geometry.dispose()
  const m = o.material as THREE.Material & { map?: THREE.Texture | null }
  m.map?.dispose()
  m.dispose()
}
