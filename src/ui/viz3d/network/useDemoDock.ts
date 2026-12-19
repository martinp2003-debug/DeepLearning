import * as THREE from 'three'
import { useEffect, useRef, useState, type RefObject } from 'react'
import type { Stage } from '../stage'
import type { Layout } from '../layout'
import type { Rect } from '../labels'
import { cornersOf } from '../stage/camera'
import type { V3 } from '../stage/scene'
import { packetTarget, type DemoStop } from './useDemoOverlay'

export const CARD_INSET = 8
/** Room reserved for the card (px). Depends on the view only, so that the camera does not move from stop to stop. */
const cardRoom = (w: number, h: number) => ({ width: w < 900 ? 300 : 360, height: Math.max(180, Math.min(340, h * 0.62)) })

interface DockOptions {
  sceneRef: RefObject<Stage | null>
  hostRef: RefObject<HTMLDivElement | null>
  insideBtnRef: RefObject<HTMLButtonElement | null>
  resetBtnRef: RefObject<HTMLButtonElement | null>
  hasCard: boolean
  docked: boolean
  layout: Layout
  demo?: DemoStop | null
}

export function useDemoDock({ sceneRef, hostRef, insideBtnRef, resetBtnRef, hasCard, docked, layout, demo }: DockOptions) {
  const cardRef = useRef<HTMLDivElement>(null)
  const tieRef = useRef<SVGPathElement>(null)
  const [room, setRoom] = useState(() => cardRoom(1200, 600))
  // Labels never cover the demo card or the buttons: hand their screen rectangles to the stage.
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    s.screenObstacles = () => {
      const host = hostRef.current
      if (!host) return []
      const hr = host.getBoundingClientRect()
      const out: Rect[] = []
      for (const b of [insideBtnRef.current, resetBtnRef.current, cardRef.current]) {
        if (!b) continue
        const r = b.getBoundingClientRect()
        out.push({ l: r.left - hr.left - 4, r: r.right - hr.left + 4, t: r.top - hr.top - 4, b: r.bottom - hr.top + 4 })
      }
      return out
    }
    s.requestRender()
    return () => { s.screenObstacles = () => [] }
  }, [sceneRef, hostRef, insideBtnRef, resetBtnRef])

  // The card takes a corner: frame the network in what is left, now and after every fit (resize, Reset view).
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    s.onFit = () => {
      const host = hostRef.current
      if (!host) return
      const { clientWidth: w, clientHeight: h } = host
      const next = cardRoom(w, h)
      setRoom((r) => (r.width === next.width && r.height === next.height ? r : next))
      if (docked) frameAround(s, layout, { l: w - CARD_INSET - next.width, r: w, t: 0, b: CARD_INSET + next.height }, w, h)
    }
    s.fit()
    return () => { s.onFit = () => {} }
  }, [docked, layout, hostRef, sceneRef])

  // Step changes can resize the card even when reduced motion leaves the scene idle.
  useEffect(() => {
    const card = cardRef.current
    if (!card) return
    const observer = new ResizeObserver(() => sceneRef.current?.requestRender())
    observer.observe(card)
    return () => observer.disconnect()
  }, [hasCard, sceneRef])

  // A dashed line ties the card to the block it talks about, wherever the camera goes.
  useEffect(() => {
    const s = sceneRef.current
    const tie = tieRef.current
    const target = docked && demo && demo.phase !== 'backprop' ? packetTarget(layout, demo) : null
    if (!s || !tie || !target) return
    s.onFrame = () => {
      const card = cardRef.current
      const host = hostRef.current
      if (!card || !host) return
      const p = new THREE.Vector3(...target).project(s.camera)
      const x = (p.x * 0.5 + 0.5) * host.clientWidth
      const y = (-p.y * 0.5 + 0.5) * host.clientHeight
      const l = card.offsetLeft
      const b = card.offsetTop + card.offsetHeight
      // From the nearest side: the left edge for a block on the left, the bottom edge for one below.
      const [cx, cy] = x < l ? [l, Math.max(card.offsetTop + 18, Math.min(b - 12, y))] : [Math.min(l + card.offsetWidth - 18, x), b]
      const [mx, my] = x < l ? [(cx + x) / 2, cy] : [cx, (cy + y) / 2]
      tie.setAttribute('d', x >= l && y <= b ? '' : `M${cx} ${cy}Q${mx} ${my} ${x} ${y}`)
    }
    s.requestRender()
    return () => {
      s.onFrame = () => {}
      tie.setAttribute('d', '')
    }
  }, [docked, demo, layout, hostRef, sceneRef])

  return { cardRef, tieRef, room }
}

/** Free space (px) around the network inside the view: its labels hang below the blocks. */
const MARGIN = { l: 28, r: 28, t: 18, b: 78 }
const GAP = 14

/**
 * Re-frames a scene that fit() just framed so that no block is under `card` (px, relative to the view), as
 * large as possible. The shift is a view offset, not a pan: orbiting still turns around the network.
 */
function frameAround(stage: Stage, layout: Layout, card: { l: number; t: number; r: number; b: number }, width: number, height: number): void {
  const { camera, controls } = stage
  const loss = layout.loss
  const boxes: [V3, V3][] = [...layout.blocks, ...(loss ? [loss.ghost] : [])].map((b) => [[b.x - b.w / 2, b.y - b.h / 2, b.z - b.d / 2], [b.x + b.w / 2, b.y + b.h / 2, b.z + b.d / 2]])
  if (loss) boxes.push([[layout.blocks[0].x, loss.returnY, 0], [loss.to, loss.returnY + 0.3, 0]])
  for (const { shell, shiftedTarget, feedback } of layout.transformers.values()) {
    boxes.push([shell.min, shell.max])
    const { x, y, z, w, h, d } = shiftedTarget
    boxes.push([[x - w / 2, y - h / 2, z - d / 2], [x + w / 2, y + h / 2, z + d / 2]])
    for (const p of feedback.curve) boxes.push([p, p])
  }
  const corners = boxes.map(([a, b]) => cornersOf(a, b))
  const original = camera.position.clone()
  const dir = original.clone().sub(controls.target)
  const start = dir.length() * 0.6
  dir.normalize()
  const p = new THREE.Vector3()
  for (let k = 0; k < 60; k++) {
    const dist = start * 1.04 ** k
    camera.position.copy(controls.target).addScaledVector(dir, dist)
    camera.updateMatrixWorld()
    const rects = corners.map((pts) => {
      const r = { l: Infinity, t: Infinity, r: -Infinity, b: -Infinity }
      for (const c of pts) {
        p.copy(c).project(camera)
        const x = (p.x * 0.5 + 0.5) * width
        const y = (-p.y * 0.5 + 0.5) * height
        r.l = Math.min(r.l, x); r.r = Math.max(r.r, x); r.t = Math.min(r.t, y); r.b = Math.max(r.b, y)
      }
      return r
    })
    const minX = MARGIN.l - Math.min(...rects.map((r) => r.l))
    const maxX = width - MARGIN.r - Math.max(...rects.map((r) => r.r))
    const minY = MARGIN.t - Math.min(...rects.map((r) => r.t))
    const maxY = height - MARGIN.b - Math.max(...rects.map((r) => r.b))
    if (minX > maxX || minY > maxY) continue
    // From the middle of the free range outwards: as centred as the card allows.
    const steps = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9, 0, 1]
    for (const fy of steps) {
      for (const fx of steps) {
        const dx = minX + (maxX - minX) * fx
        const dy = minY + (maxY - minY) * fy
        const hit = rects.some((r) => r.l + dx < card.r + GAP && r.r + dx > card.l - GAP && r.t + dy < card.b + GAP && r.b + dy > card.t - GAP)
        if (hit) continue
        camera.near = Math.max(0.05, dist / 100)
        camera.far = dist * 20
        camera.setViewOffset(width, height, -dx, -dy, width, height)
        controls.update()
        return
      }
    }
  }
  camera.position.copy(original)
  camera.updateMatrixWorld()
}
