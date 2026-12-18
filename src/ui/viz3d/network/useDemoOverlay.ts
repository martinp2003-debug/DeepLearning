import type { Visual } from '@/presets/examples'
import { type Layout, INPUT_ID } from '../layout'
import * as THREE from 'three'
import { type RefObject, useRef, useEffect } from 'react'
import { Stage } from '../stage'
import { THEMES } from '../stage/scene'
import { drawVisualCard } from '@/ui/demo/draw'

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
export function demoCardWidth(layout: Layout): number {
  // Long networks: a share of their length; short ones (1–2 big blocks): as wide as the blocks are tall.
  return Math.max(3, Math.min(30, Math.max((layout.max[0] - layout.min[0]) * 0.34, layout.max[1] * 1.4)))
}

const PACKET_MS = 650

function disposeDemoObject(scene: THREE.Scene, o: THREE.Mesh | THREE.Sprite): void {
  scene.remove(o)
  if (o instanceof THREE.Mesh) o.geometry.dispose()
  const m = o.material as THREE.Material & { map?: THREE.Texture | null }
  m.map?.dispose()
  m.dispose()
}

export function useDemoOverlay(sceneRef: RefObject<Stage | null>, layout: Layout, demo: DemoStop | null | undefined, theme: 'light' | 'dark') {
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
  return demoObjects
}
