import { type Layout, type Block, INPUT_ID, LOSS_ID } from '../layout'
import * as THREE from 'three'
import { type RefObject, useEffect, useRef } from 'react'
import type { Stage } from '../stage'
import type { DemoFrame } from '../../demo/frames'
import type { Pulse } from '../stage/highlights'
import { type V3, THEMES } from '../stage/scene'
import { ROLES } from '../../palette'
import { arrivalMs, BUMP_MS, flash, spring, sweepMs, SWELL } from '../../demo/backprop'

/** Where the demo is. The 3D view needs no picture: its card comes as a ready-made node. */
export interface DemoStop {
  phase: 'forward' | 'loss' | 'backprop'
  anchor?: DemoFrame['anchor']
  context?: DemoFrame['context']
  /** Layer being traversed; null = the input. */
  layerId: string | null
  /** Sub-step inside the block (e.g. LSTM layer 0 then layer 1): the packet moves along the block. */
  partIndex: number
  partCount: number
}

const PINK = ROLES.loss.color
const PACKET_MS = 650
const TAIL = 5
const NO_PULSE: ReadonlyMap<string, Pulse> = new Map()

const reducedMotion = (): boolean => matchMedia('(prefers-reduced-motion: reduce)').matches
const top = (b: Block): number => b.y + b.h / 2

/** Where the packet rests. The card points at it. */
export function packetTarget(layout: Layout, demo: DemoStop): V3 | null {
  if (demo.phase !== 'forward') {
    const l = layout.loss
    if (l) return [(l.from + l.to) / 2, ((l.outputY ?? l.ghost.y) + l.ghost.y) / 2, l.ghost.z]
    const last = layout.blocks[layout.blocks.length - 1]
    return [last.x + last.w / 2, top(last) * 0.8, last.z]
  }
  if (demo.context) return null
  const branch = demo.layerId ? layout.transformers.get(demo.layerId) : undefined
  if (branch && demo.anchor) {
    if (demo.anchor === 'memory') return branch.memory[2]
    const b = demo.anchor === 'encoder' ? branch.encoder : demo.anchor === 'shifted-target' ? branch.shiftedTarget : branch.decoder
    return [b.x, top(b) + 0.22, b.z]
  }
  const b = layout.blocks.find((o) => o.id === (demo.layerId ?? INPUT_ID))
  if (!b) return null
  // Sub-steps (stacked layers) climb up the front face of the block, bottom = first; else on top.
  return demo.partCount > 1
    ? [b.x, b.y - b.h / 2 + (b.h * (demo.partIndex + 1)) / (demo.partCount + 1), b.z + b.d / 2 + 0.25]
    : [b.x, top(b) + 0.22, b.z]
}

/** A glowing ball and the tail it leaves when it sweeps back. */
class Packet {
  readonly group = new THREE.Group()
  readonly pos = new THREE.Vector3()
  raf = 0
  private readonly ball: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>
  private readonly halo: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>
  private readonly tail: THREE.Mesh<THREE.SphereGeometry, THREE.MeshBasicMaterial>[]

  constructor(r: number, start: V3) {
    const sphere = new THREE.SphereGeometry(r, 20, 14)
    const glow = (opacity: number) => new THREE.MeshBasicMaterial({ transparent: true, opacity, depthWrite: false })
    this.ball = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial())
    this.halo = new THREE.Mesh(sphere, glow(0.22))
    this.tail = Array.from({ length: TAIL }, (_, i) => new THREE.Mesh(sphere, glow(0.5 * (1 - i / TAIL))))
    for (const m of [this.ball, this.halo, ...this.tail]) m.renderOrder = 10
    this.group.add(this.ball, this.halo, ...this.tail)
    this.pos.set(...start)
  }

  color(c: string): void {
    for (const m of [this.ball, this.halo, ...this.tail]) m.material.color.set(c)
  }

  place(p: THREE.Vector3, swell: number, trail: THREE.Vector3[] = []): void {
    this.pos.copy(p)
    this.ball.position.copy(p)
    this.halo.position.copy(p)
    this.halo.scale.setScalar(2 + swell)
    this.tail.forEach((m, i) => {
      m.visible = i < trail.length
      if (trail[i]) m.position.copy(trail[i])
      m.scale.setScalar(0.85 - (0.6 * i) / TAIL)
    })
  }

  dispose(scene: THREE.Scene): void {
    cancelAnimationFrame(this.raf)
    scene.remove(this.group)
    this.ball.geometry.dispose()
    for (const m of [this.ball, this.halo, ...this.tail]) m.material.dispose()
  }
}

/** Path of the gradient: from the loss to the input, just over the blocks. */
function returnPath(layout: Layout): { from: number; to: number; at: (x: number) => THREE.Vector3 } {
  const blocks = [...layout.blocks].sort((a, b) => a.x - b.x)
  const last = blocks[blocks.length - 1]
  const from = layout.loss ? (layout.loss.from + layout.loss.to) / 2 : last.x + last.w / 2
  return {
    from,
    to: blocks[0].x,
    at: (x) => {
      const i = blocks.findIndex((b) => b.x >= x)
      const b = i < 0 ? last : blocks[i]
      const a = i > 0 ? blocks[i - 1] : b
      const k = b.x > a.x && x < b.x ? (x - a.x) / (b.x - a.x) : 1
      return new THREE.Vector3(x, top(a) + (top(b) - top(a)) * k + (x >= last.x && !layout.loss ? 0.08 : 0.3), a.z + (b.z - a.z) * k)
    },
  }
}

/** Demo: a packet travels to the current block, then the error sweeps back and each block reacts to it. */
export function useDemoOverlay(sceneRef: RefObject<Stage | null>, layout: Layout, demo: DemoStop | null | undefined, theme: 'light' | 'dark'): void {
  const packetRef = useRef<Packet | null>(null)
  useEffect(() => {
    const s = sceneRef.current
    if (!s || !demo) return
    const target = packetTarget(layout, demo)
    if (!target) {
      if (packetRef.current) packetRef.current.group.visible = false
      s.requestRender()
      return
    }
    const still = reducedMotion()
    let o = packetRef.current
    if (!o) {
      const r = Math.max(0.18, Math.min(0.45, (layout.max[0] - layout.min[0]) * 0.012))
      o = packetRef.current = new Packet(r, [layout.blocks[0].x - 1, 0.3, 0])
      s.scene.add(o.group)
    }
    const packet = o
    packet.group.visible = true
    packet.color(demo.phase === 'forward' ? THEMES[theme].accent : PINK)
    const t0 = performance.now()
    const animate = (step: (ms: number) => boolean) => {
      const tick = () => {
        const more = step(performance.now() - t0)
        s.requestRender()
        if (more) packet.raf = requestAnimationFrame(tick)
      }
      tick()
    }

    if (demo.phase === 'backprop') {
      const { from, to, at } = returnPath(layout)
      if (still) {
        // No movement: the blocks whose weights change are simply pink.
        packet.place(at(to), 0)
        s.setPulses(new Map(layout.blocks.map((b) => [b.id, { scale: 1, tint: b.params > 0 ? 0.55 : 0.12, color: PINK }])))
      } else {
        const duration = sweepMs(layout.blocks.length)
        const arrivals = layout.blocks.map((b) => ({ b, ms: arrivalMs(b.x, from, to, duration) }))
        animate((ms) => {
          const xAt = (t: number) => from + (to - from) * Math.max(0, Math.min(1, t / duration))
          const trail = ms < duration ? Array.from({ length: TAIL }, (_, i) => at(xAt(ms - 55 * (i + 1)))) : []
          packet.place(at(xAt(ms)), 0.5 + 0.5 * Math.sin(ms / 90), trail)
          const pulses = new Map<string, Pulse>()
          for (const { b, ms: arrival } of arrivals) {
            const age = ms - arrival
            if (age <= 0 || age >= BUMP_MS) continue
            const learns = b.params > 0
            pulses.set(b.id, { scale: 1 + (learns ? SWELL.trainable : SWELL.passive) * spring(age), tint: (learns ? 0.8 : 0.3) * flash(age), color: PINK })
          }
          s.setPulses(pulses)
          return ms < duration + BUMP_MS
        })
      }
    } else {
      const from = packet.pos.clone()
      const end = new THREE.Vector3(...target)
      animate((ms) => {
        const k = still ? 1 : Math.min(1, ms / PACKET_MS)
        const e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2
        const p = from.clone().lerp(end, e)
        p.y += Math.sin(Math.PI * e) * Math.min(1.2, from.distanceTo(end) * 0.25) // a little hop
        packet.place(p, 0.5 * Math.sin(Math.PI * e))
        if (demo.phase !== 'loss') return k < 1
        // The comparison itself reacts once the output reaches it, and stays pink.
        const hit = still ? BUMP_MS : ms - PACKET_MS
        s.setPulses(new Map([[LOSS_ID, { scale: 1 + SWELL.trainable * spring(hit), tint: hit > 0 ? 0.6 : 0, color: PINK }]]))
        return hit < BUMP_MS
      })
    }
    return () => {
      cancelAnimationFrame(packet.raf)
      s.setPulses(NO_PULSE)
    }
  }, [sceneRef, demo, layout, theme])

  const on = !!demo
  useEffect(() => {
    if (!on) return
    const s = sceneRef.current
    return () => {
      if (s) packetRef.current?.dispose(s.scene)
      packetRef.current = null
      s?.requestRender()
    }
  }, [sceneRef, on])
}
