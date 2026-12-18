import type { RunResult } from '@/engine'
import type { Loss } from '@/presets/key-ideas'
import { type DemoStop, demoCardWidth, useDemoOverlay } from './network/useDemoOverlay'
import { useRef, useState, useMemo, useEffect } from 'react'
import { Stage } from './stage'
import { type Layout, LOSS_ID, computeLayout } from './layout'
import type { Rect } from './labels'
import * as THREE from 'three'
import { buildNetwork, DENSE_BLOCKS } from './network/scene'
import { type V3, THEMES } from './stage/scene'
import { HAND_FONT } from './stage/overlay'

export type { DemoStop } from './network/useDemoOverlay'

export interface Network3DProps {
  result: RunResult
  theme: 'light' | 'dark'
  /** Layer types that make the loaded model special. Keep the reference stable: it rebuilds the scene. */
  keyBlocks: readonly string[]
  selectedId: string | null
  onSelect: (layerId: string) => void
  /** Double-click on a block, or the "Open inside view" button, for layers with internals. */
  onOpenInside?: (layerId: string) => void
  /** Adds the loss after the output: what it is compared with, and how. */
  loss?: Loss
  onOpenLoss?: () => void
  /** The loss is being explained: keep the error visible on its way back. */
  lossOpen?: boolean
  /** Worked demo: the input travels as a glowing packet, the current output floats above its block. */
  demo?: DemoStop | null
}

export default function Network3D({ result, theme, keyBlocks, selectedId, onSelect, onOpenInside, loss, onOpenLoss, lossOpen, demo }: Network3DProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const insideBtnRef = useRef<HTMLButtonElement>(null)
  const resetBtnRef = useRef<HTMLButtonElement>(null)
  const sceneRef = useRef<Stage | null>(null)
  const lastLayout = useRef<Layout | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  const layout = useMemo(() => computeLayout(result, loss), [result, loss])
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
  const [lossHovered, setLossHovered] = useState(false)
  const showReturn = useRef<((visible: boolean) => void) | undefined>(undefined)
  const [lastHoveredId, setLastHoveredId] = useState<string | null>(null)
  const stickyId = lastHoveredId && hasInside.has(lastHoveredId) ? lastHoveredId : null // gone after a Calculate
  useEffect(() => {
    const s = sceneRef.current
    if (!s) return
    s.onSelect = (id) => {
      if (id === LOSS_ID) onOpenLoss?.()
      if (id.startsWith('__')) return
      setLastHoveredId(null) // an explicit click wins
      onSelect(id)
    }
    s.onHover = (id) => {
      setLossHovered(id === LOSS_ID)
      if (id && hasInside.has(id)) setLastHoveredId(id)
    }
    s.onBackground = () => setLastHoveredId(null)
  }, [onSelect, onOpenLoss, hasInside])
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
    const { group, items, showReturn: show } = buildNetwork(layout, theme, keyBlocks, { onOpen: () => onOpenLoss?.(), onHover: setLossHovered })
    showReturn.current = show
    s.setSelected(selectedId)
    // Extend below the ground: room for the (possibly staggered) labels.
    // During a demo, keep room above the blocks for the floating output card.
    const top = layout.max[1] + (demoOn ? demoCardWidth(layout) * 0.8 : 0)
    const bounds = { min: [layout.min[0], layout.blocks.length > DENSE_BLOCKS ? -4 : -2.2, layout.min[2]] as V3, max: [layout.max[0], top, layout.max[2]] as V3 }
    s.setContent(group, items, bounds, theme, lastLayout.current !== layout || lastDemoOn.current !== demoOn)
    lastLayout.current = layout
    lastDemoOn.current = demoOn
    // eslint-disable-next-line react-hooks/exhaustive-deps -- selectedId handled by the effect below
  }, [layout, theme, demoOn, keyBlocks, onOpenLoss])

  // Runs after a rebuild too: the new scene starts with the return path hidden.
  useEffect(() => {
    showReturn.current?.(!!lossOpen || lossHovered)
    sceneRef.current?.requestRender()
  }, [lossOpen, lossHovered, layout, theme, demoOn, keyBlocks, onOpenLoss])

  const demoObjects = useDemoOverlay(sceneRef, layout, demo, theme)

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
      }. ${layout.truncated.message}`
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
