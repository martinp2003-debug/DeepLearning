import type { Internals, LayerInstance, RunResult } from '@/engine'
import type { Loss } from '@/presets/key-ideas'
import { type DemoStop, useDemoOverlay } from './network/useDemoOverlay'
import { useRef, useState, useMemo, useEffect, type ReactNode } from 'react'
import { Stage } from './stage'
import { type Layout, LOSS_ID, computeLayout } from './layout'
import { CARD_INSET, useDemoDock } from './network/useDemoDock'
import { buildNetwork, DENSE_BLOCKS } from './network/scene'
import { type V3, THEMES } from './stage/scene'
import { HAND_FONT } from './stage/overlay'
import { ROLES } from '../palette'

export type { DemoStop } from './network/useDemoOverlay'

export interface Network3DProps {
  result: RunResult
  layers?: readonly LayerInstance[]
  compactLabels?: boolean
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
  /** Worked demo: the input travels as a glowing packet, then the error sweeps back over the blocks. */
  demo?: DemoStop | null
  /** Card docked in the top right corner, given the room it may take. The network is framed around it. */
  renderCard?: (room: { width: number; height: number }) => ReactNode
  /** The card is unfolded: it needs room, and points at the current block. */
  cardOpen?: boolean
}

export default function Network3D({ result, layers, compactLabels = false, theme, keyBlocks, selectedId, onSelect, onOpenInside, loss, onOpenLoss, lossOpen, demo, renderCard, cardOpen = false }: Network3DProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const insideBtnRef = useRef<HTMLButtonElement>(null)
  const resetBtnRef = useRef<HTMLButtonElement>(null)
  const sceneRef = useRef<Stage | null>(null)
  const lastLayout = useRef<Layout | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  const layout = useMemo(() => computeLayout(result, loss, layers), [result, loss, layers])
  const hasCard = !!demo && !!renderCard
  const docked = hasCard && cardOpen

  // Mount: create the renderer once.
  useEffect(() => {
    let s: Stage
    try {
      s = new Stage(hostRef.current!, { interactiveLabels: true })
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

  useEffect(() => {
    const stage = sceneRef.current
    if (!stage) return
    stage.compactLayerLabels = compactLabels
    stage.requestRender()
  }, [compactLabels])

  const hasInside = useMemo(() => {
    const byId = new Map<string, Internals>()
    for (const layer of result.layers) if (layer.internals && !layer.error) byId.set(layer.id, layer.internals)
    return byId
  }, [result])

  // Sticky hover: the last block with internals the pointer passed over drives the "Open inside view"
  // button, so the pointer can travel to it without a click. It never touches `selectedId` (the table).
  const [lossHovered, setLossHovered] = useState(false)
  const training = !!demo && demo.phase !== 'forward'
  const showReturn = useRef<((visible: boolean) => void) | undefined>(undefined)
  const setTransformerTraining = useRef<((training: boolean) => void) | undefined>(undefined)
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
    const { group, items, showReturn: show, setTransformerTraining: setTraining, emphasizeFeedback } = buildNetwork(layout, theme, keyBlocks,
      { onOpen: () => onOpenLoss?.(), onHover: setLossHovered },
      { onSelect: (id) => s.onSelect(id), onOpen: (id) => s.onOpen(id), onHover: (id) => s.setHover(id) }, hasInside,
    )
    s.onHighlight = (selected, _theme, hovered) => emphasizeFeedback(selected, hovered)
    showReturn.current = show
    setTransformerTraining.current = setTraining
    s.setSelected(selectedId)
    // Extend below the ground: room for the (possibly staggered) labels.
    const unfolded = layout.transformers.size > 0
    const bounds = {
      min: [layout.min[0], layout.blocks.length > DENSE_BLOCKS ? -4 : unfolded ? -2.2 : -3.2, layout.min[2]] as V3,
      max: layout.max,
      spreadLabels: hasCard,
    }
    s.setContent(group, items, bounds, theme, lastLayout.current !== layout, unfolded ? [0.14, 0.52, 1] : [0.12, 0.42, 1])
    lastLayout.current = layout
    // eslint-disable-next-line react-hooks/exhaustive-deps -- selectedId handled by the effect below
  }, [layout, theme, hasCard, keyBlocks, onOpenLoss, hasInside])

  // Runs after a rebuild too: the new scene starts with the return path hidden.
  useEffect(() => {
    const returning = !!lossOpen || lossHovered || training
    showReturn.current?.(returning)
    // The worked forward example supplies the correct prefix before it explains training loss.
    setTransformerTraining.current?.(returning || (!!demo && demo.anchor !== undefined))
    sceneRef.current?.requestRender()
  }, [lossOpen, lossHovered, training, demo, layout, theme, hasCard, keyBlocks, onOpenLoss])

  useDemoOverlay(sceneRef, layout, demo, theme)

  const { cardRef, tieRef, room } = useDemoDock({
    sceneRef, hostRef, insideBtnRef, resetBtnRef, hasCard, docked, layout, demo,
  })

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
      data-compact-layer-labels={compactLabels || undefined}
    >
      <div ref={hostRef} style={{ position: 'absolute', inset: 0 }} />
      {hasCard && (
        <>
          <svg aria-hidden style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
            <path ref={tieRef} fill="none" stroke={training ? ROLES.loss.color : t.accent} strokeWidth="1.75" strokeDasharray="2 5" strokeLinecap="round" />
          </svg>
          <div ref={cardRef} style={{ position: 'absolute', top: CARD_INSET, right: CARD_INSET }}>
            {renderCard(room)}
          </div>
        </>
      )}
      <button
        ref={resetBtnRef}
        type="button"
        title="Drag to orbit · scroll to zoom · right-drag to pan"
        onClick={() => sceneRef.current?.fit()}
        style={{
          position: 'absolute',
          // The demo card takes the top corner.
          ...(hasCard ? { bottom: 10 } : { top: 8 }),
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
