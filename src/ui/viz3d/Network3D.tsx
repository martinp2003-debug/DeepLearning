import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { fmt, type RunResult } from '@/engine'
import { computeLayout, shapeLabel, type Block, type BlockKind, type Layout } from './layout'
import { sketchArrow } from './sketch'
import { HAND_FONT, MONO_FONT, Stage, THEMES, addSolid, labelStyle, lineGeometry, type StageItem, type V3 } from './stage'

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

/** Name, shape and parameter count of a block, as an overlay label. */
function makeLabel(block: Block, theme: 'light' | 'dark'): HTMLDivElement {
  const el = document.createElement('div')
  el.dataset.testid = `label3d-${block.id}`
  Object.assign(el.style, labelStyle(theme))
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

/** Boxes, labels and ground arrows of the network. */
function buildNetwork(layout: Layout, theme: 'light' | 'dark'): { group: THREE.Group; items: StageItem[] } {
  const t = THEMES[theme]
  const group = new THREE.Group()
  const items = layout.blocks.map((block): StageItem => {
    const { x, y, z, w, h, d } = block
    return {
      key: block.id,
      solids: [addSolid(group, [x, y, z], [w, h, d], FILL[block.kind], t.stroke, block.id)],
      label: makeLabel(block, theme),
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

export default function Network3D({ result, theme, selectedId, onSelect, onOpenInside }: Network3DProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const sceneRef = useRef<Stage | null>(null)
  const lastLayout = useRef<Layout | null>(null)
  const [unavailable, setUnavailable] = useState(false)
  const layout = useMemo(() => computeLayout(result), [result])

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

  useEffect(() => {
    if (sceneRef.current) sceneRef.current.onSelect = (id) => !id.startsWith('__') && onSelect(id)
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
    const { group, items } = buildNetwork(layout, theme)
    s.setSelected(selectedId)
    // Extend below the ground: room for the (possibly staggered) labels.
    const bounds = { min: [layout.min[0], -2.2, layout.min[2]] as V3, max: layout.max }
    s.setContent(group, items, bounds, theme, lastLayout.current !== layout)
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
