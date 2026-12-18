import type { InternalGraph, UnrolledRecurrent, InternalNode } from '@/engine'
import { type ThemeName, Stage, THEMES } from '../viz3d/stage'
import { useRef, useMemo, useEffect, useState } from 'react'
import type { Layout3D } from './layout3d/types'
import { layoutUnrolled3D } from './layout3d/unrolled'
import { layoutGraph3D } from './layout3d/graph'
import { build, EDGE, QUIET } from './inside3d/scene'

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
