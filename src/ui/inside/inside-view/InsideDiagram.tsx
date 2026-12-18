import { lazy, useRef, useState, useEffect, useMemo, Suspense } from 'react'
import type { Theme } from '../../theme'
import type { useInsideNavigation } from './useInsideNavigation'
import { layoutUnrolled } from '../layout/unrolled'
import { layoutVision2D } from '../layout-vision'
import { layoutDiffusion2D, padLayout } from '../layout-diffusion'
import { bestLayout, fitScale } from '../layout/graph'
import { UnrolledDiagram } from '../UnrolledDiagram'
import { GraphDiagram } from '../GraphDiagram'

// Three.js is only downloaded when the dialog opens.
const Inside3D = lazy(() => import('../Inside3D'))

interface DiagramProps {
  mode: '3d' | '2d'
  theme: Theme
  navigation: ReturnType<typeof useInsideNavigation>
  onUnsupported: () => void
}

export function InsideDiagram({ mode, theme, navigation, onUnsupported }: DiagramProps) {
  const { graph, unrolled, selected, shownId, accentId, uLayer, setULayer, pick, hover, clear, open } = navigation

  // Fit the diagram to the available space (never below 55 % or above 125 %).
  const host = useRef<HTMLDivElement>(null)
  const [box, setBox] = useState({ w: 900, h: 500 })
  useEffect(() => {
    const el = host.current
    if (!el) return
    const ro = new ResizeObserver(() => setBox({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const size = useMemo(() => {
    if (unrolled) {
      const l = layoutUnrolled(unrolled)
      return { w: l.width, h: l.height, layout: undefined }
    }
    const l = layoutVision2D(graph) ?? layoutDiffusion2D(graph) ?? padLayout(bestLayout(graph, box.w - 24, box.h - 24), graph)
    return { w: l.width, h: l.height, layout: l }
  }, [graph, unrolled, box])
  const scale = fitScale({ width: size.w, height: size.h }, box.w - 24, box.h - 24)

  return (
    <div ref={host} className={`min-h-0 flex-1 ${mode === '3d' ? 'overflow-hidden' : 'overflow-auto p-3'}`} data-testid="inside-canvas">
      {mode === '3d' ? (
        <Suspense fallback={<p className="p-4 text-muted-foreground">Loading 3D view…</p>}>
          <Inside3D
            graph={graph}
            unrolled={unrolled}
            theme={theme}
            selectedId={selected}
            stickyId={shownId}
            accentId={accentId}
            selectedLayer={uLayer}
            onSelect={pick}
            onHover={hover}
            onBackground={clear}
            onOpen={open}
            onSelectLayer={setULayer}
            onUnsupported={onUnsupported}
          />
        </Suspense>
      ) : unrolled ? (
        <UnrolledDiagram info={unrolled} scale={scale} selectedLayer={uLayer} onSelectLayer={setULayer} />
      ) : (
        <GraphDiagram graph={graph} layout={size.layout} scale={scale} selectedId={selected} accentId={accentId} onSelect={pick} onHover={hover} onBackground={clear} onOpen={open} />
      )}
    </div>
  )
}
